//! Differential fuzzing and targeted soundness regressions for loop and SLP vectorizers.

use forge_interp::progen::Rng;
use forge_interp::{Interpreter, Val};
use forge_ir::verify::{verify_function, verify_module};
use forge_ir::*;
use std::fmt::Write;

use crate::test_util::{body, check_buf_kernel, check_shared_buf_kernel, fill_bytes, interp_check, opt_target, parse};
use crate::*;

// ------------------------------------------------------------------- helpers

const EDGE_COUNTS: &[i64] = &[0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33];

fn run_vec(src: &str, x86_64: bool, aarch64: bool, level: OptLevel) -> (Module, Module, bool) {
    let orig = parse(src);
    let mut opt = orig.clone();
    opt.decls.x86_64 = x86_64;
    opt.decls.aarch64 = aarch64;
    let id = opt.decls.func_by_name("kernel").unwrap();
    let cx = PassCtx { decls: &opt.decls, level, attrs: None };
    let changed = run_pass("loop_vectorize", opt.bodies[id.index()].as_mut().unwrap(), &cx);
    verify_module(&opt).unwrap_or_else(|e| panic!("{e}\n{}", opt.body(id).unwrap()));
    (orig, opt, changed)
}

fn vec_x86(src: &str, x86_64: bool, level: OptLevel) -> (Module, Module, bool) {
    run_vec(src, x86_64, false, level)
}

fn vec_arch(src: &str, arch: &str, level: OptLevel) -> (Module, Module, bool) {
    run_vec(src, arch == "x86_64", arch == "aarch64", level)
}

fn has_v256(m: &Module, name: &str) -> bool { body(m, name).uses_v256() }
fn has_v128(m: &Module, name: &str) -> bool { body(m, name).values.iter().any(|v| v.ty == Type::V128) }
fn has_load_ty(m: &Module, name: &str, want: Type) -> bool {
    let f = body(m, name);
    f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Load { ty, .. } if ty == want))
}
fn count_insts(f: &Function, pred: impl Fn(&InstData) -> bool) -> usize {
    f.layout_insts().filter(|&(_, i)| pred(f.inst(i))).count()
}

fn fill_typed_buf(seed: u64, len: usize, ty: Type) -> Vec<u8> {
    let mut buf = fill_bytes(seed, len);
    match ty {
        Type::F64 => for c in buf.chunks_exact_mut(8) {
            let v = u64::from_le_bytes(c.try_into().unwrap()) & 0x3fff_ffff_ffff_ffff;
            c.copy_from_slice(&v.to_le_bytes());
        },
        Type::F32 => for c in buf.chunks_exact_mut(4) {
            let v = u32::from_le_bytes(c.try_into().unwrap()) & 0x3fff_ffff;
            c.copy_from_slice(&v.to_le_bytes());
        },
        _ => {}
    }
    buf
}

fn le_u32s(xs: &[u32]) -> Vec<u8> { xs.iter().flat_map(|x| x.to_le_bytes()).collect() }
fn le_u64s(xs: &[u64]) -> Vec<u8> { xs.iter().flat_map(|x| x.to_le_bytes()).collect() }

fn run_single_buf(m: &Module, func: &str, bufs: &[&[u8]], make_args: impl Fn(&[u64]) -> Vec<Val>) -> (Result<Vec<Val>, forge_interp::Trap>, Vec<Vec<u8>>) {
    let mut it = Interpreter::new(m);
    it.step_limit = 500_000;
    let ptrs: Vec<u64> = bufs.iter().map(|&init| {
        let p = it.mem.malloc(init.len().max(1) as u64).unwrap();
        if !init.is_empty() { it.mem.slice_mut(p, init.len() as u64).unwrap().copy_from_slice(init); }
        p
    }).collect();
    let res = it.call(m.decls.func_by_name(func).unwrap(), &make_args(&ptrs));
    let finals = ptrs.iter().zip(bufs).map(|(&p, init)| if init.is_empty() { Vec::new() } else { it.mem.slice(p, init.len() as u64).unwrap().to_vec() }).collect();
    (res, finals)
}

/// Compact top-tested `for i in 0..lim` IR builder (`n` is bound unless overridden by `lim`).
fn simple_loop(sig: &str, feat: &str, noalias: &str, params: &str, init: &str, body_ir: &str) -> String {
    format!(
        "func @kernel{sig} export{feat} {{\n{noalias}block0({params}):\n  z = iconst.i64 0\n  one = iconst.i64 1\n{init}  jump block1(z)\nblock1(i: i64):\n  go = icmp ult i, n\n  brif go, block2, block3\nblock2:\n{body_ir}  ni = iadd i, one\n  jump block1(ni)\nblock3:\n  return\n}}\n"
    )
}

/// Compact single-accumulator `for i in 0..n` reduction builder.
fn count_loop(feat: &str, extra_sig: &str, extra_params: &str, aty: &str, init: &str, body_ir: &str, ret: &str) -> String {
    format!(
        "func @kernel(i64, i64{extra_sig}) -> i64 export{feat} {{\n  noalias_args 0\nblock0(p: i64, n: i64{extra_params}):\n  z = iconst.i64 0\n  one = iconst.i64 1\n  init = iconst.{aty} {init}\n  jump block1(z, init)\nblock1(i: i64, acc: {aty}):\n  go = icmp ult i, n\n  brif go, block2, block3\nblock2:\n{body_ir}  ni = iadd i, one\n  jump block1(ni, nacc)\nblock3:\n{ret}\n}}\n"
    )
}

// ------------------------------------------------------------ core fuzzers

struct Gen { rng: Rng, out: String, next: u32 }

impl Gen {
    fn v(&mut self) -> String { self.next += 1; format!("v{}", self.next) }
    fn line(&mut self, s: String) { self.out.push_str("  "); self.out.push_str(&s); self.out.push('\n'); }
    fn ins(&mut self, rhs: String) -> String { let v = self.v(); self.line(format!("{v} = {rhs}")); v }
    fn konst(&mut self, ty: Type) -> String {
        let r = &mut self.rng;
        let rhs = match ty {
            Type::F32 => format!("fconst.f32 {:#x}", [0.0f32, 1.0, -2.5, 0.5, 1e10, -0.0][r.below(6) as usize].to_bits()),
            Type::F64 => format!("fconst.f64 {:#x}", [0.0f64, 1.0, -2.5, 0.5, 1e300, -0.0, 3.25][r.below(7) as usize].to_bits()),
            t => format!("iconst.{t} {}", [0i64, 1, -1, 2, 3, 7, 100, -128, 0x7fff_ffff][r.below(9) as usize]),
        };
        self.ins(rhs)
    }
}

const INT_OPS: &[&str] = &["iadd", "isub", "imul", "band", "bor", "bxor", "smin", "smax", "umin", "umax", "ishl", "ushr", "sshr", "rotl", "umulhi"];
const FLOAT_OPS: &[&str] = &["fadd", "fsub", "fmul", "fdiv", "fmin", "fmax", "fcopysign"];
const INT_CC: &[&str] = &["eq", "ne", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge"];
const FLOAT_CC: &[&str] = &["eq", "ne", "lt", "le", "gt", "ge", "ord", "uno"];

/// Random loop kernel `kern(p0, p1, p2: ptr, n: i64, inv: T) -> i64`.
pub(crate) fn gen_loop_kernel(seed: u64) -> String {
    let mut g = Gen { rng: Rng::new(seed), out: String::new(), next: 100 };
    let ty = [Type::I8, Type::I16, Type::I32, Type::I64, Type::F32, Type::F64][g.rng.below(6) as usize];
    let (esz, int, ptr_iv) = (ty.bytes() as i64, ty.is_int(), g.rng.chance(1, 4));
    let lg = esz.trailing_zeros();
    let nred = if int { g.rng.below(3) } else { 0 };
    let float_red = !int && g.rng.chance(1, 5);
    let float_red_op = ["fadd", "fmin", "fmax"][g.rng.below(3) as usize];
    let cc = ["ult", "slt", "ne"][g.rng.below(3) as usize];
    let mut src = format!("func @kern(i64, i64, i64, i64, {ty}) -> i64 export {{\nblock0(v0: i64, v1: i64, v2: i64, v3: i64, v4: {ty}):\n");
    let red_init: Vec<String> = (0..nred).map(|_| g.konst(ty)).collect();
    let finit = float_red.then(|| g.konst(ty));
    let zero = g.ins("iconst.i64 0".into());
    let lgv = g.ins(format!("iconst.i64 {lg}"));
    let end = ptr_iv.then(|| { let sh = g.ins(format!("ishl v3, {lgv}")); g.ins(format!("iadd v0, {sh}")) });
    let mut hargs = vec![if ptr_iv { "v0".into() } else { zero }];
    hargs.extend(red_init.iter().cloned());
    if let Some(fi) = &finit { hargs.push(fi.clone()); }
    g.line(format!("jump block1({})", hargs.join(", ")));
    src.push_str(&g.out);
    g.out.clear();
    let iv = g.v();
    let reds: Vec<String> = (0..nred).map(|_| g.v()).collect();
    let fred = finit.as_ref().map(|_| g.v());
    let mut ps = vec![format!("{iv}: i64")];
    ps.extend(reds.iter().map(|r| format!("{r}: {ty}")));
    if let Some(fr) = &fred { ps.push(format!("{fr}: {ty}")); }
    writeln!(src, "block1({}):", ps.join(", ")).unwrap();
    let mut exit_args = vec![iv.clone()];
    exit_args.extend(reds.iter().cloned());
    if let Some(fr) = &fred { exit_args.push(fr.clone()); }
    let (cmp_l, cmp_r, ccx) = if ptr_iv { (iv.clone(), end.unwrap(), "ne") } else { (iv.clone(), "v3".into(), cc) };
    let c = g.ins(format!("icmp {ccx} {cmp_l}, {cmp_r}"));
    if g.rng.chance(1, 2) {
        g.line(format!("brif {c}, block2, block3({})", exit_args.join(", ")));
    } else {
        let nc = g.ins(format!("bxor {c}, VONE"));
        g.line(format!("brif {nc}, block3({}), block2", exit_args.join(", ")));
    }
    src.push_str(&g.out.replace("VONE", "v99"));
    if src.contains("v99") { src = src.replacen("jump block1(", "v99 = iconst.i8 1\n  jump block1(", 1); }
    g.out.clear();
    src.push_str("block2:\n");
    let offv = (!ptr_iv).then(|| g.ins(format!("ishl {iv}, {lgv}")));
    let addr_of = |g: &mut Gen, p: &str| match &offv {
        Some(o) => g.ins(format!("iadd {p}, {o}")),
        None => { let d = g.ins(format!("isub {iv}, v0")); g.ins(format!("iadd {p}, {d}")) }
    };
    let ptrs = ["v0", "v1", "v2"];
    let mut leaves: Vec<String> = vec!["v4".into()];
    for _ in 0..1 + g.rng.below(3) {
        let p = ptrs[g.rng.below(3) as usize];
        let a = if p == "v0" && ptr_iv {
            iv.clone()
        } else if !ptr_iv && g.rng.chance(1, 4) {
            let m = g.ins(format!("isub v3, {iv}"));
            let one = g.ins("iconst.i64 -1".into());
            let r = g.ins(format!("iadd {m}, {one}"));
            let o = g.ins(format!("ishl {r}, {lgv}"));
            g.ins(format!("iadd {p}, {o}"))
        } else {
            addr_of(&mut g, p)
        };
        let off = esz * g.rng.below(3) as i64;
        let fl = if g.rng.chance(1, 2) { "notrap " } else { "" };
        leaves.push(g.ins(format!("load.{ty} {fl}{a}+{off}")));
    }
    if int && g.rng.chance(1, 4) {
        leaves.push(if ty == Type::I64 { iv.clone() } else { g.ins(format!("trunc.{ty} {iv}")) });
    }
    for _ in 0..1 + g.rng.below(6) {
        let pick = |g: &mut Gen, l: &[String]| l[g.rng.below(l.len() as u64) as usize].clone();
        let a = pick(&mut g, &leaves);
        let b = if g.rng.chance(1, 5) { g.konst(ty) } else { pick(&mut g, &leaves) };
        let r = match g.rng.below(10) {
            0 | 1 => {
                let cmp = if int { format!("icmp {} {a}, {b}", INT_CC[g.rng.below(10) as usize]) } else { format!("fcmp {} {a}, {b}", FLOAT_CC[g.rng.below(8) as usize]) };
                let c = g.ins(cmp);
                let x = pick(&mut g, &leaves);
                g.ins(format!("select {c}, {x}, {b}"))
            }
            2 => {
                let op = if int { ["ineg", "bnot", "popcnt", "clz"][g.rng.below(4) as usize] } else { ["fneg", "fabs", "sqrt", "floor", "nearest"][g.rng.below(5) as usize] };
                g.ins(format!("{op}.{ty} {a}"))
            }
            3 if int && ty.bits() >= 32 => {
                let ft = if ty == Type::I32 { Type::F32 } else { Type::F64 };
                let to_f = ["stof", "utof"][g.rng.below(2) as usize];
                let f = g.ins(format!("{to_f}.{ft} {a}"));
                let to_i = ["ftos_sat", "ftou_sat"][g.rng.below(2) as usize];
                g.ins(format!("{to_i}.{ty} {f}"))
            }
            4 if g.rng.chance(1, 3) && ty.bits() >= 32 => {
                let ot = match ty { Type::I32 => Type::F32, Type::F32 => Type::I32, Type::I64 => Type::F64, _ => Type::I64 };
                let x = g.ins(format!("bitcast.{ot} {a}"));
                g.ins(format!("bitcast.{ty} {x}"))
            }
            _ => {
                let op = if int { INT_OPS[g.rng.below(INT_OPS.len() as u64) as usize] } else { FLOAT_OPS[g.rng.below(FLOAT_OPS.len() as u64) as usize] };
                g.ins(format!("{op} {a}, {b}"))
            }
        };
        leaves.push(r);
    }
    let nstores = if nred == 0 && !float_red { 1 + g.rng.below(2) } else { g.rng.below(2) };
    for _ in 0..nstores {
        let p = ptrs[g.rng.below(3) as usize];
        let a = if p == "v0" && ptr_iv { iv.clone() } else { addr_of(&mut g, p) };
        let off = esz * g.rng.below(2) as i64;
        let x = leaves[leaves.len() - 1 - g.rng.below(leaves.len().min(3) as u64) as usize].clone();
        g.line(format!("store {x}, {a}+{off}"));
    }
    let stepv = g.ins(format!("iconst.i64 {}", if ptr_iv { esz } else { 1 }));
    let mut largs = vec![g.ins(format!("iadd {iv}, {stepv}"))];
    for r in &reds {
        let x = leaves[1 + g.rng.below(leaves.len() as u64 - 1) as usize].clone();
        let op = ["iadd", "smin", "smax", "umin", "umax", "isub", "bxor"][g.rng.below(7) as usize];
        largs.push(if op == "isub" || g.rng.chance(1, 2) { g.ins(format!("{op} {r}, {x}")) } else { g.ins(format!("{op} {x}, {r}")) });
    }
    if let Some(fr) = &fred { largs.push(g.ins(format!("{float_red_op} {fr}, {}", leaves.last().unwrap()))); }
    g.line(format!("jump block1({})", largs.join(", ")));
    src.push_str(&g.out);
    g.out.clear();
    let xs: Vec<String> = exit_args.iter().map(|_| g.v()).collect();
    let mut ps = vec![format!("{}: i64", xs[0])];
    ps.extend(xs[1..].iter().map(|x| format!("{x}: {ty}")));
    writeln!(src, "block3({}):", ps.join(", ")).unwrap();
    let mut acc = xs[0].clone();
    for x in &xs[1..] {
        let w = match ty {
            Type::I64 => x.clone(),
            Type::F64 => g.ins(format!("bitcast.i64 {x}")),
            Type::F32 => { let b = g.ins(format!("bitcast.i32 {x}")); g.ins(format!("uext.i64 {b}")) }
            _ => g.ins(format!("sext.i64 {x}")),
        };
        acc = g.ins(format!("bxor {acc}, {w}"));
    }
    g.line(format!("return {acc}"));
    src.push_str(&g.out);
    src.push_str("}\n");
    src
}

fn run_fuzz_passes(seed: u64, src: &str, passes: &[&str]) -> (Module, Module, bool) {
    let orig = parse(src);
    let mut m = orig.clone();
    let decls = m.decls.clone();
    let cx = PassCtx { decls: &decls, level: OptLevel::O2, attrs: None };
    let mut changed = false;
    for b in m.bodies.iter_mut().flatten() {
        for p in passes {
            changed |= run_pass(p, b, &cx);
            verify_function(b, Some(&decls)).unwrap_or_else(|e| panic!("seed {seed}: {p} invalid: {e}\n{b}\n{src}"));
        }
    }
    (orig, m, changed)
}

fn check_loop_program(seed: u64, src: &str, passes: &[&str]) -> bool {
    let (orig, opt, changed) = run_fuzz_passes(seed, src, passes);
    let ty = orig.decls.func(orig.decls.func_by_name("kern").unwrap()).sig.params[4].ty;
    let (esz, buf) = (ty.bytes() as u64, fill_typed_buf(seed ^ 0x1234, 8192, ty));
    let inv = match ty { Type::F32 => Val::f32(1.5), Type::F64 => Val::f64(1.5), t => Val::new(t, 77) };
    let mut r = Rng::new(seed ^ 0xabcdef);
    for n in [0i64, 1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 33, 64, 100] {
        let base = 4 + r.below(40) as i64;
        let pick = |r: &mut Rng| match r.below(4) {
            0 => base as u64,
            1 => (base + r.below(4) as i64) as u64,
            2 => (base - r.below(4) as i64).max(0) as u64,
            _ => r.below(200),
        };
        for _ in 0..3 {
            let (a, b, c) = (pick(&mut r), pick(&mut r), pick(&mut r));
            check_shared_buf_kernel(&orig, &opt, "kern", &buf, |p| {
                vec![Val::ptr(p + a * esz), Val::ptr(p + b * esz), Val::ptr(p + c * esz), Val::i64(n), inv]
            });
        }
    }
    changed
}

pub(crate) fn fuzz_loop_kernels(seeds: std::ops::Range<u64>) -> (usize, usize) {
    let (mut vectorized, n) = (0, (seeds.end - seeds.start) as usize);
    for seed in seeds {
        let src = gen_loop_kernel(seed);
        if check_loop_program(seed, &src, &["loop_vectorize"]) { vectorized += 1; }
        if seed % 4 == 0 {
            check_loop_program(seed, &src, &["loop_vectorize", "instcombine", "cse", "licm", "dce", "cfg_simplify"]);
        }
    }
    (vectorized, n)
}

#[test]
fn fuzz_vector_loop_kernels() {
    let (v, n) = fuzz_loop_kernels(0..400);
    assert!(v * 5 > n, "only {v} of {n} kernels vectorized");
}

#[test]
#[ignore]
fn fuzz_vector_long() {
    let n: u64 = std::env::var("FORGE_FUZZ_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(5000);
    let start: u64 = std::env::var("FORGE_FUZZ_START").ok().and_then(|s| s.parse().ok()).unwrap_or(100_000);
    let (v, n) = fuzz_loop_kernels(start..start + n);
    eprintln!("vectorized {v} of {n} loop kernels");
}

// ------------------------------------------------------------------- SLP fuzzers

fn slp_expr(g: &mut Gen, ty: Type, shape_seed: u64, lane: usize, depth: u32, div: bool, out: &mut Vec<String>) -> String {
    let mut r = Rng::new(shape_seed);
    let (int, esz) = (ty.is_int(), ty.bytes() as usize);
    let kind = if depth == 0 { 4 + r.below(3) } else { r.below(7) };
    let kind = if div && depth == 0 { (kind + 1) % 7 } else { kind };
    let ins = |g: &mut Gen, out: &mut Vec<String>, rhs: String| { let v = g.v(); out.push(format!("{v} = {rhs}")); v };
    match kind {
        0..=2 => {
            let ops = if int { &["iadd", "isub", "imul", "band", "bor", "bxor", "smin", "umax", "ishl"][..] } else { FLOAT_OPS };
            let op = ops[r.below(ops.len() as u64) as usize];
            let a = slp_expr(g, ty, r.next_u64(), lane, depth.saturating_sub(1), div && r.chance(1, 2), out);
            let b = slp_expr(g, ty, r.next_u64(), lane, depth.saturating_sub(1), div && r.chance(1, 2), out);
            ins(g, out, format!("{op} {a}, {b}"))
        }
        3 => {
            let op = if int { ["ineg", "bnot"][r.below(2) as usize] } else { ["fneg", "fabs", "sqrt"][r.below(3) as usize] };
            let a = slp_expr(g, ty, r.next_u64(), lane, depth.saturating_sub(1), div, out);
            ins(g, out, format!("{op}.{ty} {a}"))
        }
        4 | 5 => ins(g, out, format!("load.{ty} {}+{}", ["v1", "v2"][r.below(2) as usize], (lane + usize::from(r.chance(1, 6))) * esz)),
        _ if r.chance(1, 2) => "v3".into(),
        _ => ins(g, out, if int {
            format!("iconst.{ty} {}", 3 + lane as i64 * r.below(2) as i64)
        } else {
            format!("fconst.{ty} {:#x}", if ty == Type::F64 { (1.5f64 + lane as f64 * r.below(2) as f64).to_bits() } else { (1.5f32 + lane as f32).to_bits() as u64 })
        }),
    }
}

fn slp_program(ty: Type, body: &[String], ret: &str) -> String {
    let mut src = format!("func @kern(i64, i64, i64, {ty}) -> {ty} export {{\nblock0(v0: i64, v1: i64, v2: i64, v3: {ty}):\n");
    for s in body { writeln!(src, "  {s}").unwrap(); }
    writeln!(src, "  return {ret}\n}}").unwrap();
    src
}

pub(crate) fn gen_slp_block(seed: u64) -> String {
    let mut g = Gen { rng: Rng::new(seed), out: String::new(), next: 10 };
    let ty = [Type::F64, Type::I64, Type::F32, Type::I32][g.rng.below(4) as usize];
    let (lanes, esz, shape, depth) = ((16 / ty.bytes()) as usize, ty.bytes() as usize, g.rng.next_u64(), 1 + g.rng.below(3) as u32);
    let (mut per_lane, mut results) = (Vec::new(), Vec::new());
    for l in 0..lanes {
        let mut out = Vec::new();
        let vary = g.rng.chance(1, 8);
        let mut r = slp_expr(&mut g, ty, shape, l, depth, vary, &mut out);
        if r == "v3" { let v = g.v(); out.push(format!("{v} = {} v3, v3", if ty.is_int() { "iadd" } else { "fadd" })); r = v; }
        out.push(format!("store {r}, v0+{}", l * esz));
        results.push(r);
        per_lane.push(out);
    }
    let (mut body, mut idx, grouped) = (Vec::new(), vec![0usize; lanes], g.rng.chance(1, 2));
    loop {
        let live: Vec<usize> = (0..lanes).filter(|&l| idx[l] < per_lane[l].len()).collect();
        if live.is_empty() { break; }
        let l = if grouped { live[0] } else { live[g.rng.below(live.len() as u64) as usize] };
        body.push(per_lane[l][idx[l]].clone());
        idx[l] += 1;
        if g.rng.chance(1, 40) { body.push(format!("store v3, v2+{}", esz * g.rng.below(4) as usize)); }
    }
    let mut ret = results[0].clone();
    if g.rng.chance(1, 2) {
        let v = g.v();
        body.push(format!("{v} = {} {ret}, {}", if ty.is_int() { "bxor" } else { "fsub" }, results[lanes - 1]));
        ret = v;
    }
    slp_program(ty, &body, &ret)
}

pub(crate) fn gen_slp_loop(seed: u64) -> String {
    let mut g = Gen { rng: Rng::new(seed), out: String::new(), next: 30 };
    let ty = [Type::F64, Type::I64, Type::F32, Type::I32][g.rng.below(4) as usize];
    let (lanes, int) = ((16 / ty.bytes()) as usize, ty.is_int());
    let as_bits = !int && g.rng.chance(1, 2);
    let (pty, shape) = (if as_bits { ty.as_int() } else { ty }, g.rng.next_u64());
    let ps: Vec<String> = (0..lanes).map(|_| g.v()).collect();
    let (acc, iv) = (g.v(), g.v());
    let (mut body, mut vals, mut next) = (Vec::new(), Vec::new(), Vec::new());
    for p in &ps {
        vals.push(if as_bits { let v = g.v(); body.push(format!("{v} = bitcast.{ty} {p}")); v } else { p.clone() });
    }
    let div_lane = g.rng.chance(1, 6).then(|| g.rng.below(lanes as u64) as usize);
    for l in 0..lanes {
        let mut r = Rng::new(shape);
        let op1 = if int { ["iadd", "isub", "bxor", "imul", "smax"][r.below(5) as usize] } else { ["fadd", "fsub", "fmul", "fmin"][r.below(4) as usize] };
        let op2 = if int { ["iadd", "bor", "umin"][r.below(3) as usize] } else { ["fadd", "fmul", "fsub"][r.below(3) as usize] };
        let k = g.v();
        body.push(if int {
            format!("{k} = iconst.{ty} {}", 3 + l)
        } else {
            format!("{k} = fconst.{ty} {:#x}", if ty == Type::F64 { (0.5f64 + l as f64 * 0.25).to_bits() } else { (0.5f32 + l as f32 * 0.25).to_bits() as u64 })
        });
        let other = if r.chance(1, 3) { vals[(l + 1) % lanes].clone() } else { "v1".into() };
        let (t, u) = (g.v(), g.v());
        body.push(format!("{t} = {} {}, {other}", if Some(l) == div_lane { op2 } else { op1 }, vals[l]));
        body.push(format!("{u} = {op2} {t}, {k}"));
        let nb = if as_bits { let b = g.v(); body.push(format!("{b} = bitcast.{pty} {u}")); b } else { u.clone() };
        next.push((u, nb));
    }
    let (h, acc2, one, iv2, hop) = (g.v(), g.v(), g.v(), g.v(), if int { "iadd" } else { "fadd" });
    body.extend([format!("{h} = {hop} {}, {}", next[0].0, next[1].0), format!("{acc2} = {hop} {acc}, {h}"), format!("{one} = iconst.i64 1"), format!("{iv2} = iadd {iv}, {one}")]);
    let mut src = format!("func @kern(i64, {ty}) -> {ty} export {{\nblock0(v0: i64, v1: {ty}):\n");
    let init: Vec<String> = (0..lanes).map(|l| {
        let c = format!("v{}", 2 + l);
        writeln!(src, "  {c} = {}", if pty.is_int() { format!("iconst.{pty} {}", 7 * l as i64 - 5) } else { format!("fconst.{pty} {:#x}", if pty == Type::F64 { (1.0f64 - l as f64).to_bits() } else { (1.0f32 - l as f32).to_bits() as u64 }) }).unwrap();
        c
    }).collect();
    writeln!(src, "  v20 = {}\n  v21 = iconst.i64 0\n  jump block1({}, v20, v21)", if int { format!("iconst.{ty} 0") } else { format!("fconst.{ty} 0x0") }, init.join(", ")).unwrap();
    let mut params: Vec<String> = ps.iter().map(|p| format!("{p}: {pty}")).collect();
    params.extend([format!("{acc}: {ty}"), format!("{iv}: i64")]);
    writeln!(src, "block1({}):\n  v22 = icmp ult {iv}, v0\n  brif v22, block2, block3\nblock2:", params.join(", ")).unwrap();
    for s in &body { writeln!(src, "  {s}").unwrap(); }
    let mut largs: Vec<String> = next.iter().map(|x| x.1.clone()).collect();
    largs.extend([acc2, iv2]);
    writeln!(src, "  jump block1({})\nblock3:", largs.join(", ")).unwrap();
    let mut r = acc;
    for p in &ps {
        let x = if as_bits { let v = g.v(); writeln!(src, "  {v} = bitcast.{ty} {p}").unwrap(); v } else { p.clone() };
        let v = g.v();
        writeln!(src, "  {v} = {} {r}, {x}", if int { "bxor" } else { "fsub" }).unwrap();
        r = v;
    }
    writeln!(src, "  return {r}\n}}").unwrap();
    src
}

fn check_slp_program(seed: u64, src: &str, passes: &[&str]) -> bool {
    let (orig, opt, changed) = run_fuzz_passes(seed, src, passes);
    let ty = orig.decls.func(orig.decls.func_by_name("kern").unwrap()).sig.params[3].ty;
    let (esz, buf) = (ty.bytes() as u64, fill_typed_buf(seed ^ 0x5151, 1024, ty));
    let inv = match ty { Type::F32 => Val::f32(0.75), Type::F64 => Val::f64(0.75), Type::I32 => Val::i32(1234567), _ => Val::i64(-98765432123) };
    let mut r = Rng::new(seed ^ 0x5151);
    for _ in 0..24 {
        let base = 8 + r.below(16) as i64;
        let mut pick = || (if r.chance(1, 2) { base + r.below(6) as i64 - 3 } else { r.below(100) as i64 }) as u64;
        let (a, b, c) = (pick(), pick(), pick());
        check_shared_buf_kernel(&orig, &opt, "kern", &buf, |p| vec![Val::ptr(p + a * esz), Val::ptr(p + b * esz), Val::ptr(p + c * esz), inv]);
    }
    changed
}

pub(crate) fn fuzz_slp(seeds: std::ops::Range<u64>) -> (usize, usize) {
    let (mut packed, n) = (0, (seeds.end - seeds.start) as usize);
    for seed in seeds {
        if check_slp_program(seed, &gen_slp_block(seed), &["slp", "dce"]) { packed += 1; }
        let (orig, opt, changed) = run_fuzz_passes(seed, &gen_slp_loop(seed), &["slp", "dce"]);
        if changed { packed += 1; }
        let ty = orig.decls.func(orig.decls.func_by_name("kern").unwrap()).sig.params[1].ty;
        let cases: Vec<Vec<Val>> = [0i64, 1, 2, 5, 33].into_iter().flat_map(|nn| {
            [0.5f64, -3.0, f64::NAN, 1e200].into_iter().map(move |x| {
                vec![Val::i64(nn), match ty { Type::F64 => Val::f64(x), Type::F32 => Val::f32(x as f32), t => Val::new(t, x as i64 as u128) }]
            })
        }).collect();
        interp_check(&orig, &opt, "kern", &cases);
    }
    (packed, 2 * n)
}

#[test]
fn fuzz_slp_kernels() {
    let (p, n) = fuzz_slp(0..300);
    assert!(p * 6 > n, "only {p} of {n} SLP programs packed");
}

pub(crate) fn gen_slp_pairs(seed: u64) -> String {
    let mut g = Gen { rng: Rng::new(seed ^ 0x7a1e), out: String::new(), next: 10 };
    let (shape, depth, n, root, hsum) = (g.rng.next_u64(), 1 + g.rng.below(3) as u32, 2 + g.rng.below(5) as usize, g.rng.below(4), g.rng.chance(1, 2));
    let (mut body, mut acc, mut prev) = (Vec::new(), "v3".to_string(), None::<String>);
    for k in 0..n {
        let mut out = Vec::new();
        let vary = g.rng.chance(1, 10);
        let mut e = slp_expr(&mut g, Type::F64, shape, k, depth, vary, &mut out);
        if hsum {
            let (v, q, h, s) = (g.v(), g.v(), g.v(), g.v());
            out.extend([format!("{v} = load.v128 v1+{}", 8 * k), format!("{q} = vfmul.f64x2 {v}, {v}"), format!("{h} = vreduce_fadd.f64x2 {q}"), format!("{s} = fadd {h}, {e}")]);
            e = s;
        }
        if let Some(p) = prev.as_ref().filter(|_| g.rng.chance(1, 12)) { let s = g.v(); out.push(format!("{s} = fmul {e}, {p}")); e = s; }
        let (r, c) = (g.v(), g.v());
        match root {
            0 => out.extend([format!("{c} = fconst.f64 {:#x}", 0.01f64.to_bits()), format!("{r} = fdiv {c}, {e}")]),
            1 => out.push(format!("{r} = fdiv {e}, v3")),
            2 => out.push(format!("{r} = sqrt.f64 {e}")),
            _ => { let q = g.v(); out.extend([format!("{q} = sqrt.f64 {e}"), format!("{c} = fmul {e}, {q}"), format!("{r} = fdiv v3, {c}")]); }
        }
        let a = g.v();
        out.push(format!("{a} = fadd {acc}, {r}"));
        acc = a;
        if g.rng.chance(1, 3) { out.push(format!("store {r}, v0+{}", 8 * k)); }
        if g.rng.chance(1, 4) { let a = g.v(); out.push(format!("{a} = fmul {acc}, {e}")); acc = a; }
        if g.rng.chance(1, 10) { out.push(format!("store v3, v2+{}", 8 * g.rng.below(4))); }
        prev = Some(r);
        body.extend(out);
    }
    slp_program(Type::F64, &body, &acc)
}

pub(crate) fn fuzz_slp_pairs(seeds: std::ops::Range<u64>) -> (usize, usize) {
    let (mut packed, n) = (0, (seeds.end - seeds.start) as usize);
    for seed in seeds {
        let src = gen_slp_pairs(seed);
        if check_slp_program(seed, &src, &["slp_pairs", "dce"]) { packed += 1; }
        check_slp_program(seed, &src, &["slp", "dce", "slp_pairs", "dce"]);
    }
    (packed, n)
}

#[test]
fn fuzz_slp_pair_kernels() {
    let (p, n) = fuzz_slp_pairs(0..400);
    assert!(p * 5 > n, "only {p} of {n} division-pair programs packed");
}

#[test]
#[ignore]
fn fuzz_slp_long() {
    let n: u64 = std::env::var("FORGE_FUZZ_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(5000);
    let start: u64 = std::env::var("FORGE_FUZZ_START").ok().and_then(|s| s.parse().ok()).unwrap_or(100_000);
    let (p, n) = fuzz_slp(start..start + n);
    eprintln!("packed {p} of {n} SLP programs");
    let (p, n) = fuzz_slp_pairs(start..start + n as u64);
    eprintln!("packed {p} of {n} division-pair programs");
}

// --------------------------------------------------- mixed-width loop fuzzer

fn gen_mixed_width_kernel(seed: u64, feat: &str) -> String {
    let mut rng = Rng::new(seed ^ 0x51a7_c0de);
    let mut next = 100u32;
    let int_tys = [Type::I8, Type::I16, Type::I32, Type::I64];
    let sh = |t: Type| t.bytes().trailing_zeros();
    let (use_stride2, use_float, n_reds) = (rng.chance(1, 4), rng.chance(1, 3), rng.below(4) as usize);
    let do_store = n_reds == 0 || rng.chance(2, 3);
    let t0 = int_tys[rng.below(4) as usize];
    let t1 = if use_stride2 { t0 } else { int_tys[rng.below(4) as usize] };
    let t2 = int_tys[rng.below(4) as usize];
    let store_ty = if use_float && rng.chance(1, 2) { Type::F32 } else { int_tys[rng.below(4) as usize] };

    let mut red_specs = Vec::new();
    for _ in 0..n_reds {
        let acc_ty = int_tys[1 + rng.below(3) as usize];
        let op = ["iadd", "iadd", "isub", "smin", "smax", "umin"][rng.below(6) as usize];
        let widen = (matches!(op, "iadd" | "isub") && rng.chance(2, 3)).then(|| {
            let narrower: Vec<Type> = int_tys.iter().copied().filter(|t| t.bits() < acc_ty.bits()).collect();
            (narrower[rng.below(narrower.len() as u64) as usize], rng.chance(1, 2))
        });
        red_specs.push((acc_ty, op, widen));
    }

    let (mut vals, mut body) = (Vec::<(String, Type)>::new(), String::new());
    let emit = |next: &mut u32, body: &mut String, rhs: String| { *next += 1; let v = format!("v{}", *next); writeln!(body, "  {v} = {rhs}").unwrap(); v };
    let load_at = |next: &mut u32, body: &mut String, ptr: &str, ty: Type, s: u32| {
        let sv = emit(next, body, format!("iconst.i64 {s}"));
        let off = emit(next, body, format!("ishl i, {sv}"));
        let addr = emit(next, body, format!("iadd {ptr}, {off}"));
        (addr.clone(), emit(next, body, format!("load.{ty} notrap {addr}")))
    };
    if use_stride2 {
        let (addr, ev) = load_at(&mut next, &mut body, "p0", t0, sh(t0) + 1);
        vals.push((ev, t0));
        vals.push((emit(&mut next, &mut body, format!("load.{t0} notrap {addr}+{}", t0.bytes())), t0));
    } else {
        for (ptr, ty) in [("p0", t0), ("p1", t1)] {
            vals.push((load_at(&mut next, &mut body, ptr, ty, sh(ty)).1, ty));
        }
    }
    vals.push((load_at(&mut next, &mut body, "p2", t2, sh(t2)).1, t2));
    if use_float { vals.push((load_at(&mut next, &mut body, "pf", Type::F32, 2).1, Type::F32)); }

    let coerce = |rng: &mut Rng, next: &mut u32, body: &mut String, vals: &[(String, Type)], want: Type| -> String {
        let (v, ft) = vals[rng.below(vals.len() as u64) as usize].clone();
        if ft == want { return v; }
        if want == Type::F32 {
            let iv = if ft.bits() > 32 { emit(next, body, format!("trunc.i32 {v}")) } else { v };
            emit(next, body, format!("{}.f32 {iv}", if rng.chance(1, 2) { "stof" } else { "utof" }))
        } else if ft == Type::F32 {
            let i32v = emit(next, body, format!("{}.i32 {v}", if rng.chance(1, 2) { "ftos_sat" } else { "ftou_sat" }));
            match want.bits().cmp(&32) {
                std::cmp::Ordering::Equal => i32v,
                std::cmp::Ordering::Less => emit(next, body, format!("trunc.{want} {i32v}")),
                std::cmp::Ordering::Greater => emit(next, body, format!("{}.{want} {i32v}", if rng.chance(1, 2) { "uext" } else { "sext" })),
            }
        } else if ft.bits() < want.bits() {
            emit(next, body, format!("{}.{want} {v}", if rng.chance(1, 2) { "uext" } else { "sext" }))
        } else {
            emit(next, body, format!("trunc.{want} {v}"))
        }
    };

    for _ in 0..3 + rng.below(4) {
        let (res, ty) = match rng.below(7) {
            0 => { let dst = int_tys[rng.below(4) as usize]; (coerce(&mut rng, &mut next, &mut body, &vals, dst), dst) }
            1 => {
                let ty = int_tys[rng.below(4) as usize];
                let a = coerce(&mut rng, &mut next, &mut body, &vals, ty);
                let b = if rng.chance(1, 3) { emit(&mut next, &mut body, format!("iconst.{ty} {}", [-1i64, 1, 7, 15, 0x55][rng.below(5) as usize])) } else { coerce(&mut rng, &mut next, &mut body, &vals, ty) };
                (emit(&mut next, &mut body, format!("{} {a}, {b}", ["iadd", "isub", "band", "bor", "bxor", "smin", "smax"][rng.below(7) as usize])), ty)
            }
            2 => {
                let ty = int_tys[rng.below(4) as usize];
                let a = coerce(&mut rng, &mut next, &mut body, &vals, ty);
                let amt = if rng.chance(1, 2) { emit(&mut next, &mut body, format!("iconst.{ty} {}", 1 + rng.below((ty.bits() - 1) as u64))) } else { coerce(&mut rng, &mut next, &mut body, &vals, ty) };
                (emit(&mut next, &mut body, format!("{} {a}, {amt}", ["ishl", "ushr", "sshr"][rng.below(3) as usize])), ty)
            }
            3 => {
                let cond = if use_float && rng.chance(1, 2) {
                    let (a, b) = (coerce(&mut rng, &mut next, &mut body, &vals, Type::F32), coerce(&mut rng, &mut next, &mut body, &vals, Type::F32));
                    emit(&mut next, &mut body, format!("fcmp {} {a}, {b}", ["lt", "le", "gt", "ge", "eq", "ne"][rng.below(6) as usize]))
                } else {
                    let ty = int_tys[rng.below(4) as usize];
                    let (a, b) = (coerce(&mut rng, &mut next, &mut body, &vals, ty), coerce(&mut rng, &mut next, &mut body, &vals, ty));
                    emit(&mut next, &mut body, format!("icmp {} {a}, {b}", INT_CC[rng.below(INT_CC.len() as u64) as usize]))
                };
                let dst = int_tys[1 + rng.below(3) as usize];
                (emit(&mut next, &mut body, format!("{}.{dst} {cond}", if rng.chance(1, 2) { "sext" } else { "uext" })), dst)
            }
            4 => {
                let cond = if rng.chance(3, 4) {
                    let ty = int_tys[rng.below(4) as usize];
                    let (a, b) = (coerce(&mut rng, &mut next, &mut body, &vals, ty), coerce(&mut rng, &mut next, &mut body, &vals, ty));
                    emit(&mut next, &mut body, format!("icmp {} {a}, {b}", INT_CC[rng.below(INT_CC.len() as u64) as usize]))
                } else { let cty = int_tys[rng.below(3) as usize]; coerce(&mut rng, &mut next, &mut body, &vals, cty) };
                let dst = if use_float && rng.chance(1, 3) { Type::F32 } else { int_tys[rng.below(4) as usize] };
                let (t, f_v) = (coerce(&mut rng, &mut next, &mut body, &vals, dst), coerce(&mut rng, &mut next, &mut body, &vals, dst));
                (emit(&mut next, &mut body, format!("select {cond}, {t}, {f_v}")), dst)
            }
            5 if use_float => {
                let (a, b) = (coerce(&mut rng, &mut next, &mut body, &vals, Type::F32), coerce(&mut rng, &mut next, &mut body, &vals, Type::F32));
                (emit(&mut next, &mut body, format!("{} {a}, {b}", ["fadd", "fsub", "fmul"][rng.below(3) as usize])), Type::F32)
            }
            _ => {
                let ty = int_tys[rng.below(3) as usize];
                let a = coerce(&mut rng, &mut next, &mut body, &vals, ty);
                let m1 = emit(&mut next, &mut body, format!("iconst.{ty} -1"));
                (emit(&mut next, &mut body, format!("bxor {a}, {m1}")), ty)
            }
        };
        vals.push((res, ty));
    }
    if do_store {
        let sv = coerce(&mut rng, &mut next, &mut body, &vals, store_ty);
        let s = emit(&mut next, &mut body, format!("iconst.i64 {}", sh(store_ty)));
        let off = emit(&mut next, &mut body, format!("ishl i, {s}"));
        let addr = emit(&mut next, &mut body, format!("iadd pd, {off}"));
        writeln!(body, "  store notrap {sv}, {addr}").unwrap();
    }

    let (mut init_decls, mut exit_hash, mut h_var) = (String::new(), String::new(), "z".to_string());
    let (mut init_args, mut hdr_params, mut next_args) = (vec!["z".into()], vec!["i: i64".into()], vec!["ni".into()]);
    for (idx, &(acc_ty, op, widen)) in red_specs.iter().enumerate() {
        let (acc, nacc, init_v) = (format!("acc{idx}"), format!("nacc{idx}"), format!("init{idx}"));
        writeln!(init_decls, "  {init_v} = iconst.{acc_ty} 0").unwrap();
        init_args.push(init_v);
        hdr_params.push(format!("{acc}: {acc_ty}"));
        next_args.push(nacc.clone());
        let term = if let Some((ft, signed)) = widen {
            let narrow = coerce(&mut rng, &mut next, &mut body, &vals, ft);
            emit(&mut next, &mut body, format!("{}.{acc_ty} {narrow}", if signed { "sext" } else { "uext" }))
        } else { coerce(&mut rng, &mut next, &mut body, &vals, acc_ty) };
        writeln!(body, "  {nacc} = {op} {acc}, {term}").unwrap();
        let ext64 = if acc_ty == Type::I64 { acc } else { emit(&mut next, &mut exit_hash, format!("uext.i64 {acc}")) };
        let m = emit(&mut next, &mut exit_hash, format!("imul {h_var}, c131"));
        h_var = emit(&mut next, &mut exit_hash, format!("bxor {m}, {ext64}"));
    }

    format!(
        "func @kernel(i64, i64, i64, i64, i64, i64) -> i64 export{feat} {{\n  noalias_args 0 1 2 3 4\nblock0(p0: i64, p1: i64, p2: i64, pf: i64, pd: i64, n: i64):\n  z = iconst.i64 0\n  one = iconst.i64 1\n  c131 = iconst.i64 131\n{init_decls}  jump block1({})\nblock1({}):\n  go = icmp ult i, n\n  brif go, block2, block3\nblock2:\n{body}  ni = iadd i, one\n  jump block1({})\nblock3:\n{exit_hash}  return {h_var}\n}}\n",
        init_args.join(", "), hdr_params.join(", "), next_args.join(", "),
    )
}

#[test]
fn fuzz_mixed_width_loop_vectorize() {
    let (mut vec_sse, mut vec_avx2, mut vec_v256, mut vec_arm) = (0usize, 0usize, 0usize, 0usize);
    let counts = [0i64, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 33];
    let (b0, b1, b2, bd) = (fill_bytes(10, 768), fill_bytes(11, 768), fill_bytes(12, 768), vec![0u8; 768]);
    let bf: Vec<u8> = (0..192i32).flat_map(|i| (((i - 16) as f32) * 0.25).to_le_bytes()).collect();
    for seed in 0..200u64 {
        for (label, feat, x86) in [("sse", "", true), ("avx2", " target_features \"avx2\"", true), ("aarch64", "", false)] {
            let (orig, opt, changed) = vec_x86(&gen_mixed_width_kernel(seed, feat), x86, OptLevel::O3);
            if !changed { continue; }
            match label {
                "sse" => vec_sse += 1,
                "avx2" => { vec_avx2 += 1; vec_v256 += usize::from(has_v256(&opt, "kernel")); }
                _ => vec_arm += 1,
            }
            for &n in &counts {
                check_buf_kernel(&orig, &opt, "kernel", &[&b0, &b1, &b2, &bf, &bd], |p| {
                    vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::ptr(p[2]), Val::ptr(p[3]), Val::ptr(p[4]), Val::i64(n)]
                });
            }
        }
    }
    assert!(vec_sse >= 50 && vec_avx2 >= 60 && vec_v256 >= 30 && vec_arm >= 60, "sse={vec_sse} avx2={vec_avx2} v256={vec_v256} arm={vec_arm}");
}

// --------------------------------------------------- targeted soundness tests

#[test]
fn avx2_v256_wide_loops_fallbacks_and_reductions() {
    let make = |feat: &str, ty: &str, shift: u32, op: &str, lim: &str| {
        simple_loop(
            "(i64, i64, i64)", feat, "  noalias_args 0 1\n", "dst: i64, src: i64, n0: i64",
            &format!("  sh = iconst.i64 {shift}\n  n = {lim}\n"),
            &format!("  off = ishl i, sh\n  p = iadd src, off\n  q = iadd dst, off\n  x = load.{ty} notrap p\n  {op}\n  store notrap y, q\n"),
        )
    };
    let dst = vec![0u8; 512];
    for (ty, shift, op, fty) in [
        ("i32", 2, "c = iconst.i32 13\n  y = iadd x, c", Type::I32),
        ("f32", 2, "c = fconst.f32 0x3fc00000\n  y = fmul x, c", Type::F32),
        ("i16", 1, "c = iconst.i16 7\n  y = imul x, c", Type::I16),
        ("i8", 0, "c = iconst.i8 3\n  y = iadd x, c", Type::I8),
        ("i64", 3, "c = iconst.i64 9\n  y = bxor x, c", Type::I64),
        ("f64", 3, "c = fconst.f64 0x4004000000000000\n  y = fadd x, c", Type::F64),
    ] {
        let sb = fill_typed_buf(42, 512, fty);
        let (orig, opt, ch) = vec_x86(&make(" target_features \"avx2\"", ty, shift, op, "iadd n0, z"), true, OptLevel::O3);
        assert!(ch && has_v256(&opt, "kernel"), "{ty} AVX2");
        for &n in EDGE_COUNTS {
            check_buf_kernel(&orig, &opt, "kernel", &[&dst, &sb], |p| vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::i64(n)]);
        }
        let (_, opt_sse, ch_sse) = vec_x86(&make("", ty, shift, op, "iadd n0, z"), true, OptLevel::O3);
        assert!(ch_sse && !has_v256(&opt_sse, "kernel") && has_v128(&opt_sse, "kernel"), "{ty} SSE");
    }
    // Short constant trip count (< 8) and non-native i64 sshr fall back to v128; i64 smin declined on x86-64.
    let (orig, opt, ch) = vec_x86(&make(" target_features \"avx2\"", "i32", 2, "c = iconst.i32 5\n  y = iadd x, c", "iconst.i64 4"), true, OptLevel::O3);
    assert!(ch && !has_v256(&opt, "kernel") && has_v128(&opt, "kernel"));
    check_buf_kernel(&orig, &opt, "kernel", &[&[0u8; 64], &fill_bytes(1, 64)], |p| vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::i64(4)]);
    let (_, opt_fb, ch_fb) = vec_x86(&make(" target_features \"avx2\"", "i64", 3, "c = iconst.i64 3\n  y = sshr x, c", "iadd n0, z"), true, OptLevel::O3);
    assert!(ch_fb && !has_v256(&opt_fb, "kernel") && has_v128(&opt_fb, "kernel"));
    assert!(!vec_x86(&make(" target_features \"avx2\"", "i64", 3, "c = iconst.i64 100\n  y = smin x, c", "iadd n0, z"), true, OptLevel::O3).2);

    // AVX2 v256 u8->u32 widening sum and grouped stereo f32x2 loop.
    let red_src = count_loop(" target_features \"avx2\"", "", "", "i32", "0", "  a = iadd p, i\n  b = load.i8 notrap a\n  w = uext.i32 b\n  nacc = iadd acc, w\n", "  r = uext.i64 acc\n  return r");
    let (orig, opt, ch) = vec_x86(&red_src, true, OptLevel::O3);
    assert!(ch && has_v256(&opt, "kernel"));
    let bytes: Vec<u8> = (1..=96u8).collect();
    for &n in &[0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 96] {
        check_buf_kernel(&orig, &opt, "kernel", &[&bytes], |p| vec![Val::ptr(p[0]), Val::i64(n)]);
    }

    let grp_src = simple_loop(
        "(i64, i64, i64, f32, f32)", " target_features \"avx2\"", "  noalias_args 0 1\n", "dst: i64, src: i64, n: i64, gl: f32, gr: f32",
        "  three = iconst.i64 3\n",
        "  off = ishl i, three\n  ps = iadd src, off\n  pd = iadd dst, off\n  l = load.f32 notrap ps\n  r = load.f32 notrap ps+4\n  ml = fmul l, gl\n  mr = fmul r, gr\n  store notrap ml, pd\n  store notrap mr, pd+4\n",
    );
    let (orig, opt, ch) = vec_x86(&grp_src, true, OptLevel::O3);
    assert!(ch && has_v256(&opt, "kernel"));
    let fbuf: Vec<u8> = (0..128u32).flat_map(|i| (i as f32).to_le_bytes()).collect();
    for &n in EDGE_COUNTS {
        check_buf_kernel(&orig, &opt, "kernel", &[&[0u8; 512], &fbuf], |p| vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::i64(n), Val::f32(0.5), Val::f32(1.5)]);
    }
}

#[test]
fn mixed_width_kernels_fptoi_and_regressions() {
    // 1. fill_samples_i32_fast (disjoint + overlapping out_exp/src) with MIN/MAX/0/-1 inputs.
    let fill_ir = |feat: &str, noalias: &str| simple_loop(
        "(i64, i64, i64, i64)", feat, noalias, "src: i64, out_val: i64, out_exp: i64, n: i64",
        "  two = iconst.i64 2\n  z32 = iconst.i32 0\n  one32 = iconst.i32 1\n  c23 = iconst.i32 23\n  c126 = iconst.i8 126\n",
        "  off4 = ishl i, two\n  ps = iadd src, off4\n  s = load.i32 notrap ps\n  neg = icmp slt s, z32\n  ns = ineg.i32 s\n  mag = select neg, ns, s\n  m1 = bor mag, one32\n  mf = utof.f32 m1\n  bits = bitcast.i32 mf\n  e32 = ushr bits, c23\n  e8 = trunc.i8 e32\n  exp = isub e8, c126\n  sh = ishl mag, one32\n  sgn32 = uext.i32 neg\n  packed = bor sh, sgn32\n  pv = iadd out_val, off4\n  store notrap packed, pv\n  pe = iadd out_exp, i\n  store notrap exp, pe\n",
    );
    let sbuf: Vec<u8> = (0..64i32).flat_map(|i| match i & 7 { 0 => i32::MIN, 1 => i32::MAX, 2 => 0, 3 => -1, _ => i.wrapping_mul(13).wrapping_sub(7) }.to_le_bytes()).collect();
    for (feat, expect_256) in [(" target_features \"avx2\"", true), ("", false)] {
        let (orig, opt, ch) = vec_x86(&fill_ir(feat, "  noalias_args 0 1 2\n"), true, OptLevel::O3);
        assert!(ch && has_v256(&opt, "kernel") == expect_256);
        for &n in EDGE_COUNTS {
            check_buf_kernel(&orig, &opt, "kernel", &[&sbuf, &[0u8; 256], &[0u8; 64]], |p| vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::ptr(p[2]), Val::i64(n)]);
        }
        let (oa, opta, cha) = vec_x86(&fill_ir(feat, ""), true, OptLevel::O3);
        assert!(cha);
        for &disp in &[0u64, 1, 4, 8, 16, 32] {
            for &n in &[0i64, 1, 4, 7, 8, 9, 16, 17, 32] {
                check_buf_kernel(&oa, &opta, "kernel", &[&sbuf, &[0u8; 256]], |p| vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::ptr(p[0] + disp), Val::i64(n)]);
            }
        }
    }

    // 2. Widening u8 + i16 -> i32 -> f32 + bool store + fptoi saturating NaN/-0.0/subnorm/inf edge cases.
    let widen_src = simple_loop(
        "(i64, i64, i64, i64, i64)", " target_features \"avx2\"", "  noalias_args 0 1 2 3\n", "a8: i64, b16: i64, out_f32: i64, out_flag: i64, n: i64",
        "  two = iconst.i64 2\n  c100 = iconst.i32 100\n  c_alt = iconst.i32 -50\n",
        "  p8 = iadd a8, i\n  x8 = load.i8 notrap p8\n  off2 = ishl i, one\n  p16 = iadd b16, off2\n  y16 = load.i16 notrap p16\n  xu = uext.i32 x8\n  ys = sext.i32 y16\n  sum = iadd xu, ys\n  big = icmp sgt sum, c100\n  picked = select x8, sum, c_alt\n  flt = stof.f32 picked\n  off4 = ishl i, two\n  pf = iadd out_f32, off4\n  store notrap flt, pf\n  pflag = iadd out_flag, i\n  store notrap big, pflag\n",
    );
    let (orig, opt, ch) = vec_x86(&widen_src, true, OptLevel::O3);
    assert!(ch && has_v256(&opt, "kernel"));
    let (a8, b16) = (fill_bytes(7, 64), fill_bytes(8, 128));
    for &n in EDGE_COUNTS {
        check_buf_kernel(&orig, &opt, "kernel", &[&a8, &b16, &[0u8; 256], &[0u8; 64]], |p| vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::ptr(p[2]), Val::ptr(p[3]), Val::i64(n)]);
    }
    let fptoi_src = simple_loop(
        "(i64, i64, i64, i64)", "", "  noalias_args 0 1 2\n", "src: i64, dst_s: i64, dst_u: i64, n: i64",
        "  two = iconst.i64 2\n",
        "  off = ishl i, two\n  pf = iadd src, off\n  x = load.f32 notrap pf\n  s8 = ftos_sat.i8 x\n  u8 = ftou_sat.i8 x\n  ps = iadd dst_s, i\n  pu = iadd dst_u, i\n  store notrap s8, ps\n  store notrap u8, pu\n",
    );
    let fvals = le_u32s(&[0x7fc0_0000, 0x8000_0000, 1, 0xff80_0000, 0x7f80_0000, 0x437f_0000, 0x4380_0000, 0xc300_0000, 0x42fe_0000, 0xbf00_0000, 0x3f80_0000, 0, 0x7f7f_ffff, 0xff7f_ffff, 0x4248_0000, 0xc248_0000]);
    let (orig, opt, ch) = vec_x86(&fptoi_src, true, OptLevel::O3);
    assert!(ch);
    for n in 0..=16i64 {
        check_buf_kernel(&orig, &opt, "kernel", &[&fvals, &[0u8; 16], &[0u8; 16]], |p| vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::ptr(p[2]), Val::i64(n)]);
    }

    // 3. Fixpoint widening reduction demotion (both param orders across SSE/AVX2/AArch64).
    let (p8, p16a, p16b) = (fill_bytes(21, 128), fill_bytes(22, 256), fill_bytes(23, 256));
    for (init_a, hdr_p, next_a) in [
        ("z, z64, z16, z32", "i: i64, accb: i64, acc16: i16, acca: i32", "ni, naccb, nacc16, nacca"),
        ("z, z32, z16, z64", "i: i64, acca: i32, acc16: i16, accb: i64", "ni, nacca, nacc16, naccb"),
    ] {
        for (feat, x86) in [("", true), (" target_features \"avx2\"", true), ("", false)] {
            let src = format!(
                "func @kernel(i64, i64, i64, i64) -> i64 export{feat} {{\nblock0(p8: i64, p16a: i64, p16b: i64, n: i64):\n  z = iconst.i64 0\n  one = iconst.i64 1\n  z64 = iconst.i64 0\n  z16 = iconst.i16 0\n  z32 = iconst.i32 0\n  neg1 = iconst.i16 -1\n  jump block1({init_a})\nblock1({hdr_p}):\n  go = icmp ult i, n\n  brif go, block2, block3\nblock2:\n  a8 = iadd p8, i\n  v8 = load.i8 notrap a8\n  e8 = uext.i64 v8\n  naccb = iadd accb, e8\n  off2 = ishl i, one\n  a16a = iadd p16a, off2\n  v16a = load.i16 notrap a16a\n  nacc16 = iadd acc16, v16a\n  a16b = iadd p16b, off2\n  v16b = load.i16 notrap a16b\n  inv16 = bxor v16b, neg1\n  e16 = uext.i32 inv16\n  nacca = iadd acca, e16\n  ni = iadd i, one\n  jump block1({next_a})\nblock3:\n  r16 = uext.i64 acc16\n  r32 = uext.i64 acca\n  c131 = iconst.i64 131\n  h1 = imul accb, c131\n  h2 = bxor h1, r16\n  h3 = imul h2, c131\n  h4 = bxor h3, r32\n  return h4\n}}\n"
            );
            let (orig, opt, ch) = vec_x86(&src, x86, OptLevel::O3);
            assert!(ch);
            for n in (0..=17i64).chain([31, 32, 33]) {
                check_buf_kernel(&orig, &opt, "kernel", &[&p8, &p16a, &p16b], |p| vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::ptr(p[2]), Val::i64(n)]);
            }
        }
    }

    // 4. `sext` of compare mask yields 0 or 1 (never -1) across all int/float width pairs.
    for (cty, csh, cop, dty, dsh, fty) in [
        ("i8", 0, "icmp slt", "i16", 1, Type::I8), ("i8", 0, "icmp slt", "i32", 2, Type::I8),
        ("i16", 1, "icmp slt", "i32", 2, Type::I16), ("i32", 2, "icmp slt", "i16", 1, Type::I32),
        ("i32", 2, "icmp slt", "i32", 2, Type::I32), ("i32", 2, "icmp slt", "i64", 3, Type::I32),
        ("i64", 3, "icmp slt", "i32", 2, Type::I64), ("i64", 3, "icmp slt", "i64", 3, Type::I64),
        ("f32", 2, "fcmp lt", "i16", 1, Type::F32), ("f32", 2, "fcmp lt", "i32", 2, Type::F32),
        ("f32", 2, "fcmp lt", "i64", 3, Type::F32), ("f64", 3, "fcmp lt", "i32", 2, Type::F64),
        ("f64", 3, "fcmp lt", "i64", 3, Type::F64),
    ] {
        let (bx, by) = (fill_typed_buf(31, 512, fty), fill_typed_buf(32, 512, fty));
        for (avx, feat, x86) in [(false, "", true), (true, " target_features \"avx2\"", true), (false, "", false)] {
            let src = simple_loop(
                "(i64, i64, i64, i64)", feat, "  noalias_args 0 1 2\n", "px: i64, py: i64, pd: i64, n: i64",
                &format!("  cs = iconst.i64 {csh}\n  ds = iconst.i64 {dsh}\n"),
                &format!("  coff = ishl i, cs\n  ax = iadd px, coff\n  ay = iadd py, coff\n  x = load.{cty} notrap ax\n  y = load.{cty} notrap ay\n  c = {cop} x, y\n  s = sext.{dty} c\n  doff = ishl i, ds\n  ad = iadd pd, doff\n  store notrap s, ad\n"),
            );
            let (orig, opt, ch) = vec_x86(&src, x86, OptLevel::O3);
            assert!(ch && (!avx || has_v256(&opt, "kernel")), "{cty}->{dty}");
            for &n in EDGE_COUNTS {
                check_buf_kernel(&orig, &opt, "kernel", &[&bx, &by, &[0u8; 512]], |p| vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::ptr(p[2]), Val::i64(n)]);
            }
        }
    }
}

#[test]
fn variable_shifts_and_uitofp_targets() {
    let (sb, shb) = (fill_bytes(51, 256), (0..64u8).map(|i| i.wrapping_mul(3)).collect::<Vec<_>>());
    for shift_op in ["ishl", "ushr", "sshr"] {
        let make = |feat: &str| simple_loop(
            "(i64, i64, i64, i64, f32)", feat, "  noalias_args 0 1 2\n", "src: i64, shifts: i64, dst: i64, n: i64, step: f32",
            "  two = iconst.i64 2\n",
            &format!("  off4 = ishl i, two\n  ps = iadd src, off4\n  x = load.i32 notrap ps\n  psh = iadd shifts, i\n  s8 = load.i8 notrap psh\n  s32 = uext.i32 s8\n  y = {shift_op} x, s32\n  flt = utof.f32 y\n  scaled = fmul flt, step\n  pd = iadd dst, off4\n  store notrap scaled, pd\n"),
        );
        let (orig, opt, ch) = vec_x86(&make(" target_features \"avx2\""), true, OptLevel::O3);
        assert!(ch && has_v256(&opt, "kernel"), "AVX2 {shift_op}");
        for &n in EDGE_COUNTS {
            check_buf_kernel(&orig, &opt, "kernel", &[&sb, &shb, &[0u8; 256]], |p| vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::ptr(p[2]), Val::i64(n), Val::f32(0.15625)]);
        }
        assert!(!vec_x86(&make(""), true, OptLevel::O3).2, "SSE2 {shift_op} must stay scalar");
        let (oa, opta, cha) = vec_x86(&make(""), false, OptLevel::O3);
        assert!(cha && !has_v256(&opta, "kernel") && has_v128(&opta, "kernel"));
        for &n in EDGE_COUNTS {
            check_buf_kernel(&oa, &opta, "kernel", &[&sb, &shb, &[0u8; 256]], |p| vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::ptr(p[2]), Val::i64(n), Val::f32(0.15625)]);
        }
    }
}

#[test]
fn conditional_count_widening_nans_masks_and_large_trips() {
    let counts = [0i64, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65, 129];
    let b256 = fill_bytes(61, 1024);
    let mask_expr = |form: &str, aty: &str| match form {
        "bxor" => "  z8 = iconst.i8 0\n  w = bxor c, z8".into(),
        "uext" => format!("  w = uext.{aty} c"),
        "sext" => format!("  w = sext.{aty} c"),
        "sel10" => format!("  k1 = iconst.{aty} 1\n  k0 = iconst.{aty} 0\n  w = select c, k1, k0"),
        _ => format!("  k1 = iconst.{aty} 1\n  k0 = iconst.{aty} 0\n  w = select c, k0, k1"),
    };

    // 1. Widening integer mask counts across widths, forms, ops, and targets.
    for (ety, sh, cc, aty, form, rop, init, th) in [
        ("i8", 0, "eq", "i16", "uext", "iadd", "7", Val::i8(-12)),
        ("i8", 0, "ugt", "i32", "uext", "iadd", "4294967292", Val::i8(-12)),
        ("i8", 0, "slt", "i64", "uext", "iadd", "0", Val::i8(-12)),
        ("i8", 0, "sge", "i64", "sext", "isub", "1000", Val::i8(-12)),
        ("i8", 0, "ne", "i64", "sel10", "iadd", "5", Val::i8(-12)),
        ("i8", 0, "eq", "i64", "sel01", "isub", "500", Val::i8(-12)),
        ("i16", 1, "slt", "i32", "uext", "iadd", "11", Val::i16(1000)),
        ("i16", 1, "sgt", "i64", "uext", "iadd", "0", Val::i16(1000)),
        ("i16", 1, "ule", "i64", "sel01", "iadd", "19", Val::i16(1000)),
        ("i32", 2, "sgt", "i64", "uext", "iadd", "0", Val::i32(-500_000)),
        ("i32", 2, "slt", "i64", "sext", "isub", "42", Val::i32(-500_000)),
        ("i32", 2, "eq", "i64", "sel10", "iadd", "99", Val::i32(-500_000)),
        ("i32", 2, "ne", "i64", "sel01", "isub", "99", Val::i32(-500_000)),
    ] {
        let ret = if aty == "i64" { "  return acc" } else { "  r = uext.i64 acc\n  return r" };
        let body_ir = format!("  sh = iconst.i64 {sh}\n  off = ishl i, sh\n  at = iadd p, off\n  x = load.{ety} notrap at\n  c = icmp {cc} x, th\n{}\n  nacc = {rop} acc, w\n", mask_expr(form, aty));
        for (feat, x86, v256) in [("", false, false), ("", true, false), (" target_features \"avx2\"", true, true)] {
            let src = count_loop(feat, &format!(", {ety}"), &format!(", th: {ety}"), aty, init, &body_ir, ret);
            let (orig, opt, ch) = vec_x86(&src, x86, OptLevel::O3);
            assert!(ch && has_load_ty(&opt, "kernel", if v256 { Type::V256 } else { Type::V128 }));
            for &n in &counts { check_buf_kernel(&orig, &opt, "kernel", &[&b256], |p| vec![Val::ptr(p[0]), Val::i64(n), th]); }
        }
    }

    // 2. f32/f64 conditional counts with +qNaN, -qNaN, sNaN, -0.0, +0.0, +/-inf.
    let f32_pat = [0x7fc0_0000u32, 0xffc0_0000, 0x8000_0000, 0, 0xff80_0000, 0x7f80_0000, (-3.5f32).to_bits(), 0.25f32.to_bits(), 1.0f32.to_bits(), 1.5f32.to_bits(), 2.0f32.to_bits(), (-0.001f32).to_bits(), 0x7f80_0001, 100.0f32.to_bits(), (-100.0f32).to_bits(), 1.0f32.to_bits()];
    let f32_buf: Vec<u8> = (0..8).flat_map(|_| le_u32s(&f32_pat)).collect();
    for (cc, aty, form) in [("gt", "i32", "uext"), ("gt", "i64", "uext"), ("ne", "i64", "uext"), ("le", "i64", "sel01"), ("eq", "i64", "sel10")] {
        let ret = if aty == "i64" { "  return acc" } else { "  r = uext.i64 acc\n  return r" };
        let body_ir = format!("  sh = iconst.i64 2\n  off = ishl i, sh\n  at = iadd p, off\n  x = load.f32 notrap at\n  c = fcmp {cc} x, th\n{}\n  nacc = iadd acc, w\n", mask_expr(form, aty));
        for (feat, x86, v256) in [("", false, false), ("", true, false), (" target_features \"avx2\"", true, true)] {
            let src = count_loop(feat, ", f32", ", th: f32", aty, "3", &body_ir, ret);
            let (orig, opt, ch) = vec_x86(&src, x86, OptLevel::O3);
            assert!(ch && has_load_ty(&opt, "kernel", if v256 { Type::V256 } else { Type::V128 }));
            for n in [0i64, 1, 3, 4, 7, 8, 15, 16, 17, 33, 65, 128] { check_buf_kernel(&orig, &opt, "kernel", &[&f32_buf], |p| vec![Val::ptr(p[0]), Val::i64(n), Val::f32(1.0)]); }
        }
    }
    let f64_buf: Vec<u8> = (0..8).flat_map(|_| le_u64s(&[0x7ff8_0000_0000_0000, 0xfff8_0000_0000_0000, (-0.0f64).to_bits(), 0, 2.5f64.to_bits(), (-2.5f64).to_bits(), f64::INFINITY.to_bits(), f64::NEG_INFINITY.to_bits()])).collect();
    for (feat, x86) in [("", false), ("", true), (" target_features \"avx2\"", true)] {
        let src = count_loop(feat, ", f64", ", th: f64", "i32", "5", "  sh = iconst.i64 3\n  off = ishl i, sh\n  at = iadd p, off\n  x = load.f64 notrap at\n  c = fcmp gt x, th\n  w = uext.i32 c\n  nacc = iadd acc, w\n", "  r = uext.i64 acc\n  return r");
        let (orig, opt, ch) = vec_x86(&src, x86, OptLevel::O3);
        assert!(ch);
        for n in [0i64, 1, 2, 3, 4, 7, 8, 9, 17, 33, 64] { check_buf_kernel(&orig, &opt, "kernel", &[&f64_buf], |p| vec![Val::ptr(p[0]), Val::i64(n), Val::f64(0.0)]); }
    }

    // 3. Large trip counts (>256 and >65536) must never overflow narrow lanes.
    let zeros = vec![0u8; 132_096];
    for (ety, sh, aty, th, trips) in [("i8", 0, "i32", Val::i8(0), &[260i64, 513, 66_000][..]), ("i8", 0, "i64", Val::i8(0), &[260i64, 513, 66_000][..]), ("i16", 1, "i64", Val::i16(0), &[260i64, 66_000][..])] {
        let ret = if aty == "i64" { "  return acc" } else { "  r = uext.i64 acc\n  return r" };
        let body_ir = format!("  sh = iconst.i64 {sh}\n  off = ishl i, sh\n  at = iadd p, off\n  x = load.{ety} notrap at\n  c = icmp eq x, t\n  w = uext.{aty} c\n  nacc = iadd acc, w\n");
        for (feat, x86) in [("", false), ("", true), (" target_features \"avx2\"", true)] {
            let src = count_loop(feat, &format!(", {ety}"), &format!(", t: {ety}"), aty, "0", &body_ir, ret);
            let (orig, opt, ch) = vec_x86(&src, x86, OptLevel::O3);
            assert!(ch);
            for &n in trips {
                assert_eq!(run_single_buf(&opt, "kernel", &[&zeros], |p| vec![Val::ptr(p[0]), Val::i64(n), th]).0, Ok(vec![Val::i64(n)]));
                if n <= 1024 { check_buf_kernel(&orig, &opt, "kernel", &[&zeros[..2048]], |p| vec![Val::ptr(p[0]), Val::i64(n), th]); }
            }
        }
    }

    // 4. Mask combinators, same-width counts (no dead vband), bottom-tested psadbw shape, x86 signed widening without 64-bit vsshr.
    let i32_buf: Vec<u8> = (0..128i32).flat_map(|i| (i.wrapping_mul(37) - 64).to_le_bytes()).collect();
    for comb in ["  m = band c1, c2", "  m = bor c1, c2", "  m = bxor c1, c2", "  k1 = iconst.i8 1\n  m = bxor c1, k1", "  k0 = iconst.i8 0\n  m = select c1, c2, k0", "  k1 = iconst.i8 1\n  m = select c1, k1, c2", "  k0 = iconst.i8 0\n  m = select c1, k0, c2", "  k1 = iconst.i8 1\n  m = select c1, c2, k1"] {
        let body_ir = format!("  sh = iconst.i64 2\n  off = ishl i, sh\n  at = iadd p, off\n  x = load.i32 notrap at\n  c1 = icmp sgt x, lo\n  c2 = icmp slt x, hi\n{comb}\n  w = uext.i64 m\n  nacc = iadd acc, w\n");
        for (feat, x86, v256) in [("", false, false), ("", true, false), (" target_features \"avx2\"", true, true)] {
            let src = count_loop(feat, ", i32, i32", ", lo: i32, hi: i32", "i64", "0", &body_ir, "  return acc");
            let (orig, opt, ch) = vec_x86(&src, x86, OptLevel::O3);
            assert!(ch && has_load_ty(&opt, "kernel", if v256 { Type::V256 } else { Type::V128 }));
            for n in [0i64, 1, 3, 4, 7, 8, 15, 16, 33, 65, 100] { check_buf_kernel(&orig, &opt, "kernel", &[&i32_buf], |p| vec![Val::ptr(p[0]), Val::i64(n), Val::i32(100), Val::i32(2500)]); }
        }
    }
    for (ty, sh, form, rop, th) in [("i8", 0, "bxor", "iadd", Val::i8(0)), ("i16", 1, "sext", "iadd", Val::i16(0)), ("i32", 2, "sel10", "iadd", Val::i32(0)), ("i32", 2, "sel01", "isub", Val::i32(0)), ("i64", 3, "uext", "isub", Val::i64(0)), ("i64", 3, "sel01", "iadd", Val::i64(0))] {
        let ret = if ty == "i64" { "  return acc" } else { "  r = uext.i64 acc\n  return r" };
        let body_ir = format!("  sh = iconst.i64 {sh}\n  off = ishl i, sh\n  at = iadd p, off\n  x = load.{ty} notrap at\n  c = icmp sgt x, th\n{}\n  nacc = {rop} acc, w\n", mask_expr(form, ty));
        for (feat, x86) in [("", false), ("", true), (" target_features \"avx2\"", true)] {
            let src = count_loop(feat, &format!(", {ty}"), &format!(", th: {ty}"), ty, "13", &body_ir, ret);
            let (orig, opt, ch) = vec_x86(&src, x86, OptLevel::O3);
            assert!(ch && (ty == "i8" || count_insts(body(&opt, "kernel"), |d| matches!(d, InstData::VBinary { op: BinaryOp::Band, .. })) == 0));
            for n in [0i64, 1, 4, 7, 8, 15, 16, 33, 65] { check_buf_kernel(&orig, &opt, "kernel", &[&b256], |p| vec![Val::ptr(p[0]), Val::i64(n), th]); }
        }
    }
    let seq_u8: Vec<u8> = (0..140u8).collect();
    for (ety, sh, aty, th) in [("i8", 0, "i64", Val::i8(25)), ("i8", 0, "i32", Val::i8(25)), ("i32", 2, "i64", Val::i32(25))] {
        let ret = if aty == "i64" { "  return r" } else { "  e = uext.i64 r\n  return e" };
        for (feat, x86, v256) in [("", false, false), ("", true, false), (" target_features \"avx2\"", true, true)] {
            let src = format!(
                "func @kernel(i64, i64, {ety}) -> i64 export{feat} {{\n  noalias_args 0\nblock0(p: i64, n: i64, th: {ety}):\n  z = iconst.i64 0\n  init = iconst.{aty} 0\n  sh = iconst.i64 {sh}\n  one = iconst.i64 1\n  empty = icmp eq n, z\n  brif empty, block2(init), block1(z, init)\nblock1(i: i64, acc: {aty}):\n  off = ishl i, sh\n  at = iadd p, off\n  x = load.{ety} notrap at\n  c = icmp ugt x, th\n  w = uext.{aty} c\n  nacc = iadd acc, w\n  ni = iadd i, one\n  done = icmp eq ni, n\n  brif done, block2(nacc), block1(ni, nacc)\nblock2(r: {aty}):\n{ret}\n}}\n"
            );
            let (orig, opt, ch) = vec_x86(&src, x86, OptLevel::O3);
            assert!(ch);
            if x86 && ety == "i8" {
                let want = if v256 { VecShape::I64x4 } else { VecShape::I64x2 };
                assert!(count_insts(body(&opt, "kernel"), |d| matches!(*d, InstData::VBinary { op: BinaryOp::Ushr, shape, .. } if shape == want)) > 0);
            }
            let buf = if ety == "i8" { &seq_u8[..] } else { &b256[..] };
            for n in [0i64, 1, 7, 8, 15, 16, 17, 32, 33, 64, 129] { check_buf_kernel(&orig, &opt, "kernel", &[buf], |p| vec![Val::ptr(p[0]), Val::i64(n), th]); }
        }
    }
    for (ety, sh, th, edge) in [
        ("i8", 0, Val::i8(-50), vec![0x80u8, 0x7f, 0xff, 0, 1]),
        ("i16", 1, Val::i16(-10_000), [i16::MIN, i16::MAX, -1, 0, 1].into_iter().flat_map(i16::to_le_bytes).collect()),
        ("i32", 2, Val::i32(-1_000_000_000), [i32::MIN, i32::MAX, -1, 0, 1].into_iter().flat_map(i32::to_le_bytes).collect()),
    ] {
        let mut buf = fill_bytes(77, 1200);
        buf[..edge.len()].copy_from_slice(&edge);
        for (ext, rop, init, inv) in [("sext", "iadd", "0", false), ("sext", "iadd", "-9876543210", true), ("sext", "isub", "123456789", false), ("uext", "iadd", "0", false), ("uext", "iadd", "0", true)] {
            let sel = if inv { "  w = select c, zero, e" } else { "  w = select c, e, zero" };
            let body_ir = format!("  sh = iconst.i64 {sh}\n  off = ishl i, sh\n  at = iadd p, off\n  x = load.{ety} notrap at\n  c = icmp sgt x, th\n  e = {ext}.i64 x\n  zero = iconst.i64 0\n{sel}\n  nacc = {rop} acc, w\n");
            for (feat, x86, v256) in [("", false, false), ("", true, false), (" target_features \"avx2\"", true, true)] {
                let src = count_loop(feat, &format!(", {ety}"), &format!(", th: {ety}"), "i64", init, &body_ir, "  return acc");
                let (orig, opt, ch) = vec_x86(&src, x86, OptLevel::O3);
                assert!(ch && has_load_ty(&opt, "kernel", if v256 { Type::V256 } else { Type::V128 }));
                let has_sshr = count_insts(body(&opt, "kernel"), |d| matches!(d, InstData::VBinary { op: BinaryOp::Sshr, shape: VecShape::I64x2 | VecShape::I64x4, .. })) > 0;
                assert_eq!(has_sshr, ext == "sext" && !x86, "{ety} {ext} x86={x86}");
                for n in [0i64, 1, 3, 4, 7, 8, 15, 16, 17, 32, 33, 64, 128, 257] { check_buf_kernel(&orig, &opt, "kernel", &[&buf], |p| vec![Val::ptr(p[0]), Val::i64(n), th]); }
            }
        }
    }
    // Fixpoint demotion: i8 mask count paired with i64 load reduction demotes cleanly.
    let (b8, b64) = (fill_bytes(78, 128), fill_bytes(79, 1024));
    for (feat, x86) in [("", false), ("", true), (" target_features \"avx2\"", true)] {
        let src = format!("func @kernel(i64, i64, i64) -> i64 export{feat} {{\n  noalias_args 0 1\nblock0(p8: i64, p64: i64, n: i64):\n  z = iconst.i64 0\n  one = iconst.i64 1\n  sh3 = iconst.i64 3\n  th = iconst.i8 5\n  jump block1(z, z, z)\nblock1(i: i64, cnt: i64, sum: i64):\n  go = icmp ult i, n\n  brif go, block2, block3\nblock2:\n  a8 = iadd p8, i\n  x8 = load.i8 notrap a8\n  c = icmp ugt x8, th\n  w = uext.i64 c\n  ncnt = iadd cnt, w\n  o64 = ishl i, sh3\n  a64 = iadd p64, o64\n  x64 = load.i64 notrap a64\n  nsum = iadd sum, x64\n  ni = iadd i, one\n  jump block1(ni, ncnt, nsum)\nblock3:\n  r = bxor cnt, sum\n  return r\n}}\n");
        let (orig, opt, ch) = vec_x86(&src, x86, OptLevel::O3);
        assert!(ch);
        for n in [0i64, 1, 2, 4, 7, 8, 9, 17, 33, 65] { check_buf_kernel(&orig, &opt, "kernel", &[&b8, &b64], |p| vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::i64(n)]); }
    }
}

#[test]
fn stride2_loads_stores_rotation_hazards_and_wrap() {
    // 1. Exact-size stride-2 QuadRowPrep loads.
    for (feat, v256) in [(" target_features \"avx2\"", true), ("", false)] {
        let src = simple_loop(
            "(i64, i64, i64, i64, i64)", feat, "  noalias_args 0 1 2 3\n", "row0: i64, row1: i64, out_max: i64, out_or: i64, n: i64",
            "  two = iconst.i64 2\n  three = iconst.i64 3\n",
            "  off8 = ishl i, three\n  p0 = iadd row0, off8\n  e0 = load.i32 notrap p0\n  o0 = load.i32 notrap p0+4\n  p1 = iadd row1, off8\n  e1 = load.i32 notrap p1\n  o1 = load.i32 notrap p1+4\n  m0 = umax e0, o0\n  m1 = umax e1, o1\n  m = umax m0, m1\n  m8 = trunc.i8 m\n  b0 = bor e0, o0\n  b1 = bor e1, o1\n  b = bor b0, b1\n  pm = iadd out_max, i\n  store notrap m8, pm\n  off4 = ishl i, two\n  po = iadd out_or, off4\n  store notrap b, po\n",
        );
        let (orig, opt, ch) = vec_x86(&src, true, OptLevel::O3);
        assert!(ch && has_v256(&opt, "kernel") == v256);
        for &q in EDGE_COUNTS {
            let (r0, r1) = (fill_bytes(81, (q as usize) * 8), fill_bytes(82, (q as usize) * 8));
            check_buf_kernel(&orig, &opt, "kernel", &[&r0, &r1, &vec![0u8; q as usize], &vec![0u8; (q as usize) * 4]], |p| {
                vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::ptr(p[2]), Val::ptr(p[3]), Val::i64(q)]
            });
        }
    }

    // 2. Bounds-checked planar rotation + blend: guard pruning, special IEEE-754 bits, OOB panic parity, aliasing.
    let rot = |feat: &str, noalias: &str| format!(
        "decl @panic_bounds(i64, i64) import cold noreturn\nfunc @kernel(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, f32, f32) export{feat} {{\n{noalias}block0(cos_p: i64, half: i64, sin_p: i64, sin_len: i64, x_p: i64, x_len: i64, y_p: i64, y_len: i64, out_p: i64, out_len: i64, alpha: f32, beta: f32):\n  z = iconst.i64 0\n  jump block1(z)\nblock1(i: i64):\n  go = icmp ugt half, i\n  brif go, block9, block10\nblock9:\n  one = iconst.i64 1\n  ni = iadd i, one\n  i2 = ishl i, one\n  ok_x0 = icmp ugt x_len, i2\n  brif ok_x0, block2, block17\nblock2:\n  three = iconst.i64 3\n  off8 = ishl i, three\n  px0 = iadd x_p, off8\n  x0 = load.f32 notrap px0\n  i2p1 = iadd one, i2\n  ok_x1 = icmp ugt x_len, i2p1\n  brif ok_x1, block3, block11\nblock3:\n  two = iconst.i64 2\n  off_odd = ishl i2p1, two\n  px1 = iadd x_p, off_odd\n  x1 = load.f32 notrap px1\n  off4 = ishl i, two\n  pc = iadd cos_p, off4\n  c = load.f32 notrap pc\n  ok_sin = icmp ugt sin_len, i\n  brif ok_sin, block4, block12\nblock4:\n  ps = iadd sin_p, off4\n  s = load.f32 notrap ps\n  t0 = fmul c, x0\n  t1 = fmul s, x1\n  r0 = fsub t0, t1\n  t2 = fmul s, x0\n  t3 = fmul c, x1\n  r1 = fadd t2, t3\n  ar0 = fmul alpha, r0\n  ok_y0 = icmp ugt y_len, i2\n  brif ok_y0, block5, block13\nblock5:\n  py0 = iadd y_p, off8\n  y0 = load.f32 notrap py0\n  by0 = fmul beta, y0\n  ok_o0 = icmp ugt out_len, i2\n  brif ok_o0, block6, block14\nblock6:\n  po0 = iadd out_p, off8\n  res0 = fadd ar0, by0\n  store notrap res0, po0\n  ar1 = fmul alpha, r1\n  ok_y1 = icmp ugt y_len, i2p1\n  brif ok_y1, block7, block15\nblock7:\n  py1 = iadd y_p, off_odd\n  y1 = load.f32 notrap py1\n  by1 = fmul beta, y1\n  ok_o1 = icmp ugt out_len, i2p1\n  brif ok_o1, block8, block16\nblock8:\n  po1 = iadd out_p, off_odd\n  res1 = fadd ar1, by1\n  store notrap res1, po1\n  jump block1(ni)\nblock10:\n  return\nblock11: cold\n  call @panic_bounds(i2p1, x_len)\n  trap 1\nblock12: cold\n  call @panic_bounds(i, sin_len)\n  trap 1\nblock13: cold\n  call @panic_bounds(i2, y_len)\n  trap 1\nblock14: cold\n  call @panic_bounds(i2, out_len)\n  trap 1\nblock15: cold\n  call @panic_bounds(i2p1, y_len)\n  trap 1\nblock16: cold\n  call @panic_bounds(i2p1, out_len)\n  trap 1\nblock17: cold\n  call @panic_bounds(i2, x_len)\n  trap 1\n}}\n"
    );
    let mk_f32 = |n: usize, scale: f32, special: bool| -> Vec<u8> {
        let mut b: Vec<u8> = (0..n).flat_map(|i| ((i as f32) * scale).to_le_bytes()).collect();
        if special && n >= 8 { b[..16].copy_from_slice(&le_u32s(&[0x8000_0000, 1, 0x7fc0_0000, 0x7f80_0000])); }
        b
    };
    for (x86, feat, v256, noalias) in [(false, "", false, "  noalias_args 0 2 4 6 8\n"), (true, "", false, "  noalias_args 0 2 4 6 8\n"), (true, " target_features \"avx2\"", true, "  noalias_args 0 2 4 6 8\n"), (false, "", false, "")] {
        let (orig, opt, ch) = vec_x86(&rot(feat, noalias), x86, OptLevel::O3);
        let kf = body(&opt, "kernel");
        assert!(ch && has_v256(&opt, "kernel") == v256 && count_insts(kf, |d| matches!(d, InstData::Shuffle { .. })) > 0);
        let guard_icmps = kf.block_insts(kf.layout[1]).iter().filter(|&&i| matches!(*kf.inst(i), InstData::Icmp { .. })).count();
        assert!(guard_icmps <= if noalias.is_empty() { 22 } else { 14 }, "got {guard_icmps} icmps");
        let (a, b) = (Val::f32(0.7), Val::f32(0.3));
        for &(half, sl, xl, yl, ol) in &[(0i64, 0, 0, 0, 0), (1, 1, 2, 2, 2), (4, 4, 8, 8, 8), (8, 8, 16, 16, 16), (17, 17, 34, 34, 34), (33, 33, 66, 66, 66), (5, 5, 9, 10, 10), (5, 5, 10, 9, 10), (5, 5, 10, 10, 9), (5, 4, 10, 10, 10), (9, 9, 17, 18, 18), (8, 8, 0, 16, 16)] {
            let (cb, sb, xb, yb, ob) = (mk_f32(half as usize, 0.1, false), mk_f32(sl as usize, -0.2, false), mk_f32(xl as usize, 0.25, true), mk_f32(yl as usize, -0.5, false), mk_f32(ol as usize, 1.0, false));
            check_buf_kernel(&orig, &opt, "kernel", &[&cb, &sb, &xb, &yb, &ob], |p| {
                vec![Val::ptr(p[0]), Val::i64(half), Val::ptr(p[1]), Val::i64(sl), Val::ptr(p[2]), Val::i64(xl), Val::ptr(p[3]), Val::i64(yl), Val::ptr(p[4]), Val::i64(ol), a, b]
            });
        }
        if noalias.is_empty() {
            for &(off, trim) in &[(0u64, 0i64), (4, 1)] {
                for &half in &[0i64, 1, 4, 8, 9, 16, 17] {
                    let n2 = 2 * half + 2;
                    let (cb, sb, xb, yb) = (mk_f32(half as usize, 0.1, false), mk_f32(half as usize, -0.2, false), mk_f32(n2 as usize, 0.25, true), mk_f32(n2 as usize, -0.5, false));
                    check_buf_kernel(&orig, &opt, "kernel", &[&cb, &sb, &xb, &yb], |p| {
                        vec![Val::ptr(p[0]), Val::i64(half), Val::ptr(p[1]), Val::i64(half), Val::ptr(p[2]), Val::i64(n2), Val::ptr(p[3]), Val::i64(n2), Val::ptr(p[2] + off), Val::i64(n2 - trim), a, b]
                    });
                }
            }
        }
    }

    // 3. Stride-2 interleaved stores (in-place f64 odd-before-even, mixed i32->i8, interleaved RMW) + refused hazards.
    let inplace_f64 = simple_loop("(i64, i64, f64, f64)", "", "  noalias_args 0\n", "buf: i64, n: i64, cr: f64, ci: f64", "  four = iconst.i64 4\n", "  off = ishl i, four\n  p = iadd buf, off\n  re = load.f64 notrap p\n  im = load.f64 notrap p+8\n  t0 = fmul re, cr\n  t1 = fmul im, ci\n  nre = fsub t0, t1\n  t2 = fmul re, ci\n  t3 = fmul im, cr\n  nim = fadd t2, t3\n  store notrap nim, p+8\n  store notrap nre, p\n");
    let mixed_i8 = simple_loop("(i64, i64, i64)", " target_features \"avx2\"", "  noalias_args 0 1\n", "src: i64, dst: i64, n: i64", "  three = iconst.i64 3\n", "  off8 = ishl i, three\n  ps = iadd src, off8\n  a = load.i32 notrap ps\n  b = load.i32 notrap ps+4\n  s = iadd a, b\n  d = isub a, b\n  sb = trunc.i8 s\n  db = trunc.i8 d\n  off2 = ishl i, one\n  pd = iadd dst, off2\n  store notrap sb, pd\n  store notrap db, pd+1\n");
    let rmw = simple_loop("(i64, i64)", "", "  noalias_args 0\n", "buf: i64, n: i64", "  three = iconst.i64 3\n  k1 = iconst.i32 5\n  k2 = iconst.i32 3\n", "  off = ishl i, three\n  p = iadd buf, off\n  e = load.i32 notrap p\n  ne = iadd e, k1\n  store notrap ne, p\n  o = load.i32 notrap p+4\n  no = imul o, k2\n  store notrap no, p+4\n");
    for x86 in [false, true] {
        let (o1, p1, c1) = vec_x86(&inplace_f64, x86, OptLevel::O3);
        let (o2, p2, c2) = vec_x86(&mixed_i8, x86, OptLevel::O3);
        assert!(c1 && c2);
        for &n in &[0i64, 1, 3, 4, 5, 8, 9, 16, 17] {
            check_buf_kernel(&o1, &p1, "kernel", &[&fill_typed_buf(91, (n as usize) * 16, Type::F64)], |p| vec![Val::ptr(p[0]), Val::i64(n), Val::f64(0.6), Val::f64(0.8)]);
            check_buf_kernel(&o2, &p2, "kernel", &[&fill_bytes(92, (n as usize) * 8), &vec![0u8; (n as usize) * 2]], |p| vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::i64(n)]);
        }
    }
    let (o3, p3, c3) = vec_x86(&rmw, false, OptLevel::O3);
    assert!(c3);
    for &n in &[0i64, 1, 4, 8, 9, 17] { check_buf_kernel(&o3, &p3, "kernel", &[&fill_bytes(93, (n as usize) * 8)], |p| vec![Val::ptr(p[0]), Val::i64(n)]); }
    for bad in [
        simple_loop("(i64, i64, i64)", " target_features \"avx2\"", "  noalias_args 0 1\n", "s: i64, d: i64, n: i64", "  two = iconst.i64 2\n  three = iconst.i64 3\n", "  o8 = ishl i, three\n  ps = iadd s, o8\n  x = load.i32 notrap ps\n  o4 = ishl i, two\n  pd = iadd d, o4\n  store notrap x, pd\n"),
        simple_loop("(i64, i64, i64)", "", "  noalias_args 0 1\n", "s: i64, d: i64, n: i64", "  two = iconst.i64 2\n  three = iconst.i64 3\n", "  o4 = ishl i, two\n  ps = iadd s, o4\n  v = load.f32 notrap ps\n  o8 = ishl i, three\n  pd = iadd d, o8\n  store notrap v, pd\n"),
        simple_loop("(i64, i64, i64)", "", "  noalias_args 0 1\n", "s: i64, d: i64, n: i64", "  three = iconst.i64 3\n", "  o8 = ishl i, three\n  ps = iadd s, o8\n  a = load.i32 notrap ps\n  b = load.i32 notrap ps+4\n  pd = iadd d, o8\n  store notrap a, pd\n  store notrap b, pd\n  store notrap b, pd+4\n"),
        simple_loop("(i64, i64)", "", "  noalias_args 0\n", "buf: i64, n: i64", "  three = iconst.i64 3\n  k = iconst.i32 7\n", "  o8 = ishl i, three\n  p = iadd buf, o8\n  e0 = load.i32 notrap p\n  e1 = iadd e0, k\n  store notrap e1, p\n  ea = load.i32 notrap p\n  o0 = load.i32 notrap p+4\n  o1 = iadd ea, o0\n  store notrap o1, p+4\n"),
    ] {
        assert!(!vec_x86(&bad, true, OptLevel::O3).2 && !vec_x86(&bad, false, OptLevel::O3).2);
    }

    // 4. Guard-prune wrap after wide vector loop (u16 `4*i + ci <u l` vs `4*i + cj <u l`).
    let ones: Vec<u8> = (0..17_000i32).flat_map(|_| 1i32.to_le_bytes()).collect();
    for (ci, cj) in [(127i64, 128i64), (63, 64), (3, 4), (0, 1)] {
        for (x86, feat) in [(false, ""), (true, ""), (true, " target_features \"avx2\"")] {
            let src = format!(
                "func @kernel(i64, i16, i16) -> i32 export{feat} {{\nblock0(src: i64, n: i16, l: i16):\n  z16 = iconst.i16 0\n  z32 = iconst.i32 0\n  two = iconst.i16 2\n  ci = iconst.i16 {ci}\n  cj = iconst.i16 {cj}\n  c4 = iconst.i64 4\n  one = iconst.i16 1\n  jump block1(z16, src, z32)\nblock1(i: i16, p: i64, acc: i32):\n  go = icmp ult i, n\n  brif go, block2, block4\nblock2:\n  m = ishl i, two\n  xi = iadd m, ci\n  oki = icmp ult xi, l\n  brif oki, block3, block5\nblock3:\n  xj = iadd m, cj\n  okj = icmp ult xj, l\n  brif okj, block6, block5\nblock6:\n  v = load.i32 notrap p\n  acc1 = iadd acc, v\n  p1 = iadd p, c4\n  i1 = iadd i, one\n  jump block1(i1, p1, acc1)\nblock4:\n  return acc\nblock5:\n  bad = iconst.i32 -7\n  return bad\n}}\n"
            );
            let (orig, opt, ch) = vec_x86(&src, x86, OptLevel::O3);
            assert!(ch);
            let wrap_i = (65536 - cj) / 4;
            for n in [0i64, 1, 16, 17, wrap_i - 16, wrap_i - 1, wrap_i, wrap_i + 1, wrap_i + 4, wrap_i + 15, wrap_i + 16, wrap_i + 17] {
                for l in [0xFFFFi64, 65532] {
                    check_buf_kernel(&orig, &opt, "kernel", &[&ones], |p| vec![Val::ptr(p[0]), Val::i16(n as i16), Val::i16(l as i16)]);
                }
            }
        }
    }
}

#[test]
fn triple_byte_split_merge_and_negatives() {
    let make = |is_split: bool, umin: bool| {
        let (sig, na, params, lim) = if umin {
            ("(i64, i64, i64, i64, i64, i64, i64, i64)", "  noalias_args 0 2 4 6\n", "a0: i64, sl: i64, a1: i64, rl: i64, a2: i64, gl: i64, a3: i64, bl: i64", "  m1 = umin sl, rl\n  m2 = umin gl, m1\n  n = umin bl, m2\n")
        } else {
            ("(i64, i64, i64, i64, i64)", "  noalias_args 0 1 2 3\n", "a0: i64, a1: i64, a2: i64, a3: i64, n: i64", "")
        };
        let (bind, io) = if is_split {
            ("  sn = nonnull.i64 a0\n  rn = nonnull.i64 a1\n  gn = nonnull.i64 a2\n  bn = nonnull.i64 a3\n",
             "  sp = iadd sn, i3\n  rp = iadd rn, i\n  gp = iadd gn, i\n  bp = iadd bn, i\n  v0 = load.i8 notrap aligned sp\n  v1 = load.i8 notrap aligned sp+1\n  v2 = load.i8 notrap aligned sp+2\n  store notrap aligned v0, rp\n  store notrap aligned v1, gp\n  store notrap aligned v2, bp\n")
        } else {
            ("  rn = nonnull.i64 a0\n  gn = nonnull.i64 a1\n  bn = nonnull.i64 a2\n  dn = nonnull.i64 a3\n",
             "  dp = iadd dn, i3\n  rp = iadd rn, i\n  gp = iadd gn, i\n  bp = iadd bn, i\n  v0 = load.i8 notrap aligned rp\n  v1 = load.i8 notrap aligned gp\n  v2 = load.i8 notrap aligned bp\n  store notrap aligned v0, dp\n  store notrap aligned v1, dp+1\n  store notrap aligned v2, dp+2\n")
        };
        simple_loop(sig, "", na, params, &format!("  three = iconst.i64 3\n{bind}{lim}"), &format!("  i3 = imul i, three\n{io}"))
    };
    let (split, merge) = (make(true, false), make(false, false));
    for (is_split, src) in [(true, &split), (false, &merge)] {
        for (arch, expect) in [("aarch64", true), ("x86_64", false), ("wasm", false)] {
            let (orig, opt, ch) = vec_arch(src, arch, OptLevel::O3);
            assert_eq!(ch, expect);
            let f = body(&opt, "kernel");
            let counts = (
                count_insts(f, |d| matches!(d, InstData::Load { ty: Type::V128, .. })),
                count_insts(f, |d| matches!(d, InstData::Store { value, .. } if f.value_type(*value) == Type::V128)),
                count_insts(f, |d| matches!(d, InstData::Shuffle { .. })),
            );
            assert_eq!(counts, if expect { (3, 3, 6) } else { (0, 0, 0) });
            if expect {
                for &n in &[0usize, 1, 2, 15, 16, 17, 31, 32, 33, 48, 65] {
                    if is_split {
                        let s = fill_bytes(101, 3 * n);
                        let (r, g, b) = (vec![0xaa; n], vec![0xaa; n], vec![0xaa; n]);
                        check_buf_kernel(&orig, &opt, "kernel", &[&s, &r, &g, &b], |p| vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::ptr(p[2]), Val::ptr(p[3]), Val::i64(n as i64)]);
                        if n == 33 {
                            let (res, out) = run_single_buf(&opt, "kernel", &[&s, &r, &g, &b], |p| vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::ptr(p[2]), Val::ptr(p[3]), Val::i64(33)]);
                            assert!(res.is_ok() && (0..33).all(|j| out[1][j] == s[3 * j] && out[2][j] == s[3 * j + 1] && out[3][j] == s[3 * j + 2]));
                        }
                    } else {
                        let (r, g, b, d) = (fill_bytes(102, n), fill_bytes(103, n), fill_bytes(104, n), vec![0xaa; 3 * n]);
                        check_buf_kernel(&orig, &opt, "kernel", &[&r, &g, &b, &d], |p| vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::ptr(p[2]), Val::ptr(p[3]), Val::i64(n as i64)]);
                    }
                }
            }
        }
        for (lvl, want) in [(OptLevel::O0, false), (OptLevel::O1, false), (OptLevel::O2, true), (OptLevel::O3, true)] {
            assert_eq!(has_load_ty(&opt_target(src, lvl, "aarch64-unknown-linux-gnu"), "kernel", Type::V128), want);
        }
        let sized = src.replacen("noalias_args 0 1 2 3\n", "opt_size z\n  noalias_args 0 1 2 3\n", 1);
        assert!(!has_load_ty(&opt_target(&sized, OptLevel::O3, "aarch64-unknown-linux-gnu"), "kernel", Type::V128));
    }
    // Permuted lanes at O2 + unequal `umin` lengths with +1 unaligned offsets.
    let perm = split.replacen("  store notrap aligned v0, rp\n  store notrap aligned v1, gp\n", "  store notrap aligned v0, gp\n  store notrap aligned v1, rp\n", 1);
    let (op, optp, chp) = vec_arch(&perm, "aarch64", OptLevel::O2);
    assert!(chp && has_load_ty(&optp, "kernel", Type::V128));
    for n in [0usize, 1, 15, 16, 17, 33] {
        check_buf_kernel(&op, &optp, "kernel", &[&fill_bytes(105, 3 * n), &vec![0; n], &vec![0; n], &vec![0; n]], |p| vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::ptr(p[2]), Val::ptr(p[3]), Val::i64(n as i64)]);
    }
    let (ou, optu, chu) = vec_arch(&make(true, true), "aarch64", OptLevel::O3);
    assert!(chu && count_insts(body(&optu, "kernel"), |d| matches!(d, InstData::Load { ty: Type::V128, .. })) == 3);
    for n in [0usize, 1, 15, 16, 17, 33] {
        check_buf_kernel(&ou, &optu, "kernel", &[&fill_bytes(106, (n + 5) * 3 + 1), &vec![0xaa; n + 3], &vec![0xaa; n + 1], &vec![0xaa; n + 4]], |p| {
            vec![Val::ptr(p[0] + 1), Val::i64((n + 5) as i64), Val::ptr(p[1] + 1), Val::i64((n + 2) as i64), Val::ptr(p[2] + 1), Val::i64(n as i64), Val::ptr(p[3] + 1), Val::i64((n + 3) as i64)]
        });
    }
    // Negative rejections: missing noalias, partial, hole, stride, flags, volatile, shared load, overlap, offset overflow, call, extra store, bottom-tested.
    let negs: Vec<String> = vec![
        split.replacen("  noalias_args 0 1 2 3\n", "", 1),
        merge.replacen("  noalias_args 0 1 2 3\n", "", 1),
        split.replacen("  v1 = load.i8 notrap aligned sp+1\n", "", 1).replacen("  store notrap aligned v1, gp\n", "", 1),
        split.replacen("load.i8 notrap aligned sp+2", "load.i8 notrap aligned sp+3", 1),
        merge.replacen("store notrap aligned v2, dp+2", "store notrap aligned v2, dp+3", 1),
        split.replacen("three = iconst.i64 3", "four = iconst.i64 4", 1).replacen("i3 = imul i, three", "i3 = imul i, four", 1),
        split.replacen("  rp = iadd rn, i\n", "  two = iconst.i64 2\n  i2 = imul i, two\n  rp = iadd rn, i2\n", 1),
        split.replacen("load.i8 notrap aligned sp", "load.i8 aligned sp", 1),
        split.replacen("store notrap aligned v1, gp", "store notrap v1, gp", 1),
        merge.replacen("store notrap aligned v2, dp+2", "store notrap v2, dp+2", 1),
        split.replacen("load.i8 notrap aligned sp+1", "load.i8 notrap volatile sp+1", 1),
        split.replacen("store notrap aligned v1, gp", "store notrap aligned v0, gp", 1),
        split.replacen("rp = iadd rn, i", "rp = iadd sn, i", 1),
        split.replacen("gp = iadd gn, i", "gp = iadd rn, i", 1),
        merge.replacen("dp = iadd dn, i3", "dp = iadd rn, i3", 1),
        split.replacen("load.i8 notrap aligned sp\n", "load.i8 notrap aligned sp+2147483645\n", 1)
            .replacen("load.i8 notrap aligned sp+1\n", "load.i8 notrap aligned sp+2147483646\n", 1)
            .replacen("load.i8 notrap aligned sp+2\n", "load.i8 notrap aligned sp+2147483647\n", 1),
        format!("decl @ext(i64) -> i64 import\n{}", split.replacen("  v0 = load.i8 notrap aligned sp\n", "  d = call @ext(one)\n  v0 = load.i8 notrap aligned sp\n", 1)),
        split.replacen("  ni = iadd i, one\n", "  store notrap aligned v0, rp\n  ni = iadd i, one\n", 1),
        split.replacen("block1(i: i64):\n  go = icmp ult i, n\n  brif go, block2, block3\nblock2:\n", "block1(i: i64):\n", 1)
            .replacen("  jump block1(ni)\n", "  go = icmp ult ni, n\n  brif go, block1(ni), block3\n", 1),
    ];
    for neg in negs { assert!(!vec_arch(&neg, "aarch64", OptLevel::O3).2, "triple negative vectorized:\n{neg}"); }
}

// ------------------------------------------------- records of 3 or 4 elements

struct Records<'a> { ty: &'a str, factor: i64, fields: &'a [i64], compute: &'a str, sum: bool, feat: &'a str, noalias: &'a str, flags: &'a str, checked: bool }
const NOALIAS: &str = "  noalias_args 0 1\n";
const NORM3: &str = "a = fmul f0, f0\n  b = fmul f1, f1\n  c = fmul f2, f2\n  ab = fadd a, b\n  s = fadd ab, c\n  r = sqrt.T s";
const NORM4: &str = "a = fmul f0, f0\n  b = fmul f1, f1\n  c = fmul f2, f2\n  d = fmul f3, f3\n  ab = fadd a, b\n  cd = fadd c, d\n  s = fadd ab, cd\n  r = sqrt.T s";
const DOT3: &str = "a = fmul f0, f0\n  b = fmul f1, f1\n  c = fmul f2, f2\n  ab = fadd a, b\n  r = fadd ab, c";

impl Default for Records<'_> {
    fn default() -> Self { Self { ty: "f32", factor: 3, fields: &[0, 1, 2], compute: NORM3, sum: false, feat: "", noalias: NOALIAS, flags: "notrap aligned", checked: false } }
}

impl Records<'_> {
    fn bytes(&self) -> i64 { if self.ty.ends_with("64") { 8 } else { 4 } }
    fn source(&self) -> String {
        let (b, record) = (self.bytes(), self.factor * self.bytes());
        let loads: String = self.fields.iter().enumerate().map(|(k, f)| format!("  f{k} = load.{} {} p+{}\n", self.ty, self.flags, f * b)).collect();
        let compute = self.compute.replace(".T ", &format!(".{} ", self.ty));
        let sink = if self.sum { "  acc2 = fadd acc, r\n" } else { "  q4 = imul i, size\n  q = iadd dst, q4\n  store notrap aligned r, q\n" };
        let check = if self.checked { "  ok = icmp ult i, len\n  brif ok, block4, block3(acc)\nblock4:\n" } else { "" };
        format!(
            "func @kernel(i64, i64, i64, i64) -> {} export{} {{\n{}block0(dst: i64, src: i64, n: i64, len: i64):\n  z = iconst.i64 0\n  one = iconst.i64 1\n  size = iconst.i64 {b}\n  record = iconst.i64 {record}\n  init = {}.{} 0x0\n  jump block1(z, init)\nblock1(i: i64, acc: {}):\n  go = icmp ult i, n\n  brif go, block2, block3(acc)\nblock2:\n{check}  off = imul i, record\n  p = iadd src, off\n{loads}  {compute}\n{sink}  ni = iadd i, one\n  jump block1(ni, {})\nblock3(res: {}):\n  return res\n}}\n",
            self.ty, self.feat, self.noalias, if self.ty.starts_with('f') { "fconst" } else { "iconst" }, self.ty, self.ty, if self.sum { "acc2" } else { "acc" }, self.ty,
        )
    }
    fn fill(&self, nbytes: usize) -> Vec<u8> {
        let (b, mut out) = (self.bytes() as usize, Vec::with_capacity(nbytes));
        for i in 0..nbytes / b {
            let m = ((i * 37) & 63) as u64;
            match self.ty {
                "f32" => out.extend_from_slice(&(m as f32).to_le_bytes()),
                "f64" => out.extend_from_slice(&(m as f64).to_le_bytes()),
                "i32" => out.extend_from_slice(&((m * 2) as u32).to_le_bytes()),
                _ => out.extend_from_slice(&(m * 2).to_le_bytes()),
            }
        }
        out
    }
    fn check(&self, x86_64: bool, lens: std::ops::RangeInclusive<i64>) -> Module {
        let (orig, opt, ch) = vec_x86(&self.source(), x86_64, OptLevel::O3);
        assert!(ch && count_insts(body(&opt, "kernel"), |d| matches!(d, InstData::Shuffle { .. })) > 0);
        let mut full = orig.clone();
        full.decls.x86_64 = x86_64;
        optimize_module(&mut full, OptLevel::O3);
        verify_module(&full).unwrap();
        let (b, record) = (self.bytes(), self.factor * self.bytes());
        let end = (self.fields.iter().max().unwrap() + 1) * b - record;
        for n in lens {
            let spare = if self.checked { -2..=2 } else { 0..=0 };
            for len in spare.map(|s| (n + s).max(0)) {
                let sbuf = self.fill(if len == 0 { 0 } else { (len * record + end) as usize });
                let dbuf = vec![0u8; (n * b) as usize];
                for m in [&opt, &full] {
                    check_buf_kernel(&orig, m, "kernel", &[&dbuf, &sbuf], |p| vec![Val::ptr(p[0]), Val::ptr(p[1]), Val::i64(n), Val::i64(len)]);
                }
            }
        }
        opt
    }
    fn vectorizes(&self, x86_64: bool) -> bool { vec_x86(&self.source(), x86_64, OptLevel::O3).2 }
}

fn v128_load_flags(f: &Function) -> Vec<MemFlags> {
    f.layout_insts().filter_map(|(_, i)| match *f.inst(i) { InstData::Load { ty: Type::V128, flags, .. } => Some(flags), _ => None }).collect()
}
fn shuffles32(f: &Function) -> (Vec<[u8; 4]>, usize) {
    let (mut two, mut one) = (Vec::new(), 0);
    for (_, i) in f.layout_insts() {
        if let InstData::Shuffle { args, idx } = *f.inst(i) {
            if args[0] == args[1] { one += 1; } else { two.push(std::array::from_fn(|k| idx[4 * k] / 4)); }
        }
    }
    (two, one)
}

#[test]
fn record_loops_deinterleave_overlap_flags_wasm_and_negatives() {
    let f32x3: [(&[i64], &str, usize); 7] = [
        (&[0], "r = fmul f0, f0", 2), (&[1], "r = fmul f0, f0", 2), (&[2], "r = fmul f0, f0", 2),
        (&[0, 1], "a = fmul f0, f1\n  r = fsub a, f0", 4), (&[2, 0], "a = fmul f0, f1\n  r = fsub a, f0", 4),
        (&[1, 2], "a = fmul f0, f1\n  r = fsub a, f0", 4), (&[0, 1, 2], "a = fmul f0, f1\n  r = fsub a, f2", 5),
    ];
    for (fields, compute, shuf) in f32x3 {
        let opt_x = Records { fields, compute, ..Default::default() }.check(true, 0..=17);
        let fx = body(&opt_x, "kernel");
        let (two, one) = shuffles32(fx);
        assert_eq!((two.len(), one), (shuf * v128_load_flags(fx).len() / 3, 0));
        assert!(two.iter().all(|l| (l[0] < 4) == (l[1] < 4) && (l[2] < 4) == (l[3] < 4) && (l[0] < 4) != (l[2] < 4)));
        let opt_a = Records { fields, compute, ..Default::default() }.check(false, 0..=17);
        let fa = body(&opt_a, "kernel");
        let (two, one) = shuffles32(fa);
        let parts = v128_load_flags(fa).len() / 3;
        assert_eq!((two.len(), one), (2 * fields.len() * parts, fields.len() * parts));
        assert!(two.iter().all(|l| (0..4).filter(|&k| l[k as usize] != k).count() == 1));
    }
    for x86 in [false, true] {
        assert_eq!(count_insts(body(&Records { compute: DOT3, sum: true, ..Default::default() }.check(x86, 0..=17), "kernel"), |d| matches!(d, InstData::VReduce { .. })), 0);
    }
    Records { ty: "f64", fields: &[2, 0, 1], ..Default::default() }.check(false, 0..=15);
    Records { factor: 4, fields: &[0, 1, 2, 3], compute: NORM4, ..Default::default() }.check(false, 0..=17);
    Records { ty: "f64", factor: 4, fields: &[1, 3, 0], ..Default::default() }.check(false, 0..=15);
    Records { ty: "i32", compute: "a = imul f0, f1\n  b = bxor f2, f0\n  r = iadd a, b", ..Default::default() }.check(true, 0..=17);
    Records { ty: "i64", compute: "a = iadd f0, f1\n  b = bxor f2, f0\n  c = isub b, a\n  d = bor c, f1\n  e = iadd d, f2\n  r = bxor e, a", ..Default::default() }.check(true, 0..=15);
    let avx = " target_features \"avx2\"";
    assert!(has_v256(&Records { feat: avx, ..Default::default() }.check(true, 0..=33), "kernel"));
    assert!(!has_v256(&Records { compute: "a = fadd f0, f1\n  r = fadd a, f2", feat: avx, ..Default::default() }.check(true, 0..=33), "kernel"));

    let prod = "a = fmul f0, f1\n  r = fadd a, f0";
    for (ty, factor, fields, compute) in [("f32", 3, &[0, 1][..], prod), ("f32", 3, &[1, 2][..], prod), ("f32", 4, &[0, 1][..], prod), ("f64", 3, &[0, 1][..], "a = fmul f0, f0\n  b = fmul f1, f1\n  c = fadd a, b\n  d = fsub c, f0\n  r = sqrt.T d")] {
        for checked in [false, true] {
            assert!(count_insts(body(&Records { ty, factor, fields, compute, checked, ..Default::default() }.check(true, 0..=17), "kernel"), |d| matches!(d, InstData::Binary { op: BinaryOp::Umax, .. })) >= 2);
        }
    }
    let diff3 = "x = fsub f3, f0\n  y = fsub f4, f1\n  w = fsub f5, f2\n  a = fmul x, x\n  b = fmul y, y\n  c = fmul w, w\n  ab = fadd a, b\n  s = fadd ab, c\n  r = sqrt.T s";
    assert_eq!(v128_load_flags(body(&Records { fields: &[0, 1, 2, 3, 4, 5], compute: diff3, ..Default::default() }.check(false, 0..=17), "kernel")).len(), 12);

    // Overlapping output falls back cleanly; wide load flags drop ALIGN16 / unread-gap READONLY.
    for (ty, factor, fields, compute) in [("f32", 3, &[0, 1, 2][..], NORM3), ("f32", 3, &[0, 1][..], prod), ("f64", 3, &[2, 0, 1][..], NORM3)] {
        let rec = Records { ty, factor, fields, compute, noalias: "", ..Default::default() };
        let (orig, opt, ch) = vec_x86(&rec.source(), true, OptLevel::O3);
        assert!(ch);
        let (b, buf) = (rec.bytes(), rec.fill(2048));
        for n in [0i64, 1, 4, 8, 9, 16, 17] {
            for d in [0, n * b, n * factor * b, -n * b].into_iter().flat_map(|e| (-3..=3).map(move |k| e + k * b)) {
                check_shared_buf_kernel(&orig, &opt, "kernel", &buf, |p| vec![Val::ptr((p as i64 + 512 + d) as u64), Val::ptr(p + 512), Val::i64(n), Val::i64(n)]);
            }
        }
    }
    assert!(v128_load_flags(body(&Records { flags: "notrap aligned align16 readonly", ..Default::default() }.check(false, 0..=9), "kernel")).into_iter().all(|fl| fl == MemFlags::NOTRAP.with(MemFlags::READONLY)));
    assert!(v128_load_flags(body(&Records { fields: &[0, 1], compute: prod, flags: "notrap aligned readonly", ..Default::default() }.check(false, 0..=9), "kernel")).into_iter().all(|fl| fl == MemFlags::NOTRAP));

    // wasm32 ptr32 checked length wrap bound (`u32::MAX / 12`) & wasm_simd_ok.
    let wasm = "ptr32\nwasm_simd\nfunc @kernel(i32, i32, i32) export {\nblock0(dst: i32, src: i32, n: i32):\n  z = iconst.i32 0\n  one = iconst.i32 1\n  size = iconst.i32 4\n  record = iconst.i32 12\n  jump block1(z)\nblock1(i: i32):\n  go = icmp ult i, n\n  brif go, block2, block3\nblock2:\n  off = imul i, record\n  p = iadd src, off\n  f0 = load.f32 notrap aligned p\n  f1 = load.f32 notrap aligned p+4\n  a = fmul f0, f1\n  r = fadd a, f1\n  q4 = imul i, size\n  q = iadd dst, q4\n  store notrap aligned r, q\n  ni = iadd i, one\n  jump block1(ni)\nblock3:\n  return\n}\n";
    let (ow, optw, chw) = vec_x86(wasm, false, OptLevel::O3);
    let fw = body(&optw, "kernel");
    assert!(chw && count_insts(fw, |d| matches!(*d, InstData::Iconst { imm, .. } if imm as u32 == u32::MAX / 12)) == 1);
    assert!(fw.layout_insts().all(|(_, i)| crate::vectorize::wasm_simd_ok(fw.inst(i))));
    let wbuf: Vec<u8> = (0..256u32).flat_map(|i| (i as f32).to_le_bytes()).collect();
    for n in [0i32, 1, 8, 9, 16, 17, 20] {
        for d in (-64..=192i32).step_by(8) {
            check_shared_buf_kernel(&ow, &optw, "kernel", &wbuf, |p| vec![Val::i32((p as i32) + 256 + d), Val::i32((p as i32) + 256), Val::i32(n)]);
        }
    }

    // Unprofitable records and records next to an AArch64 widening product stay scalar.
    let on = |r: Records| [r.vectorizes(true), r.vectorizes(false)];
    assert_eq!(on(Records { factor: 4, fields: &[1], compute: "a = bitcast.i32 f0\n  r = bitcast.f32 a", ..Default::default() }), [false, false]);
    assert_eq!(on(Records { factor: 4, fields: &[1], compute: "r = fmul f0, f0", ..Default::default() }), [false, true]);
    assert_eq!(on(Records { fields: &[0, 1], compute: "r = fmul f0, f1", sum: true, ..Default::default() }), [false, false]);
    assert_eq!(on(Records { factor: 5, ..Default::default() }), [false, false]);
    for (params, init, next) in [("acc: i64, sum: i32", "z, z32", "acc2, sum2"), ("sum: i32, acc: i64", "z32, z", "sum2, acc2")] {
        for records in [false, true] {
            let src = format!(
                "func @kernel(i64, i64, i64, i64) -> i64 export {{\nblock0(a: i64, b: i64, src: i64, n: i64):\n  z = iconst.i64 0\n  z32 = iconst.i32 0\n  one = iconst.i64 1\n  four = iconst.i64 4\n  record = iconst.i64 {}\n  jump block1(z, {init})\nblock1(i: i64, {params}):\n  go = icmp ult i, n\n  brif go, block2, block3\nblock2:\n  off = imul i, four\n  pa = iadd a, off\n  pb = iadd b, off\n  x = load.i32 notrap aligned pa\n  y = load.i32 notrap aligned pb\n  wx = sext.i64 x\n  wy = sext.i64 y\n  prod = imul wx, wy\n  acc2 = iadd acc, prod\n  roff = imul i, record\n  p = iadd src, roff\n  f0 = load.i32 notrap aligned p\n  f1 = load.i32 notrap aligned p+4\n  f2 = load.i32 notrap aligned p+8\n  s01 = iadd f0, f1\n  s = iadd s01, f2\n  sum2 = iadd sum, s\n  ni = iadd i, one\n  jump block1(ni, {next})\nblock3:\n  t = sext.i64 sum\n  r = iadd acc, t\n  return r\n}}\n",
                if records { 12 } else { 4 }
            );
            assert_eq!(vec_arch(&src, "aarch64", OptLevel::O3).2, !records);
        }
    }
}

#[test]
fn fuzz_record_loops() {
    let mut vectorized = 0;
    for seed in 0..150u64 {
        let mut rng = Rng::new(seed ^ 0x3a05);
        let (ty, factor) = (["f32", "f64", "i32", "i64"][rng.below(4) as usize], 3 + rng.below(2) as i64);
        let reach = if rng.chance(1, 4) { 2 * factor } else { factor };
        let fields: Vec<i64> = (0..2 + rng.below(4)).map(|_| rng.below(reach as u64) as i64).collect();
        let ops: &[&str] = if ty.starts_with('f') { &["fadd", "fsub", "fmul"] } else { &["iadd", "isub", "bxor", "umin"] };
        let mut compute = format!("t0 = {} f0, f1\n", ops[0]);
        let steps = 4 + rng.below(6);
        for k in 1..=steps { writeln!(compute, "  t{k} = {} t{}, f{}", ops[rng.below(ops.len() as u64) as usize], k - 1, rng.below(fields.len() as u64)).unwrap(); }
        write!(compute, "  r = {} t{steps}, f0", ops[1]).unwrap();
        let records = Records {
            ty, factor, fields: &fields, compute: &compute,
            sum: ty.starts_with('f') && rng.chance(1, 4),
            feat: if rng.chance(1, 3) { " target_features \"avx2\"" } else { "" },
            noalias: if rng.chance(1, 2) { NOALIAS } else { "" },
            checked: rng.chance(1, 3),
            ..Default::default()
        };
        let x86_64 = rng.chance(1, 2);
        if records.vectorizes(x86_64) { vectorized += 1; records.check(x86_64, 0..=20); }
    }
    assert!(vectorized >= 75, "only {vectorized} of 150 record loops vectorized");
}
