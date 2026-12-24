//! Vector / SIMD end-to-end tests: every `v128` op vs `forge-interp`, NEON
//! intrinsics/raw shift-insert/SHA-3 `xar`, `v128` ABI/spills/cycles/bitcast,
//! AArch64 `ld3`/`st3`/`ld4`/pairwise `f32x4` lowering & guard-page runs,
//! bounds-checked lerp & stencil vectorization, x86-64/Wasm widening
//! reductions & lane multiplies, bounded SAD, reduction exits, and promoted sums.

mod common;

use forge::OptLevel::{O0, O2, O3};
use forge::ir::*;
use forge_aarch64::{abi::Platform, inst::{LoadOp, MInst, VecOp3}, lower::{Lower, LowerCtx}};
use forge_interp::{Val, run_outcome};
use forge_opt::{InlinePolicy, optimize_module_hooked_for_target};
use object::{Object as _, ObjectSection as _, SectionKind};
use std::collections::{BTreeSet, HashMap};
use std::fmt::Write as _;
use std::process::Command;

#[derive(Clone)]
struct VCase { body: String, scalar: Option<Type>, fshape: Option<VecShape> }
fn vc(body: impl Into<String>, fshape: Option<VecShape>) -> VCase { VCase { body: body.into(), scalar: None, fshape } }
fn sc(body: impl Into<String>, ty: Type) -> VCase { VCase { body: body.into(), scalar: Some(ty), fshape: None } }

const INT_SHAPES: [VecShape; 4] = [VecShape::I8x16, VecShape::I16x8, VecShape::I32x4, VecShape::I64x2];
const FLOAT_SHAPES: [VecShape; 2] = [VecShape::F32x4, VecShape::F64x2];

fn vec_inputs() -> Vec<[u128; 3]> {
    let edges = |ty: Type| -> Vec<u64> {
        match ty {
            Type::I8 => vec![0,1,0xff,0x80,0x7f,7,8,9,15,0x55,0xaa,0xfe,3,0x40,0x81,16,0xf9],
            Type::I16 => vec![0,1,0xffff,0x8000,0x7fff,15,16,17,31,0x5555,0xaaaa,0xfffe,0x100,0xff,0x8001,32,0xfff0],
            Type::I32 => vec![0,1,0xffff_ffff,0x8000_0000,0x7fff_ffff,31,32,33,63,0x5555_5555,0x1234_5678,0xffff_fffe,0x100,0x8000_0001,0xffff_ffe0,0xdead_beef],
            Type::I64 => vec![0,1,u64::MAX,1<<63,i64::MAX as u64,63,64,65,127,0x5555_5555_5555_5555,0x1234_5678_9abc_def0,u64::MAX-1,0x8000_0000,(1<<63)+1,(-64i64) as u64,0xffff_ffff],
            Type::F32 => [f32::NAN,-0.0,0.0,f32::INFINITY,f32::NEG_INFINITY,1.5,-2.5,0.5,2.5,-0.5,3.5,1e-40,-1e-40,3e9,-3e9,2147483648.0,-2147483904.0,4294967296.0,16777217.0,1e20,-1e20,0.49999997,1.0,-1.0,65535.5,-7.25].iter().map(|x| x.to_bits() as u64).chain([0x7f80_0001,0xffc0_0000,0x7fc0_1234]).collect(),
            Type::F64 => [f64::NAN,-0.0,0.0,f64::INFINITY,f64::NEG_INFINITY,1.5,-2.5,0.5,2.5,-0.5,3.5,1e-310,-1e-310,3e9,-3e9,9.3e18,-9.3e18,1.8e19,9007199254740993.0,1e300,-1e300,0.49999999999999994,1.0,-1.0,4503599627370495.5,-7.25].iter().map(|x| x.to_bits()).chain([0x7ff0_0000_0000_0001,0xfff8_0000_0000_0000,0x7ff8_0000_0000_1234]).collect(),
            _ => unreachable!(),
        }
    };
    let mut groups = Vec::new();
    for ty in [Type::I8, Type::I16, Type::I32, Type::I64, Type::F32, Type::F64] {
        let (e, lb) = (edges(ty), ty.bits());
        let n = (128 / lb) as usize;
        groups.push((0..4).map(|j| (0..n).fold(0u128, |v, l| {
            let k = if j < 2 { j * n + l } else { j * 3 + l * 5 + 1 };
            v | ((e[k % e.len()] as u128 & (u128::MAX >> (128 - lb))) << (l as u32 * lb))
        })).collect::<Vec<_>>());
    }
    let mut out = Vec::new();
    for g in &groups {
        for r in 0..4 { out.push([g[r], g[(r + 1) % 4], g[(r + 2) % 4]]); }
        out.push([g[0], g[0], g[3]]);
    }
    let all: Vec<u128> = groups.into_iter().flatten().collect();
    for i in 0..6 { out.push([all[i * 4 % all.len()], all[(i * 7 + 5) % all.len()], all[(i * 11 + 3) % all.len()]]); }
    out
}

fn same_lanes(exp: u128, got: u128, fshape: Option<VecShape>) -> bool {
    if exp == got { return true; }
    let Some(s) = fshape else { return false };
    let lb = s.lane_bits();
    (0..s.lanes()).all(|i| {
        let (e, g) = ((exp >> (i * lb)) as u64, (got >> (i * lb)) as u64);
        if lb == 32 { (e as u32) == (g as u32) || (f32::from_bits(e as u32).is_nan() && f32::from_bits(g as u32).is_nan()) }
        else { e == g || (f64::from_bits(e).is_nan() && f64::from_bits(g).is_nan()) }
    })
}

fn run_vec_cases(name: &str, cases: &[VCase], ins: &[[u128; 3]], prelude: &str) {
    let mut ir = String::from(prelude);
    for (k, c) in cases.iter().enumerate() {
        let ret = if c.scalar.is_some() { "i64" } else { "v128" };
        let tail = match c.scalar {
            None | Some(Type::I64) => "  return r\n",
            Some(Type::F64) => "  rr = bitcast.i64 r\n  return rr\n",
            Some(Type::F32) => "  rb = bitcast.i32 r\n  rr = uext.i64 rb\n  return rr\n",
            Some(_) => "  rr = uext.i64 r\n  return rr\n",
        };
        writeln!(ir, "func @k{k}(v128, v128, v128) -> {ret} export {{\n  ss0 = slot 16 align 16\n  ss1 = slot 600 align 8\nblock0(a: v128, b: v128, c: v128):\n  {}\n{tail}}}", c.body).unwrap();
    }
    let module = parse::parse_module(&ir).unwrap_or_else(|e| panic!("parse: {e}"));
    verify::verify_module(&module).unwrap_or_else(|e| panic!("verify: {e}"));
    let mut expected = Vec::with_capacity(cases.len() * ins.len());
    for (k, c) in cases.iter().enumerate() {
        let fid = module.decls.func_by_name(&format!("k{k}")).unwrap();
        for (i, t) in ins.iter().enumerate() {
            let args: Vec<Val> = t.iter().map(|&x| Val::new(Type::V128, x)).collect();
            let r = run_outcome(&module, fid, &args, 100_000).result.unwrap_or_else(|e| panic!("trap {e:?} in {k}: {}", c.body));
            expected.push((k, i, r[0].bits));
        }
    }
    let mut cs = String::from("#include <arm_neon.h>\n#include <stdio.h>\n#include <stdint.h>\ntypedef uint8x16_t V;\n");
    for (k, c) in cases.iter().enumerate() { writeln!(cs, "{} k{k}(V,V,V);", if c.scalar.is_some() { "uint64_t" } else { "V" }).unwrap(); }
    writeln!(cs, "static const uint8_t IN[{}][48]={{", ins.len()).unwrap();
    for t in ins { writeln!(cs, "  {{{}}},", t.iter().flat_map(|x| x.to_le_bytes()).map(|b| b.to_string()).collect::<Vec<_>>().join(",")).unwrap(); }
    cs += "};\nstatic void pv(int k,int i,V r){uint8_t b[16];vst1q_u8(b,r);printf(\"%d %d \",k,i);for(int j=15;j>=0;j--)printf(\"%02x\",b[j]);printf(\"\\n\");}\nstatic void ps(int k,int i,uint64_t r){printf(\"%d %d %016llx\\n\",k,i,(unsigned long long)r);}\nint main(void){\n";
    writeln!(cs, "  for(int i=0;i<{};i++){{V a=vld1q_u8(IN[i]),b=vld1q_u8(IN[i]+16),c=vld1q_u8(IN[i]+32);", ins.len()).unwrap();
    for (k, c) in cases.iter().enumerate() { writeln!(cs, "    {}({k},i,k{k}(a,b,c));", if c.scalar.is_some() { "ps" } else { "pv" }).unwrap(); }
    cs += "  }\n}\n";
    for opt in [O0, O2] {
        let out = common::run_opt(name, &ir, &cs, opt);
        let got: HashMap<(usize, usize), u128> = out.lines().map(|l| {
            let p: Vec<&str> = l.split(' ').collect();
            ((p[0].parse().unwrap(), p[1].parse().unwrap()), u128::from_str_radix(p[2], 16).unwrap())
        }).collect();
        let mut bad = Vec::new();
        for &(k, i, e) in &expected {
            let c = &cases[k];
            let fs = match c.scalar { Some(Type::F32) => Some(VecShape::F32x4), Some(Type::F64) => Some(VecShape::F64x2), _ => c.fshape };
            if got.get(&(k, i)).is_none_or(|&g| !same_lanes(e, g, fs)) {
                if bad.len() < 20 { bad.push(format!("case {k} [{}] in {i}: exp {e:032x} got {:?}", c.body.replace('\n', ";"), got.get(&(k, i)))); }
                else { bad.push(String::new()); }
            }
        }
        assert!(bad.is_empty(), "{name} {opt:?}: {} mismatches\n{}", bad.len(), bad.join("\n"));
    }
}

#[test]
fn vec_ops_core_against_interpreter() {
    require_cc!();
    let mut v = Vec::new();
    // 1. Lanes, insert/extract, splats.
    for &s in VecShape::ALL {
        let (t, n, fs) = (s.lane_ty(), s.lanes() as u8, s.is_float().then_some(s));
        for lane in [0, 1, n - 1] { v.push(sc(format!("r = extractlane.{s} a, {lane}"), t)); }
        let op = if s.is_float() { "fadd" } else { "iadd" };
        for (i, j) in [(0u8, 0u8), (1, 0), (n - 1, 1), (0, n - 1)] {
            v.push(vc(format!("x = extractlane.{s} b, {j}\n  r = insertlane.{s} a, x, {i}"), fs));
            v.push(vc(format!("x0 = extractlane.{s} b, {j}\n  x = {op} x0, x0\n  r = insertlane.{s} a, x, {i}"), fs));
            v.push(vc(format!("x = extractlane.{s} a, {j}\n  r = insertlane.{s} a, x, {i}"), fs));
            v.push(vc(format!("x = extractlane.{s} b, {j}\n  y = insertlane.{s} a, x, {i}\n  z = insertlane.{s} b, x, {j}\n  r = vbxor.i8x16 y, z"), None));
        }
        if !s.is_float() { v.push(vc(format!("z = iconst.{t} 0\n  r = insertlane.{s} a, z, {}", n - 1), None)); }
        v.push(vc(format!("x = extractlane.{s} a, 1\n  r = splat.{s} x"), fs));
        let ks: Vec<String> = if s.is_float() {
            if t == Type::F32 { [1.0f32,-0.0,0.1,f32::INFINITY].map(|x| format!("fconst.f32 {:#x}", x.to_bits())).into() }
            else { [1.0f64,-0.0,0.1,f64::NEG_INFINITY].map(|x| format!("fconst.f64 {:#x}", x.to_bits())).into() }
        } else {
            ["0","1","-1","0x12","0x1200","0x12345678","-0x7f","0x5a5a5a5a5a5a5a5a"].map(|c| format!("iconst.{t} {c}")).into()
        };
        for k in ks { v.push(vc(format!("k = {k}\n  r = splat.{s} k"), fs)); }
        for off in [0u32, t.bytes(), 16 - t.bytes()] { v.push(vc(format!("p = stack_addr ss0\n  store a, p\n  x = load.{t} p+{off}\n  r = splat.{s} x"), fs)); }
    }
    // 2. Unary & conversions.
    v.push(vc("r = vpopcnt.i8x16 a", None));
    for s in INT_SHAPES { for op in ["ineg", "bnot"] { v.push(vc(format!("r = v{op}.{s} a"), None)); } }
    for s in FLOAT_SHAPES {
        for op in ["fneg","fabs","sqrt","floor","ceil","ftrunc","nearest","round","stof","utof"] { v.push(vc(format!("r = v{op}.{s} a"), Some(s))); }
    }
    for s in [VecShape::I32x4, VecShape::I64x2] { for op in ["ftos_sat","ftou_sat"] { v.push(vc(format!("r = v{op}.{s} a"), None)); } }
    // 3. Binary, shifts, MLA/MLS, BIC/ORN, NEON sqdmulh/vswizzle.
    for s in INT_SHAPES {
        for op in ["iadd","isub","imul","band","bor","bxor","ishl","ushr","sshr","smin","smax","umin","umax"] { v.push(vc(format!("r = v{op}.{s} a, b"), None)); }
        for body in [
            format!("r = vimul.{s} a, a"), format!("m = vimul.{s} b, c\n  r = viadd.{s} a, m"),
            format!("m = vimul.{s} b, c\n  r = viadd.{s} m, a"), format!("m = vimul.{s} b, c\n  r = visub.{s} a, m"),
            format!("m = vimul.{s} b, b\n  r = viadd.{s} a, m"), format!("m = vimul.{s} a, b\n  x = viadd.{s} a, m\n  r = vbxor.{s} x, a"),
            format!("m = vimul.{s} b, a\n  x = visub.{s} a, m\n  y = vbxor.{s} x, b\n  r = vbxor.{s} y, a"),
            format!("r = vsmax.{s} a, a"), format!("n = vbnot.{s} b\n  r = vband.{s} a, n"),
            format!("n = vbnot.{s} a\n  r = vband.{s} n, b"), format!("n = vbnot.{s} b\n  r = vbor.{s} a, n"),
        ] { v.push(vc(body, None)); }
        let (t, lb) = (s.lane_ty(), s.lane_bits() as u64);
        for op in ["ishl","ushr","sshr"] {
            for amt in [0, 1, lb - 1, lb, lb + 3, 2 * lb + 1] { v.push(vc(format!("k = iconst.{t} {amt}\n  m = splat.{s} k\n  r = v{op}.{s} a, m"), None)); }
            v.push(vc(format!("m = vconst 0x0f0e0d0c0b0a0908, 0x0706050403020100\n  r = v{op}.{s} a, m"), None));
            v.push(vc(format!("m = vconst 0x4100000000000003, 0xffffffffffffffff\n  r = v{op}.{s} a, m"), None));
        }
    }
    if common::aarch64() {
        for s in [VecShape::I16x8, VecShape::I32x4] {
            for op in ["sqdmulh","sqrdmulh"] {
                v.push(vc(format!("r = v{op}.{s} a, b"), None));
                v.push(vc(format!("r = v{op}.{s} a, a"), None));
                v.push(vc(format!("m = vconst 0x8000800080008000, 0x8000000080000000\n  r = v{op}.{s} a, m"), None));
            }
        }
        for body in ["r = vswizzle.i8x16 a, b", "r = vswizzle.i8x16 a, a", "m = vconst 0x0f0e0d0c0b0a0908, 0x1011800001020304\n  r = vswizzle.i8x16 a, m", "k = iconst.i8 15\n  m = splat.i8x16 k\n  i = vband.i8x16 b, m\n  r = vswizzle.i8x16 a, i"] { v.push(vc(body, None)); }
    }
    for s in FLOAT_SHAPES {
        for op in ["fadd","fsub","fmul","fdiv","fmin","fmax","fcopysign"] { v.push(vc(format!("r = v{op}.{s} a, b"), Some(s))); }
        v.push(vc(format!("r = vfmin.{s} a, a"), Some(s)));
        v.push(vc(format!("r = vfcopysign.{s} a, a"), Some(s)));
    }
    // 4. Compares, selects, reductions, bitmasks, composites.
    for s in INT_SHAPES {
        for cc in IntCC::ALL {
            let cc = cc.name();
            for body in [
                format!("r = vicmp.{s} {cc} a, b"), format!("r = vicmp.{s} {cc} a, a"),
                format!("z = vconst 0, 0\n  r = vicmp.{s} {cc} a, z"), format!("z = vconst 0, 0\n  r = vicmp.{s} {cc} z, a"),
                format!("m = vicmp.{s} {cc} a, b\n  r = vselect m, a, b"), format!("m = vicmp.{s} {cc} a, b\n  r = vselect m, b, a"),
                format!("m = vicmp.{s} {cc} a, a\n  r = vselect m, a, a"), format!("m = vicmp.{s} {cc} b, a\n  r = vselect m, a, b"),
                format!("m = vicmp.{s} {cc} a, b\n  n = vbnot.{s} m\n  r = vselect n, a, b"),
                format!("m = vicmp.{s} {cc} a, b\n  n = vbnot.{s} m\n  t1 = vband.{s} m, a\n  t2 = vband.{s} n, b\n  r = vbor.{s} t1, t2"),
            ] { v.push(vc(body, None)); }
        }
        for op in ["iadd","smin","smax","umin","umax"] { v.push(sc(format!("r = vreduce_{op}.{s} a"), s.lane_ty())); }
        v.push(sc(format!("m = vicmp.{s} eq a, b\n  r = vbitmask.{s} m"), Type::I32));
        v.push(sc(format!("z = vconst 0, 0\n  m = vicmp.{s} slt a, z\n  r = vbitmask.{s} m"), Type::I32));
    }
    for s in FLOAT_SHAPES {
        for cc in FloatCC::ALL {
            let cc = cc.name();
            v.push(vc(format!("r = vfcmp.{s} {cc} a, b"), None));
            v.push(vc(format!("r = vfcmp.{s} {cc} a, a"), None));
            v.push(vc(format!("z = vconst 0, 0\n  r = vfcmp.{s} {cc} a, z"), None));
            v.push(vc(format!("z = vconst 0, 0\n  r = vfcmp.{s} {cc} z, a"), None));
        }
        for cc in ["ne","uno","lt","ord"] { v.push(vc(format!("m = vfcmp.{s} {cc} a, b\n  r = vselect m, a, b"), Some(s))); }
        for op in ["fadd","fmin","fmax"] { v.push(sc(format!("r = vreduce_{op}.{s} a"), s.lane_ty())); }
    }
    for &s in VecShape::ALL { v.push(sc(format!("r = vbitmask.{s} a"), Type::I32)); }
    for body in [
        "r = vselect c, a, b", "r = vselect a, a, b", "r = vselect c, a, a", "n = vbnot.i8x16 c\n  r = vselect n, a, b",
        "z = vconst 0, 0\n  r = vselect c, a, z", "z = vconst 0, 0\n  r = vselect c, z, b",
        "o = vconst -1, -1\n  r = vselect c, o, b", "o = vconst -1, -1\n  r = vselect c, a, o",
        "x = vselect c, a, b\n  r = vbxor.i8x16 x, c", "x = vselect c, a, b\n  r = vbxor.i8x16 x, a",
        "x = vselect c, a, b\n  y = vbxor.i8x16 x, a\n  r = vbxor.i8x16 y, b",
        "n = vbnot.i8x16 c\n  t1 = vband.i8x16 c, a\n  t2 = vband.i8x16 b, n\n  r = vbor.i8x16 t1, t2",
        "n = vbnot.i8x16 c\n  t1 = vband.i32x4 a, c\n  t2 = vband.i32x4 n, b\n  r = vbor.i32x4 t2, t1",
        "n = vbnot.i8x16 c\n  t1 = vband.i64x2 c, a\n  t2 = vband.i16x8 n, b\n  r = vbor.i8x16 t2, t1",
        "n = vbnot.i8x16 c\n  t1 = vband.i8x16 c, a\n  t2 = vband.i8x16 n, b\n  o = vbor.i8x16 t1, t2\n  r = vbxor.i8x16 o, t1",
        "n = vbnot.i8x16 c\n  t1 = vband.i8x16 c, a\n  t2 = vband.i8x16 n, b\n  o = vbor.i8x16 t1, t2\n  r = vbxor.i8x16 o, c",
        "n = vbnot.i8x16 c\n  t1 = vband.i8x16 c, a\n  t2 = vband.i8x16 n, b\n  o = vbor.i8x16 t1, t2\n  r = vbxor.i8x16 o, n",
    ] { v.push(vc(body, None)); }
    v.extend([
        sc("m = vimul.i32x4 a, b\n  s = viadd.i32x4 m, c\n  r = vreduce_iadd.i32x4 s", Type::I32),
        sc("m = vfmul.f64x2 a, b\n  s = vfadd.f64x2 m, c\n  r = vreduce_fadd.f64x2 s", Type::F64),
        sc("m = vfmul.f32x4 a, a\n  r = vreduce_fadd.f32x4 m", Type::F32),
        sc("w = extractlane.f64x2 a, 0\n  d = splat.f64x2 w\n  m = vicmp.i8x16 eq d, b\n  r = extractlane.f64x2 m, 0", Type::F64),
        sc("w = extractlane.f64x2 a, 0\n  d = splat.f64x2 w\n  m = vicmp.i8x16 eq d, b\n  r = extractlane.f64x2 m, 1", Type::F64),
        sc("w = extractlane.f64x2 a, 0\n  d = splat.f64x2 w\n  f1 = vicmp.i8x16 eq d, b\n  f2 = vicmp.i8x16 slt d, c\n  lo = extractlane.i64x2 f1, 0\n  hi = extractlane.i64x2 f2, 1\n  r = bxor lo, hi", Type::I64),
        sc("m = vicmp.i16x8 sgt a, b\n  x = vselect m, a, b\n  r = vreduce_smax.i16x8 x", Type::I16),
        vc("f = vstof.f32x4 a\n  g = vfadd.f32x4 f, f\n  r = vftos_sat.i32x4 g", None),
        vc("f = vutof.f64x2 a\n  g = vfloor.f64x2 f\n  r = vftou_sat.i64x2 g", None),
        vc("e = extractlane.f64x2 a, 1\n  s = splat.f64x2 e\n  r = vfmul.f64x2 b, s", Some(VecShape::F64x2)),
        vc("e = extractlane.i32x4 a, 1\n  s = splat.i32x4 e\n  r = vfmul.f64x2 s, b", Some(VecShape::F64x2)),
        vc("e = extractlane.i64x2 a, 0\n  s = splat.i64x2 e\n  r = vfmul.f64x2 b, s", Some(VecShape::F64x2)),
        vc("e = vreduce_iadd.i32x4 a\n  s = splat.i32x4 e\n  m = vfmul.f64x2 s, b\n  r = vfadd.f64x2 m, c", Some(VecShape::F64x2)),
        vc("x = shuffle a, b, [0,1,2,3,4,5,6,7,16,17,18,19,20,21,22,23]\n  y = shuffle a, b, [8,9,10,11,12,13,14,15,24,25,26,27,28,29,30,31]\n  r = vfadd.f64x2 x, y", Some(VecShape::F64x2)),
        vc("m = vfmul.f64x2 a, a\n  n = vfmul.f64x2 b, c\n  x = shuffle m, n, [0,1,2,3,4,5,6,7,16,17,18,19,20,21,22,23]\n  y = shuffle m, n, [8,9,10,11,12,13,14,15,24,25,26,27,28,29,30,31]\n  r = vfadd.f64x2 y, x", Some(VecShape::F64x2)),
        vc("x = shuffle a, a, [0,1,2,3,4,5,6,7,16,17,18,19,20,21,22,23]\n  y = shuffle a, a, [8,9,10,11,12,13,14,15,24,25,26,27,28,29,30,31]\n  r = vfadd.f64x2 x, y", Some(VecShape::F64x2)),
        sc("e = extractlane.f64x2 a, 1\n  p = extractlane.f64x2 b, 0\n  q = extractlane.f64x2 c, 0\n  m = fmul p, e\n  n = fmul e, q\n  r = fadd m, n", Type::F64),
        sc("e = extractlane.f64x2 a, 1\n  p = extractlane.f64x2 b, 0\n  q = extractlane.f64x2 c, 1\n  m = fmul p, e\n  n = fmul e, q\n  s = fadd m, n\n  r = fsub s, e", Type::F64),
        sc("e = extractlane.f64x2 a, 1\n  m = fmul e, e\n  f = extractlane.f64x2 b, 1\n  r = fmul m, f", Type::F64),
        vc("p0 = extractlane.f64x2 a, 0\n  p = fmul p0, p0\n  s = splat.f64x2 p\n  q0 = extractlane.f64x2 b, 1\n  q = fadd q0, q0\n  r = insertlane.f64x2 s, q, 1", Some(VecShape::F64x2)),
        vc("p0 = extractlane.f64x2 a, 0\n  p = fmul p0, p0\n  s = splat.f64x2 p\n  q0 = extractlane.f64x2 b, 1\n  q = fadd q0, p\n  i = insertlane.f64x2 s, q, 1\n  t = splat.f64x2 q\n  u = vfmul.f64x2 i, t\n  w = splat.f64x2 p\n  r = vfsub.f64x2 u, w", Some(VecShape::F64x2)),
        vc("x = viadd.i8x16 a, b\n  y = vbxor.i8x16 a, c\n  r = shuffle x, y, [0,17,2,19,4,21,6,23,8,25,10,27,12,29,14,31]", None),
        vc("x = vushr.i32x4 a, b\n  y = vishl.i32x4 b, a\n  r = vicmp.i32x4 ult x, y", None),
        vc("x1 = viadd.i32x4 a, b\n  x2 = visub.i32x4 a, c\n  x3 = vimul.i32x4 b, c\n  x4 = vbxor.i32x4 a, c\n  x5 = vsmax.i32x4 b, a\n  x6 = vumin.i32x4 c, b\n  x7 = vishl.i32x4 a, b\n  x8 = vsshr.i32x4 c, a\n  y1 = viadd.i32x4 x1, x5\n  y2 = viadd.i32x4 x2, x6\n  y3 = viadd.i32x4 x3, x7\n  y4 = viadd.i32x4 x4, x8\n  z1 = vimul.i32x4 y1, y2\n  z2 = vimul.i32x4 y3, y4\n  w = vbor.i32x4 z1, z2\n  r = vbxor.i32x4 w, x1", None),
    ]);
    let ins = vec_inputs();
    let mid = v.len() / 2;
    run_vec_cases("vec_core_a", &v[..mid], &ins, "");
    run_vec_cases("vec_core_b", &v[mid..], &ins, "");

    // 5. Vector zero tests (`ptest` / `vreduce_umax == 0`).
    let lanes = "l0 = extractlane.i64x2 v, 0\n  l1 = extractlane.i64x2 v, 1\n  x = bor l0, l1";
    let mut zc = Vec::new();
    for pre in ["v = vband.i64x2 a, b", "n = vbnot.i64x2 a\n  v = vband.i64x2 n, b", "n = vbnot.i8x16 b\n  v = vband.i32x4 a, n", "v = vbxor.i8x16 a, b"] {
        for cc in ["eq", "ne"] { zc.push(sc(format!("{pre}\n  {lanes}\n  z = iconst.i64 0\n  r = icmp {cc} x, z"), Type::I8)); }
        zc.push(sc(format!("{pre}\n  {lanes}\n  brif x, block1, block2\nblock1: one = iconst.i64 1\n  return one\nblock2: r = iconst.i64 2"), Type::I64));
    }
    for s in INT_SHAPES { for cc in ["eq", "ne"] { zc.push(sc(format!("m = vreduce_umax.{s} a\n  z = iconst.{} 0\n  r = icmp {cc} m, z", s.lane_ty()), Type::I8)); } }
    let alt = 0x5555_5555_5555_5555_5555_5555_5555_5555u128;
    let vs = [0, 1, 1<<63, 1<<64, 1<<127, u128::MAX, alt, !alt, !1, !(1<<127), 0x80<<56];
    let zins: Vec<[u128; 3]> = vs.iter().flat_map(|&a| vs.iter().map(move |&b| [a, b, !a])).collect();
    run_vec_cases("vec_zero", &zc, &zins, "");
}

#[test]
fn vec_ops_shuffles_loops_snan_exact_and_splat_shift() {
    require_cc!();
    let ins = vec_inputs();
    // 1. Shuffles (zip/uzp/trn/dup/rev/ins/ext/random).
    let mut pats: Vec<[u8; 16]> = Vec::new();
    let from_lanes = |l: &[u8], es: usize| -> [u8; 16] { let mut idx = [0u8; 16]; for (j, &k) in l.iter().enumerate() { for t in 0..es { idx[j * es + t] = k * es as u8 + t as u8; } } idx };
    for es in [1usize, 2, 4, 8] {
        let (n, h) = ((16 / es) as u8, (8 / es) as u8);
        for (p, q) in [(0u8, n), (n, 0), (0, 0)] {
            for l in [
                (0..n).map(|i| if i % 2 == 0 { p + i / 2 } else { q + i / 2 }).collect::<Vec<_>>(),
                (0..n).map(|i| if i % 2 == 0 { p + h + i / 2 } else { q + h + i / 2 }).collect(),
                (0..n).map(|i| if i < h { p + 2 * i } else { q + 2 * (i - h) }).collect(),
                (0..n).map(|i| if i < h { p + 2 * i + 1 } else { q + 2 * (i - h) + 1 }).collect(),
                (0..n).map(|i| if i % 2 == 0 { p + i } else { q + i - 1 }).collect(),
                (0..n).map(|i| if i % 2 == 0 { p + i + 1 } else { q + i }).collect(),
            ] { pats.push(from_lanes(&l, es)); }
        }
        for k in [0, n - 1, n, 2 * n - 1] { pats.push(from_lanes(&vec![k; n as usize], es)); }
        for c in [2usize, 4, 8].into_iter().filter(|&c| c > es) { pats.push(from_lanes(&(0..n as usize).map(|i| (i ^ (c / es - 1)) as u8).collect::<Vec<_>>(), es)); }
        for (j, k) in [(0u8, n), (n - 1, n + 1), (1, 0), (h, 2 * n - 1)] {
            let mut l: Vec<u8> = (0..n).collect(); l[j as usize] = k; pats.push(from_lanes(&l, es));
            let mut l2: Vec<u8> = (n..2 * n).collect(); l2[j as usize] = k % n; pats.push(from_lanes(&l2, es));
        }
    }
    pats.extend([std::array::from_fn(|i| i as u8), std::array::from_fn(|i| 16 + i as u8)]);
    for s in [1u8, 3, 8, 15] { pats.extend([std::array::from_fn(|i| s + i as u8), std::array::from_fn(|i| (16 + s + i as u8) % 32), std::array::from_fn(|i| (s + i as u8) % 16)]); }
    let mut x = 0x1234_5678_9abc_def1u64;
    for k in 0..12 { let m = if k % 2 == 0 { 32 } else { 16 }; pats.push(std::array::from_fn(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x % m) as u8 })); }
    let mut shuf = Vec::new();
    for idx in pats {
        let t = idx.map(|i| i.to_string()).join(",");
        shuf.extend([vc(format!("r = shuffle a, b, [{t}]"), None), vc(format!("r = shuffle a, a, [{t}]"), None), vc(format!("z = vconst 0, 0\n  r = shuffle a, z, [{t}]"), None), vc(format!("z = vconst 0, 0\n  r = shuffle z, b, [{t}]"), None)]);
    }
    run_vec_cases("vec_shuffles", &shuf, &ins, "");

    // 2. Loops, calls, pressure, unaligned far stack offsets.
    let mut pb = String::new();
    for k in 0..24 { writeln!(pb, "  k{k} = vconst {:#x}, {:#x}\n  x{k} = viadd.i16x8 a, k{k}", 0x0101_0101_0101_0101u64.wrapping_mul(k + 3) ^ (k << 40), 0x1234_5678u64.wrapping_mul(k + 1) << 8).unwrap(); }
    pb += "  y0 = call @vhelp(a, b)\n";
    for k in 0..24 { writeln!(pb, "  y{} = vbxor.i16x8 y{k}, x{k}\n  w{k} = vimul.i16x8 y{}, k{k}", k + 1, k + 1).unwrap(); }
    pb += "  r0 = vbxor.i16x8 w0, w1\n";
    for k in 2..24 { writeln!(pb, "  r{} = viadd.i16x8 r{}, w{k}", k - 1, k - 2).unwrap(); }
    pb += "  r = vbxor.i16x8 r22, c";
    let loops = [
        vc("z = vconst 0, 0\n  zi = iconst.i64 0\n  jump block1(zi, z, a)\nblock1(i: i64, acc: v128, x: v128): n = iconst.i64 7\n  cc = icmp ult i, n\n  brif cc, block2, block3\nblock2: t = trunc.i32 i\n  s = splat.i32x4 t\n  m = vimul.i32x4 x, s\n  acc2 = viadd.i32x4 acc, m\n  k = vconst 0x0000000300000001, 0x0000000700000005\n  x1 = vbxor.i32x4 x, k\n  x2 = shuffle x1, b, [4,5,6,7,16,17,18,19,12,13,14,15,24,25,26,27]\n  sh = iconst.i32 3\n  shs = splat.i32x4 sh\n  x3 = vushr.i32x4 x2, shs\n  x4 = viadd.i32x4 x3, c\n  one = iconst.i64 1\n  i2 = iadd i, one\n  jump block1(i2, acc2, x4)\nblock3: r = vbxor.i32x4 acc, x", None),
        sc("z = fconst.f32 0\n  zi = iconst.i64 0\n  jump block1(zi, z, a)\nblock1(i: i64, s: f32, x: v128): n = iconst.i64 5\n  cc = icmp ult i, n\n  brif cc, block2, block3\nblock2: h = fconst.f32 0x3f000000\n  hv = splat.f32x4 h\n  y = vfmul.f32x4 x, hv\n  y2 = vfadd.f32x4 y, b\n  y3 = vfmin.f32x4 y2, c\n  q = vreduce_fadd.f32x4 y3\n  s2 = fadd s, q\n  one = iconst.i64 1\n  i2 = iadd i, one\n  jump block1(i2, s2, y3)\nblock3: r = fadd s, s", Type::F32),
        vc("x = call @vhelp(a, b)\n  y = call @vhelp(x, c)\n  k = vconst 0x123456789abcdef0, 0x0fedcba987654321\n  z = call @vhelp(k, a)\n  p = viadd.i64x2 x, y\n  q = vbxor.i64x2 p, z\n  r = vbxor.i64x2 q, c", None),
        vc(pb.trim_start().to_string(), None),
        vc("p = stack_addr ss0\n  store b, p\n  zi = iconst.i64 0\n  jump block1(zi, a)\nblock1(i: i64, acc: v128): n = iconst.i64 4\n  cc = icmp ult i, n\n  brif cc, block2, block3\nblock2: two = iconst.i64 2\n  o = ishl i, two\n  q = iadd p, o\n  e = load.i32 q\n  s = splat.i32x4 e\n  acc2 = viadd.i32x4 acc, s\n  l = extractlane.i32x4 acc2, 3\n  acc3 = insertlane.i32x4 acc2, l, 0\n  one = iconst.i64 1\n  i2 = iadd i, one\n  jump block1(i2, acc3)\nblock3: r = vbxor.i32x4 acc, c", None),
        vc("p = stack_addr ss1\n  store a, p+264\n  store b, p+296\n  store c, p+520\n  x = load.v128 p+264\n  y = load.v128 p+296\n  z = load.v128 p+520\n  u = viadd.i64x2 x, y\n  r = vbxor.i64x2 u, z", None),
    ];
    run_vec_cases("vec_loops", &loops, &ins, "func @vhelp(v128, v128) -> v128 local noinline {\nblock0(a: v128, b: v128): x = viadd.i8x16 a, b\n  y = shuffle x, a, [15,14,13,12,11,10,9,8,23,22,21,20,19,18,17,16]\n  r = vbxor.i8x16 y, b\n  return r\n}\n");

    // 3. Exact-bit + sNaN float min/max reductions.
    let mut exact = Vec::new();
    for s in FLOAT_SHAPES {
        for op in ["fmin", "fmax"] {
            exact.push(sc(if s.lane_ty() == Type::F32 { format!("q = vreduce_{op}.{s} a\n  bits = bitcast.i32 q\n  r = uext.i64 bits") } else { format!("q = vreduce_{op}.{s} a\n  r = bitcast.i64 q") }, Type::I64));
        }
    }
    let f32v = |l: [u32; 4]| (l[0] as u128) | ((l[1] as u128) << 32) | ((l[2] as u128) << 64) | ((l[3] as u128) << 96);
    let f64v = |l: [u64; 2]| (l[0] as u128) | ((l[1] as u128) << 64);
    let mut eins = ins;
    let snan32 = 0x7f80_0001u32;
    let one32 = 1.0f32.to_bits();
    for l in 0..4 { eins.push([f32v(std::array::from_fn(|k| if k == l { snan32 } else { one32 + ((k as u32) << 20) })); 3]); }
    for vec in [
        f32v([0x7fc0_1234,0x7fc0_dead,0x7f80_0001,0xffc0_0001]), f32v([0x7f80_0001,0x7fbf_abcd,0xffbf_1234,0x7fc0_5678]),
        f32v([0x7f80_0000,0,0x8000_0000,0x3f80_0000]), f32v([0x8000_0000,0,0xffc0_1234,0x7fc0_1234]), f32v([0,0x8000_0000,0x8000_0000,0]),
        f64v([0x7ff0_0000_0000_0001, 2.0f64.to_bits()]), f64v([2.0f64.to_bits(), 0x7ff0_0000_0000_0001]),
        f64v([0x7ff8_0000_1234_5678,0x7ff8_0000_dead_beef]), f64v([0x7ff0_0000_0000_0001,0x7ff7_abcd_1234_5678]),
        f64v([0x7ff0_0000_0000_0000,0]), f64v([0x8000_0000_0000_0000,0]), f64v([0x7ff8_0000_0000_0000,0x3ff0_0000_0000_0000]),
    ] { eins.push([vec; 3]); }
    run_vec_cases("vec_exact_minmax", &exact, &eins, "");

    // 4. Shift by a constant splat of another shape.
    let mut sir = String::new();
    let specs = [
        ("vishl","i16x8","i32x4","i32",0x0008_0003u64), ("vushr","i16x8","i32x4","i32",0x0008_0003), ("vsshr","i16x8","i32x4","i32",0x0008_0003),
        ("vishl","i16x8","i32x4","i32",0x0005_0005), ("vushr","i16x8","i64x2","i64",0x0001_0002_0003_0004),
        ("vishl","i32x4","i64x2","i64",0x0000_0009_0000_0001), ("vsshr","i32x4","i64x2","i64",0x0000_0009_0000_0001),
        ("vushr","i32x4","i16x8","i16",3), ("vishl","i64x2","i32x4","i32",7), ("vushr","i64x2","i8x16","i8",1), ("vishl","i8x16","i16x8","i16",0x0301),
    ];
    for (k, &(op, sh, ssh, sty, val)) in specs.iter().enumerate() {
        writeln!(sir, "func @sh{k}(i64) -> i64 export {{\nblock0(v0: i64): v1 = splat.i64x2 v0\n  v2 = iconst.{sty} {val}\n  v3 = splat.{ssh} v2\n  v4 = {op}.{sh} v1, v3\n  v5 = extractlane.i64x2 v4, 1\n  return v5\n}}").unwrap();
    }
    let args = [0x0001_0001_0001_0001u64, 0x8000_8000_8000_8000, 0xf1d8_61d3_f1d8_61d3, 0x0123_4567_89ab_cdef];
    let mut scsrc = String::from("#include <stdio.h>\n#include <stdint.h>\n");
    for k in 0..specs.len() { writeln!(scsrc, "uint64_t sh{k}(uint64_t);").unwrap(); }
    writeln!(scsrc, "static volatile uint64_t tab[]={{{}}};\nint main(void){{", args.map(|x| format!("{x}ull")).join(",")).unwrap();
    for k in 0..specs.len() { writeln!(scsrc, "  for(int i=0;i<4;i++)printf(\"sh{k} %d %llx\\n\",i,(unsigned long long)sh{k}(tab[i]));").unwrap(); }
    scsrc += "}\n";
    let m = parse::parse_module(&sir).unwrap();
    for opt in [O0, O2] {
        let out = common::run_opt("splatshift", &sir, &scsrc, opt);
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!((lines.len(), lines[0], lines[5], lines[9], lines[2]), (specs.len() * 4, "sh0 0 100000801000008", "sh1 1 80100000801000", "sh2 1 ff80f000ff80f000", "sh0 2 d8000e98d8000e98"));
        for l in lines {
            let p: Vec<&str> = l.split(' ').collect();
            let want = run_outcome(&m, m.decls.func_by_name(p[0]).unwrap(), &[Val::u64(args[p[1].parse::<usize>().unwrap()])], 100_000).result.unwrap()[0].as_u64();
            assert_eq!(u64::from_str_radix(p[2], 16).unwrap(), want, "{opt:?} {l}");
        }
    }
}

#[test]
fn neon_intrinsics_shift_insert_and_xar() {
    if !common::aarch64() { return; }
    require_cc!();
    // 1. NEON intrinsics oracle.
    let cases: &[(&str, &str, u8)] = &[
        ("r = vfmin.f32x4 a, b", "vreinterpretq_u8_f32(vminnmq_f32(vminnmq_f32(fa,fa),vminnmq_f32(fb,fb)))", 4),
        ("r = vfmax.f64x2 a, b", "vreinterpretq_u8_f64(vmaxnmq_f64(vmaxnmq_f64(da,da),vmaxnmq_f64(db,db)))", 8),
        ("r = vftos_sat.i32x4 a", "vreinterpretq_u8_s32(vcvtq_s32_f32(fa))", 0),
        ("r = vftou_sat.i64x2 a", "vreinterpretq_u8_u64(vcvtq_u64_f64(da))", 0),
        ("r = vround.f32x4 a", "vreinterpretq_u8_f32(vrndaq_f32(fa))", 4),
        ("r = vnearest.f64x2 a", "vreinterpretq_u8_f64(vrndnq_f64(da))", 8),
        ("r = vfloor.f32x4 a", "vreinterpretq_u8_f32(vrndmq_f32(fa))", 4),
        ("r = vutof.f32x4 a", "vreinterpretq_u8_f32(vcvtq_f32_u32(vreinterpretq_u32_u8(a)))", 4),
        ("r = vsqrt.f64x2 a", "vreinterpretq_u8_f64(vsqrtq_f64(da))", 8),
        ("r = vfcopysign.f32x4 a, b", "vbslq_u8(vreinterpretq_u8_u32(vdupq_n_u32(0x7fffffff)),a,b)", 4),
        ("r = vfcmp.f64x2 ne a, b", "vmvnq_u8(vreinterpretq_u8_u64(vceqq_f64(da,db)))", 0),
        ("r = vicmp.i16x8 sle a, b", "vreinterpretq_u8_u16(vcleq_s16(vreinterpretq_s16_u8(a),vreinterpretq_s16_u8(b)))", 0),
        ("r = vsmin.i64x2 a, b", "vreinterpretq_u8_s64(vbslq_s64(vcgtq_s64(vreinterpretq_s64_u8(b),vreinterpretq_s64_u8(a)),vreinterpretq_s64_u8(a),vreinterpretq_s64_u8(b)))", 0),
        ("r = vimul.i16x8 a, b", "vreinterpretq_u8_u16(vmulq_u16(vreinterpretq_u16_u8(a),vreinterpretq_u16_u8(b)))", 0),
        ("r = vpopcnt.i8x16 a", "vcntq_u8(a)", 0),
        ("r = shuffle a, b, [0,16,1,17,2,18,3,19,4,20,5,21,6,22,7,23]", "vzip1q_u8(a,b)", 0),
        ("r = shuffle a, b, [2,3,6,7,10,11,14,15,18,19,22,23,26,27,30,31]", "vreinterpretq_u8_u16(vuzp2q_u16(vreinterpretq_u16_u8(a),vreinterpretq_u16_u8(b)))", 0),
        ("r = shuffle a, b, [5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20]", "vextq_u8(a,b,5)", 0),
        ("r = shuffle a, a, [3,2,1,0,7,6,5,4,11,10,9,8,15,14,13,12]", "vrev32q_u8(a)", 0),
        ("r = shuffle a, a, [9,0,15,15,3,4,12,1,0,0,8,7,6,5,2,11]", "vqtbl1q_u8(a,(uint8x16_t){9,0,15,15,3,4,12,1,0,0,8,7,6,5,2,11})", 0),
    ];
    let ins = vec_inputs();
    let mut ir = String::new();
    let mut c = String::from("#include <arm_neon.h>\n#include <stdio.h>\n#include <string.h>\n#include <stdint.h>\n#include <math.h>\ntypedef uint8x16_t V;\n");
    for (k, &(body, _, _)) in cases.iter().enumerate() {
        writeln!(ir, "func @n{k}(v128, v128) -> v128 export {{\nblock0(a: v128, b: v128): {body}\n  return r\n}}").unwrap();
        writeln!(c, "V n{k}(V,V);").unwrap();
    }
    // 2. Raw NEON `sli`/`sri` (vector + 64-bit scalar) with live & aliased operands.
    let enc = |left: bool, lane: u32, bytes: u64, amt: u32| -> u32 {
        let (op, imm, sc) = (if left { 0b01010 } else { 0b01000 }, if left { lane + amt } else { 2 * lane - amt }, lane == 64 && bytes == 8);
        0x2F00_0400 | (u32::from(bytes == 16 || sc) << 30) | (u32::from(sc) << 28) | (imm << 16) | (op << 11)
    };
    let mut raw_cases = Vec::new();
    for (lane, bytes, l_amts, r_amts) in [
        (8u32, 8u64, &[0u32,1,4,7][..], &[1u32,4,8][..]), (8, 16, &[0,1,3,7], &[1,5,8]),
        (16, 8, &[0,1,9,15], &[1,16]), (16, 16, &[0,1,5,15], &[1,9,16]),
        (32, 8, &[0,1,17,31], &[1,32]), (32, 16, &[0,1,13,31], &[1,19,32]), (64, 16, &[0,1,37,63], &[1,41,64]),
    ] {
        for &a in l_amts { raw_cases.push((true, lane, bytes, a)); }
        for &a in r_amts { raw_cases.push((false, lane, bytes, a)); }
    }
    let sc_raw = [(true,0u32),(true,1),(true,31),(true,63),(false,1),(false,33),(false,64)];
    let mut decls = BTreeSet::new();
    for &(l, ln, b, a) in &raw_cases {
        let sym = format!("__forge_a64_raw_{:08x}_Dnt_v128v128v128", enc(l, ln, b, a));
        if decls.insert(sym.clone()) { writeln!(ir, "decl @{sym}(v128, v128) -> v128 import").unwrap(); }
    }
    for &(l, a) in &sc_raw {
        let sym = format!("__forge_a64_raw_{:08x}_Dnt_f64f64f64", enc(l, 64, 8, a));
        if decls.insert(sym.clone()) { writeln!(ir, "decl @{sym}(f64, f64) -> f64 import").unwrap(); }
    }
    for (k, &(l, ln, b, a)) in raw_cases.iter().enumerate() {
        writeln!(ir, "func @v{k}(v128, v128) -> v128 export {{\nblock0(d: v128, s: v128): r = call @__forge_a64_raw_{:08x}_Dnt_v128v128v128(s, d)\n  return r\n}}", enc(l, ln, b, a)).unwrap();
        writeln!(c, "V v{k}(V,V);").unwrap();
    }
    let live_sym = format!("__forge_a64_raw_{:08x}_Dnt_v128v128v128", enc(true, 8, 16, 3));
    writeln!(ir, "func @v_live(v128, v128) -> v128 export {{\nblock0(d: v128, s: v128): r = call @{live_sym}(s, d)\n  t = vbxor.i8x16 r, d\n  u = vbxor.i8x16 t, s\n  return u\n}}\nfunc @v_alias(v128) -> v128 export {{\nblock0(a: v128): r = call @{live_sym}(a, a)\n  return r\n}}").unwrap();
    c += "V v_live(V,V); V v_alias(V);\n";
    for (k, &(l, a)) in sc_raw.iter().enumerate() {
        writeln!(ir, "func @s{k}(i64, i64) -> i64 export {{\nblock0(d: i64, s: i64): fd = bitcast.f64 d\n  fs = bitcast.f64 s\n  r = call @__forge_a64_raw_{:08x}_Dnt_f64f64f64(fs, fd)\n  o = bitcast.i64 r\n  return o\n}}", enc(l, 64, 8, a)).unwrap();
        writeln!(c, "uint64_t s{k}(uint64_t,uint64_t);").unwrap();
    }
    #[cfg(target_arch = "aarch64")]
    let have_sha3 = std::arch::is_aarch64_feature_detected!("sha3");
    #[cfg(not(target_arch = "aarch64"))]
    let have_sha3 = false;
    if have_sha3 {
        for imm in [0u8, 1, 7, 32, 63] {
            writeln!(ir, "decl @__forge_a64_xar_{imm}(v128, v128) -> v128 import\nfunc @xar_{imm}(v128, v128) -> v128 export {{\nblock0(a: v128, b: v128): r = call @__forge_a64_xar_{imm}(a, b)\n  return r\n}}").unwrap();
            writeln!(c, "uint64x2_t xar_{imm}(uint64x2_t,uint64x2_t);").unwrap();
        }
        ir += "func @xar_live(v128, v128) -> v128 export {\nblock0(a: v128, b: v128): r = call @__forge_a64_xar_63(a, b)\n  t = vbxor.i64x2 r, a\n  u = vbxor.i64x2 t, b\n  return u\n}\nfunc @xar_alias(v128) -> v128 export {\nblock0(a: v128): r = call @__forge_a64_xar_7(a, a)\n  return r\n}\n";
        c += "uint64x2_t xar_live(uint64x2_t,uint64x2_t), xar_alias(uint64x2_t);\n";
    }
    writeln!(c, "static const uint8_t IN[{}][48]={{", ins.len()).unwrap();
    for t in &ins { writeln!(c, "  {{{}}},", t.iter().flat_map(|x| x.to_le_bytes()).map(|b| b.to_string()).collect::<Vec<_>>().join(",")).unwrap(); }
    c += r#"};
static int same(V x,V y,int fl){uint8_t p[16],q[16];vst1q_u8(p,x);vst1q_u8(q,y);if(!memcmp(p,q,16))return 1;if(fl==4){for(int i=0;i<16;i+=4){float u,v;memcpy(&u,p+i,4);memcpy(&v,q+i,4);if(memcmp(p+i,q+i,4)&&!(isnan(u)&&isnan(v)))return 0;}return 1;}if(fl==8){for(int i=0;i<16;i+=8){double u,v;memcpy(&u,p+i,8);memcpy(&v,q+i,8);if(memcmp(p+i,q+i,8)&&!(isnan(u)&&isnan(v)))return 0;}return 1;}return 0;}
static uint64_t r_sli(uint64_t d,uint64_t s,int w,int n){uint64_t m=w==64?~0ull:(1ull<<w)-1,k=n?((1ull<<n)-1):0;return ((d&k)|((s<<n)&m))&m;}
static uint64_t r_sri(uint64_t d,uint64_t s,int w,int n){uint64_t m=w==64?~0ull:(1ull<<w)-1;if(n==w)return d&m;return ((d&(~((1ull<<(w-n))-1)&m))|((s&m)>>n))&m;}
static void r_vec(uint8_t o[16],const uint8_t d[16],const uint8_t s[16],int l,int w,int b,int n){memset(o,0,16);for(int f=0;f<b;f+=w/8){uint64_t x=0,y=0;memcpy(&x,d+f,w/8);memcpy(&y,s+f,w/8);uint64_t r=l?r_sli(x,y,w,n):r_sri(x,y,w,n);memcpy(o+f,&r,w/8);}}
static uint64_t ror64(uint64_t x,unsigned n){return n?(x>>n)|(x<<(64-n)):x;}
int main(void){
  int bad=0;
  for(int i=0;i<(int)(sizeof IN/sizeof IN[0]);i++){
    V a=vld1q_u8(IN[i]),b=vld1q_u8(IN[i]+16); float32x4_t fa=vreinterpretq_f32_u8(a),fb=vreinterpretq_f32_u8(b); float64x2_t da=vreinterpretq_f64_u8(a),db=vreinterpretq_f64_u8(b); (void)fa;(void)fb;(void)da;(void)db;
"#;
    for (k, &(_, expr, fl)) in cases.iter().enumerate() { writeln!(c, "    if(!same(n{k}(a,b),{expr},{fl}))bad++;").unwrap(); }
    c += "  }\n  static const uint8_t A[3][16]={{0xa5,0x5a,0xff,0,0x81,0x7e,0x13,0xec,0xde,0xad,0xbe,0xef,1,0x80,0xfe,0x7f},{0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xaa,0x55,0xcc,0x33,0xf0,0x0f,0x99,0x66},{0,0,0,0,0,0,0,0,0x12,0x34,0x56,0x78,0x9a,0xbc,0xde,0xf0}}, B[3][16]={{0x3c,0xc3,0x96,0x69,0xff,0,0x80,1,0xfe,0x7f,0x55,0xaa,0xca,0xfe,0xba,0xbe},{0x12,0x34,0x56,0x78,0x9a,0xbc,0xde,0xf0,0x0f,0xf0,0x33,0xcc,0x55,0xaa,1,0x80},{0xff,0xfe,0xfd,0xfc,0xfb,0xfa,0xf9,0xf8,7,6,5,4,3,2,1,0}};\n  for(int i=0;i<3;i++){V va=vld1q_u8(A[i]),vb=vld1q_u8(B[i]);uint8_t g[16],w[16];uint64_t da,sb;memcpy(&da,A[i],8);memcpy(&sb,B[i],8);\n";
    for (k, &(l, ln, b, a)) in raw_cases.iter().enumerate() { writeln!(c, "    vst1q_u8(g,v{k}(va,vb));r_vec(w,A[i],B[i],{},{ln},{b},{a});if(memcmp(g,w,{b}))bad++;", i32::from(l)).unwrap(); }
    c += "    vst1q_u8(g,v_live(va,vb));r_vec(w,A[i],B[i],1,8,16,3);for(int j=0;j<16;j++)w[j]^=A[i][j]^B[i][j];if(memcmp(g,w,16))bad++;\n    vst1q_u8(g,v_alias(va));r_vec(w,A[i],A[i],1,8,16,3);if(memcmp(g,w,16))bad++;\n";
    for (k, &(l, a)) in sc_raw.iter().enumerate() { writeln!(c, "    if(s{k}(da,sb)!={}(da,sb,64,{a}))bad++;", if l { "r_sli" } else { "r_sri" }).unwrap(); }
    c += "  }\n";
    if have_sha3 {
        c += "  static const uint64_t XA[3][2]={{0x0123456789abcdefULL,0xfedcba9876543210ULL},{0x8000000000000001ULL,0},{~0ULL,0xdeadbeefcafebabeULL}}, XB[3][2]={{0x5555555555555555ULL,0xaaaaaaaaaaaaaaaaULL},{1,0x8000000000000000ULL},{0x13579bdf2468ace0ULL,0x9e3779b97f4a7c15ULL}};\n  for(int i=0;i<3;i++){uint64x2_t va=vld1q_u64(XA[i]),vb=vld1q_u64(XB[i]);uint64_t g[2];\n";
        for imm in [0u8, 1, 7, 32, 63] { writeln!(c, "    vst1q_u64(g,xar_{imm}(va,vb));if(g[0]!=ror64(XA[i][0]^XB[i][0],{imm})||g[1]!=ror64(XA[i][1]^XB[i][1],{imm}))bad++;").unwrap(); }
        c += "    vst1q_u64(g,xar_live(va,vb));if(g[0]!=(ror64(XA[i][0]^XB[i][0],63)^XA[i][0]^XB[i][0])||g[1]!=(ror64(XA[i][1]^XB[i][1],63)^XA[i][1]^XB[i][1]))bad++;\n    vst1q_u64(g,xar_alias(va));if(g[0]||g[1])bad++;\n  }\n";
    }
    c += "  printf(\"%d\\n\", bad);\n}\n";
    common::run_opts("neon_raw_xar", &ir, &c, &[O0, O2], "0\n");
}

#[test]
fn v128_abi_spills_cycles_unaligned_bitcast_and_rejects() {
    // Reject variadic v128 on Windows ARM64, accept on Darwin/AAPCS64.
    if common::aarch64() {
        let m = parse::parse_module("decl @vf(i64, ... v128) import\nfunc @f(v128) export {\nblock0(a: v128): z = iconst.i64 0\n  call @vf(z, a)\n  return\n}\n").unwrap();
        let r = forge::compile_module(m, &forge::CompileOptions { threads: 1, ..common::options() });
        if common::test_triple().contains("-windows-") { assert!(r.unwrap_err().to_string().contains("v128")); } else { r.unwrap(); }
    }
    require_cc!();
    const MANY: &[(&str, &str)] = &[
        ("out","i64"),("v0","v128"),("d0","f64"),("v1","v128"),("v2","v128"),("x0","i64"),("v3","v128"),("v4","v128"),
        ("d1","f64"),("v5","v128"),("v6","v128"),("v7","v128"),("v8","v128"),("d2","f64"),("v9","v128"),("x1","i64"),
        ("v10","v128"),("s0","f32"),("v11","v128"),
    ];
    let dump_off = |n: &str| n.strip_prefix('v').map(|k| 16 * k.parse::<u32>().unwrap()).unwrap_or_else(|| match n { "d0"=>192,"d1"=>200,"d2"=>208,"x0"=>216,"x1"=>224,"s0"=>232,_=>unreachable!() });
    let msig = format!("({})", MANY.iter().map(|(_, t)| *t).collect::<Vec<_>>().join(", "));
    let mparams = MANY.iter().map(|(n, t)| format!("{n}: {t}")).collect::<Vec<_>>().join(", ");
    let mperm = MANY.iter().map(|(n, _)| match *n {
        n if n.starts_with('v') => format!("v{}", 11 - n[1..].parse::<u32>().unwrap()),
        "d0"=>"d1".into(),"d1"=>"d2".into(),"d2"=>"d0".into(),"x0"=>"x1".into(),"x1"=>"x0".into(), n=>n.into(),
    }).collect::<Vec<_>>().join(", ");

    let mut ir = format!("decl @c_dump{msig} -> v128 import\ndecl @c_bump(v128, i64) -> v128 import\ndecl @c_clobber() import\nfunc @ir_dump{msig} -> v128 export {{\nblock0({mparams}):\n");
    for (n, _) in &MANY[1..] { writeln!(ir, "  store {n}, out+{}", dump_off(n)).unwrap(); }
    writeln!(ir, "  return v11\n}}\nfunc @ir_rev{msig} -> v128 export {{\nblock0({mparams}):\n  r = call @c_dump({mperm})\n  return r\n}}").unwrap();
    // 40 vectors + 8 doubles pressure (with & without call) + 34-vector rotating loop.
    const NV: usize = 40; const NF: usize = 8; const NL: usize = 34;
    for (name, call) in [("pressure", false), ("pressure_call", true)] {
        writeln!(ir, "func @{name}(i64, i64) export {{\nblock0(src: i64, dst: i64):").unwrap();
        for k in 0..NV { writeln!(ir, "  v{k} = load.v128 src+{}", 16 * k).unwrap(); }
        for k in 0..NF { writeln!(ir, "  f{k} = load.f64 src+{}", 16 * NV + 8 * k).unwrap(); }
        if call { ir += "  call @c_clobber()\n"; }
        for k in 0..NV { writeln!(ir, "  store v{k}, dst+{}", 16 * (NV - 1 - k)).unwrap(); }
        for k in 0..NF { writeln!(ir, "  store f{k}, dst+{}", 16 * NV + 8 * (NF - 1 - k)).unwrap(); }
        ir += "  return\n}\n";
    }
    ir += "func @rot_loop(i64, i64, i64) export {\nblock0(src: i64, dst: i64, n: i64):\n";
    for k in 0..NL { writeln!(ir, "  a{k} = load.v128 src+{}", 16 * k).unwrap(); }
    let list = |p: &str, r: usize| (0..NL).map(|k| format!("{p}{}", (k + r) % NL)).collect::<Vec<_>>().join(", ");
    writeln!(ir, "  fz = fconst.f64 0x0\n  z = iconst.i64 0\n  jump block1(z, fz, {})\nblock1(i: i64, h: f64, {}):\n  cc = icmp ult i, n\n  brif cc, block2, block3\nblock2:\n  one = iconst.i64 1\n  i2 = iadd i, one\n  fo = fconst.f64 0x3ff0000000000000\n  h2 = fadd h, fo\n  jump block1(i2, h2, {})\nblock3:", list("a", 0), (0..NL).map(|k| format!("b{k}: v128")).collect::<Vec<_>>().join(", "), list("b", 1)).unwrap();
    for k in 0..NL { writeln!(ir, "  store b{k}, dst+{}", 16 * k).unwrap(); }
    writeln!(ir, "  store h, dst+{}\n  return\n}}", 16 * NL).unwrap();
    ir += r#"
func @id(v128) -> v128 export { block0(a: v128): return a
}
func @second(v128, v128) -> v128 export { block0(a: v128, b: v128): return b
}
func @swap_store(v128, v128, i64) export { block0(a: v128, b: v128, p: i64): store b, p
  store a, p+16
  return
}
func @call_ind(i64, v128, v128) -> v128 export { sig0 = (v128, v128) -> v128
block0(fp: i64, a: v128, b: v128): r = call_indirect sig0, fp(b, a)
  return r
}
func @multi(v128, f64, v128) -> v128, f64, v128 local { block0(a: v128, d: f64, b: v128): return b, d, a
}
func @use_multi(v128, f64, v128, i64) -> v128 export { block0(a: v128, d: f64, b: v128, out: i64): x, e, y = call @multi(a, d, b)
  store x, out
  store e, out+16
  store y, out+32
  return x
}
func @across(v128, v128, v128, v128, f64, f64, i64, i64) -> v128 export {
block0(a: v128, b: v128, c: v128, d: v128, f: f64, g: f64, n: i64, out: i64): z = iconst.i64 0
  jump block1(z, a, f)
block1(i: i64, acc: v128, h: f64): cc = icmp ult i, n
  brif cc, block2, block3
block2: r = call @c_bump(acc, i)
  r2 = call @c_bump(b, i)
  call @c_clobber()
  sh = iconst.i64 6
  o = ishl i, sh
  p = iadd out, o
  store r, p
  store r2, p+16
  store c, p+32
  store d, p+48
  h2 = fadd h, g
  one = iconst.i64 1
  i2 = iadd i, one
  jump block1(i2, r, h2)
block3: store h, out-16
  store b, out-32
  return acc
}
func @keep_one(v128, i64) -> v128 export { block0(a: v128, n: i64): z = iconst.i64 0
  jump block1(z)
block1(i: i64): cc = icmp ult i, n
  brif cc, block2, block3
block2: call @c_clobber()
  one = iconst.i64 1
  i2 = iadd i, one
  jump block1(i2)
block3: return a
}
func @perm(v128, v128, v128, f64, f64, i64, i64) -> v128 export {
block0(a: v128, b: v128, c: v128, d: f64, e: f64, n: i64, out: i64): z = iconst.i64 0
  jump block1(z, a, b, c, d, e)
block1(i: i64, x: v128, y: v128, w: v128, p: f64, q: f64): cc = icmp ult i, n
  brif cc, block2, block9
block2: one = iconst.i64 1
  t = band i, one
  brif t, block3(y, x, w), block4(w, x, y)
block3(x3: v128, y3: v128, w3: v128): jump block5(x3, y3, w3)
block4(x4: v128, y4: v128, w4: v128): jump block5(x4, y4, w4)
block5(x5: v128, y5: v128, w5: v128): one5 = iconst.i64 1
  i5 = iadd i, one5
  jump block1(i5, x5, y5, w5, q, p)
block9: store y, out
  store w, out+16
  store p, out+32
  store q, out+40
  return x
}
func @copy_offsets(i64, i64) export { block0(src: i64, dst: i64):
  a = load.v128 src+1
  store a, dst+3
  b = load.v128 src+17
  store b, dst+40
  c = load.v128 src+255
  store c, dst+300
  d = load.v128 src+4000
  store d, dst+4097
  e = load.v128 src+70001
  store e, dst+65520
  f = load.v128 src-5
  store f, dst+70000
  g = load.v128 src-256
  store g, dst-256
  return
}
func @scaled_index(i64, i64, i64) -> v128 export { block0(base: i64, i: i64, dst: i64): four = iconst.i64 4
  o = ishl i, four
  p = iadd base, o
  v = load.v128 p
  q = iadd dst, o
  store v, q
  return v
}
func @reg_index(i64, i64) -> v128 export { block0(b: i64, o: i64): p = iadd b, o
  v = load.v128 p
  return v
}
func @sext_index(i64, i32) -> v128 export { block0(b: i64, k: i32): e = sext.i64 k
  p = iadd b, e
  v = load.v128 p
  return v
}
func @via_stack(v128, v128, i64) -> v128 export { ss0 = slot 80 align 16
block0(a: v128, b: v128, k: i64): s = stack_addr ss0
  store b, s
  store b, s+16
  store b, s+32
  store b, s+48
  store b, s+64
  store a, s+3
  store b, s+33
  p = iadd s, k
  v = load.v128 p
  w = load.v128 s+3
  store v, s+48
  store w, s+64
  r = load.v128 s+48
  return r
}
func @to_i128(v128) -> i128 export { block0(a: v128): r = bitcast.i128 a
  return r
}
func @from_i128(i128) -> v128 export { block0(a: i128): r = bitcast.v128 a
  return r
}
func @add_i128(v128, i128) -> v128 export { block0(a: v128, k: i128): x = bitcast.i128 a
  y = iadd x, k
  r = bitcast.v128 y
  return r
}
func @consts(i64) -> v128 export { block0(sel: i64): k1 = iconst.i128 -2
  k2 = iconst.i128 5
  z = iconst.i64 0
  c = icmp ne sel, z
  k = select c, k1, k2
  r = bitcast.v128 k
  return r
}
func @const_small() -> v128 export { block0: k = iconst.i128 1234567
  r = bitcast.v128 k
  return r
}
func @lo_only(v128) -> i64 export { block0(a: v128): x = bitcast.i128 a
  t = trunc.i64 x
  return t
}
func @hi_only(v128) -> i64 export { block0(a: v128): x = bitcast.i128 a
  s = iconst.i128 64
  h = ushr x, s
  t = trunc.i64 h
  return t
}
func @mem_roundtrip(i64) -> i128 export { block0(p: i64): v = load.v128 p+1
  x = bitcast.i128 v
  one = iconst.i128 1
  y = ishl x, one
  w = bitcast.v128 y
  store w, p+21
  return y
}
func @loop_mix(v128, i64) -> v128 export { block0(a: v128, n: i64): z = iconst.i64 0
  jump block1(z, a)
block1(i: i64, v: v128): cc = icmp ult i, n
  brif cc, block2, block3
block2: x = bitcast.i128 v
  k1 = iconst.i128 1
  s64 = iconst.i128 64
  kh = ishl k1, s64
  k3 = iconst.i128 3
  k = bor kh, k3
  y = iadd x, k
  w = bitcast.v128 y
  r = call @c_bump(w, i)
  one = iconst.i64 1
  i2 = iadd i, one
  jump block1(i2, r)
block3: return v
}
"#;
    let cty = |t: &str| match t { "i64"=>"int64_t","f64"=>"double","f32"=>"float","v128"=>"V",_=>unreachable!() };
    let cparams = MANY.iter().map(|(n, t)| if *n == "out" { "uint8_t *out".into() } else { format!("{} {n}", cty(t)) }).collect::<Vec<_>>().join(", ");
    let ctys = MANY.iter().map(|(n, t)| if *n == "out" { "uint8_t *" } else { cty(t) }).collect::<Vec<_>>().join(", ");
    let mcall = |f: &str, out: &str| format!("{f}({})", MANY.iter().map(|(n, _)| match *n {
        "out"=>out.into(), n if n.starts_with('v')=>format!("v[{}]", &n[1..]),
        "d0"=>"1.5".into(),"d1"=>"-2.25".into(),"d2"=>"1e300".into(),"x0"=>"-77".into(),"x1"=>"0x123456789abcdefLL".into(),"s0"=>"3.5f".into(), _=>unreachable!()
    }).collect::<Vec<_>>().join(","));
    let mut c = String::from(r#"
#include <arm_neon.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef uint8x16_t V; typedef unsigned __int128 U128;
static int fails;
static V mk(int s){uint8_t b[16];for(int k=0;k<16;k++)b[k]=(uint8_t)(s*37+k*11+1);return vld1q_u8(b);}
static V ld(const uint8_t *p){V v;memcpy(&v,p,16);return v;}
static U128 u128(V v){U128 x;memcpy(&x,&v,16);return x;} static V v128(U128 x){V v;memcpy(&v,&x,16);return v;}
static void chk(V g,V w){if(memcmp(&g,&w,16))fails++;}
static void chkm(const void *g,const void *w,size_t n){if(memcmp(g,w,n))fails++;}
#define CLOBBER_ALL_V() asm volatile( \
  "movi v0.16b,#0xa5\n movi v1.16b,#0xa5\n movi v2.16b,#0xa5\n movi v3.16b,#0xa5\n movi v4.16b,#0xa5\n movi v5.16b,#0xa5\n movi v6.16b,#0xa5\n movi v7.16b,#0xa5\n" \
  "movi v8.16b,#0xa5\n movi v9.16b,#0xa5\n movi v10.16b,#0xa5\n movi v11.16b,#0xa5\n movi v12.16b,#0xa5\n movi v13.16b,#0xa5\n movi v14.16b,#0xa5\n movi v15.16b,#0xa5\n" \
  "movi v16.16b,#0xa5\n movi v17.16b,#0xa5\n movi v18.16b,#0xa5\n movi v19.16b,#0xa5\n movi v20.16b,#0xa5\n movi v21.16b,#0xa5\n movi v22.16b,#0xa5\n movi v23.16b,#0xa5\n" \
  "movi v24.16b,#0xa5\n movi v25.16b,#0xa5\n movi v26.16b,#0xa5\n movi v27.16b,#0xa5\n movi v28.16b,#0xa5\n movi v29.16b,#0xa5\n movi v30.16b,#0xa5\n movi v31.16b,#0xa5\n" \
  ::: "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15","v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31","memory")
__attribute__((noinline)) V c_bump(V a,int64_t i){CLOBBER_ALL_V();return vaddq_u8(a,vdupq_n_u8((uint8_t)i));}
__attribute__((noinline)) void c_clobber(void){CLOBBER_ALL_V();}
static V c_sub(V a,V b){return vsubq_u8(a,b);}
V id(V),second(V,V),call_ind(void*,V,V),use_multi(V,double,V,void*),across(V,V,V,V,double,double,int64_t,void*),keep_one(V,int64_t),perm(V,V,V,double,double,int64_t,void*),scaled_index(void*,int64_t,void*),reg_index(void*,int64_t),sext_index(void*,int32_t),via_stack(V,V,int64_t),from_i128(U128),add_i128(V,U128),consts(int64_t),const_small(void),loop_mix(V,int64_t);
void swap_store(V,V,void*),pressure(void*,void*),pressure_call(void*,void*),rot_loop(void*,void*,int64_t),copy_offsets(void*,void*);
U128 to_i128(V),mem_roundtrip(void*); int64_t lo_only(V),hi_only(V);
"#);
    writeln!(c, "V ir_dump({ctys}), ir_rev({ctys});\nV c_dump({cparams}){{").unwrap();
    for (n, t) in &MANY[1..] { writeln!(c, "  memcpy(out+{},{},sizeof({}));", dump_off(n), format!("&{n}"), cty(t)).unwrap(); }
    write!(
        c,
        "  return veorq_u8(v11,v0);\n}}\nint main(void){{\n  V a=mk(1),b=mk(2),vc=mk(3),vd=mk(4),v[12]; for(int k=0;k<12;k++)v[k]=mk(k+3);\n\
         uint8_t buf[48]; chk(id(a),a); chk(second(a,b),b); swap_store(a,b,buf); chkm(buf,&b,16); chkm(buf+16,&a,16);\n\
         chk(call_ind((void*)c_sub,a,b),vsubq_u8(b,a)); double d; chk(use_multi(a,2.5,b,buf),b); memcpy(&d,buf+16,8); chkm(buf,&b,16); chkm(buf+32,&a,16); if(d!=2.5)fails++;\n\
         uint8_t w1[240]={{0}},g1[240]={{0}},w2[240]={{0}},g2[240]={{0}}; (void){}; chk({},v[11]); chkm(g1,w1,236);\n\
         for(int k=0;k<12;k++)memcpy(w2+16*k,&v[11-k],16); double ds[3]={{-2.25,1e300,1.5}}; int64_t xs[2]={{0x123456789abcdefLL,-77}}; float sf=3.5f;\n\
         memcpy(w2+192,ds,24); memcpy(w2+216,xs,16); memcpy(w2+232,&sf,4); chk({},veorq_u8(v[0],v[11])); chkm(g2,w2,236);\n\
         static uint8_t abuf[32+64*9]; uint8_t *aout=abuf+32; V ar=across(a,b,vc,vd,0.5,1.25,9,aout), acc=a;\n\
         for(int i=0;i<9;i++){{acc=vaddq_u8(acc,vdupq_n_u8((uint8_t)i));chk(ld(aout+64*i),acc);chk(ld(aout+64*i+16),vaddq_u8(b,vdupq_n_u8((uint8_t)i)));chk(ld(aout+64*i+32),vc);chk(ld(aout+64*i+48),vd);}}\n\
         double ah; memcpy(&ah,aout-16,8); chk(ar,acc); if(ah!=0.5+9*1.25)fails++; chk(ld(aout-32),b); chk(keep_one(mk(9),3),mk(9)); chk(keep_one(mk(10),0),mk(10));\n\
         static uint8_t ps[16*{NV}+8*{NF}],pd[16*{NV}+8*{NF}],pw[16*{NV}+8*{NF}]; for(int k=0;k<(int)sizeof ps;k++)ps[k]=(uint8_t)(k*7+3);\n\
         for(int k=0;k<{NV};k++)memcpy(pw+16*({NV}-1-k),ps+16*k,16); for(int k=0;k<{NF};k++)memcpy(pw+16*{NV}+8*({NF}-1-k),ps+16*{NV}+8*k,8);\n\
         memset(pd,0,sizeof pd); pressure(ps,pd); chkm(pd,pw,sizeof pd); memset(pd,0,sizeof pd); pressure_call(ps,pd); chkm(pd,pw,sizeof pd);\n\
         for(int n=0;n<40;n+=7){{static uint8_t lo[16*{NL}+8],lw[16*{NL}+8];for(int k=0;k<{NL};k++)memcpy(lw+16*k,ps+16*((k+n)%{NL}),16);double h=n;memcpy(lw+16*{NL},&h,8);memset(lo,0,sizeof lo);rot_loop(ps,lo,n);chkm(lo,lw,sizeof lo);}}\n\
         for(int n=0;n<12;n++){{V x=mk(1),y=mk(2),w=mk(3),t;double p=1.5,q=-7.0,s;for(int i=0;i<n;i++){{if(i&1){{t=x;x=y;y=t;}}else{{t=x;x=w;w=y;y=t;}}s=p;p=q;q=s;}}uint8_t po[48];chk(perm(mk(1),mk(2),mk(3),1.5,-7.0,n,po),x);chk(ld(po),y);chk(ld(po+16),w);double gp,gq;memcpy(&gp,po+32,8);memcpy(&gq,po+40,8);if(gp!=p||gq!=q)fails++;}}\n\
         uint8_t *sb=malloc(80000),*db=calloc(1,80000),*wb=calloc(1,80000); for(int k=0;k<80000;k++)sb[k]=(uint8_t)(k*13+(k>>8));\n\
         static const int so[]={{1,17,255,4000,70001,-5,-256}}, df[]={{3,40,300,4097,65520,70000,-256}}; for(int k=0;k<7;k++)memcpy(wb+512+df[k],sb+512+so[k],16);\n\
         copy_offsets(sb+512,db+512); chkm(db,wb,80000); memset(db,0,80000);\n\
         for(int i=0;i<5;i++){{V v0=scaled_index(sb+512,i,db+512);chk(v0,ld(sb+512+16*i));chk(ld(db+512+16*i),v0);chk(reg_index(sb+512,3*i+1),ld(sb+512+3*i+1));chk(sext_index(sb+512,-7*i-1),ld(sb+512-7*i-1));}}\n\
         V sa=mk(5),sb2=mk(6); uint8_t sl[80]; for(int k=0;k<80;k+=16)memcpy(sl+k,&sb2,16); memcpy(sl+3,&sa,16); memcpy(sl+33,&sb2,16);\n\
         for(int k=3;k<=33;k+=5)chk(via_stack(sa,sb2,k),ld(sl+k)); free(sb); free(db); free(wb);\n\
         for(int i=0;i<6;i++){{V va=mk(i*5+1);U128 x=u128(va),k=((U128)0xfedcba9876543210ULL<<64)|(~0ULL-i);if(to_i128(va)!=x||lo_only(va)!=(int64_t)(uint64_t)x||hi_only(va)!=(int64_t)(uint64_t)(x>>64))fails++;chk(from_i128(x*3+1),v128(x*3+1));chk(add_i128(va,k),v128(x+k));}}\n\
         chk(consts(1),v128((U128)-2)); chk(consts(0),v128(5)); chk(const_small(),v128(1234567));\n\
         uint8_t mb[48]; for(int k=0;k<48;k++)mb[k]=(uint8_t)(k*29+5); U128 mi,ms; memcpy(&mi,mb+1,16); if(mem_roundtrip(mb)!=(mi<<1))fails++; memcpy(&ms,mb+21,16); if(ms!=(mi<<1))fails++;\n\
         V lv=mk(7); for(int i=0;i<5;i++)lv=vaddq_u8(v128(u128(lv)+(((U128)1<<64)|3)),vdupq_n_u8((uint8_t)i)); chk(loop_mix(mk(7),5),lv);\n\
         printf(\"%d\\n\",fails);\n}}\n",
        mcall("c_dump", "w1"), mcall("ir_dump", "g1"), mcall("ir_rev", "g2")
    ).unwrap();
    common::run_opts("v128_all", &common::win64::c_fixture(&ir), &c, &[O0, O2], "0\n");
}

fn lower_a64(src: &str, name: &str, target: &str, platform: Platform, level: forge::OptLevel) -> Vec<MInst> {
    let mut m = parse::parse_module(src).unwrap();
    optimize_module_hooked_for_target(&mut m, level, None, target, InlinePolicy::Default);
    verify::verify_module(&m).unwrap();
    let f = m.body(m.decls.func_by_name(name).unwrap()).unwrap();
    let mut c = LowerCtx::default();
    Lower { f, decls: &m.decls, c: &mut c, platform, lse: true, crc: true, dotprod: false, fp16: true, x18: false, cur_block: 0 }.run().unwrap();
    c.insts
}

#[test]
fn aarch64_structured_ld3_st3_ld4_and_f32x4_pairwise() {
    let targets = [("aarch64-unknown-linux-gnu", Platform::Linux), ("aarch64-apple-darwin", Platform::Darwin), ("aarch64-pc-windows-msvc", Platform::Windows)];
    let cnt3 = |insts: &[MInst], op: VecOp3| insts.iter().filter(|i| matches!(i, MInst::VecRRR { op: o, .. } if *o == op)).count();
    let shufs = |insts: &[MInst]| insts.iter().filter(|i| matches!(i, MInst::VecTbl2{..}|MInst::VecExt{..}|MInst::VecInsElem{..}|MInst::VecRR{..}|MInst::VecRRR{op:VecOp3::Tbl|VecOp3::Zip1|VecOp3::Zip2|VecOp3::Uzp1|VecOp3::Uzp2|VecOp3::Trn1|VecOp3::Trn2,..})).count();

    // 1. Triple split/merge byte loops -> ld3/st3 with zero shuffles.
    let split_rgb = "func @kernel(i64, i64, i64, i64, i64) export {\n  noalias_args 0 1 2 3\nblock0(src: i64, r: i64, g: i64, b: i64, n: i64):\n  z = iconst.i64 0\n  one = iconst.i64 1\n  three = iconst.i64 3\n  sn = nonnull.i64 src\n  rn = nonnull.i64 r\n  gn = nonnull.i64 g\n  bn = nonnull.i64 b\n  jump block1(z)\nblock1(i: i64): go = icmp ult i, n\n  brif go, block2, block3\nblock2: next = iadd i, one\n  i3 = imul i, three\n  sp = iadd sn, i3\n  rp = iadd rn, i\n  gp = iadd gn, i\n  bp = iadd bn, i\n  v0 = load.i8 notrap aligned sp\n  v1 = load.i8 notrap aligned sp+1\n  v2 = load.i8 notrap aligned sp+2\n  store notrap aligned v0, rp\n  store notrap aligned v1, gp\n  store notrap aligned v2, bp\n  jump block1(next)\nblock3: return\n}\n";
    let merge_rgb = "func @kernel(i64, i64, i64, i64, i64) export {\n  noalias_args 0 1 2 3\nblock0(r: i64, g: i64, b: i64, dst: i64, n: i64):\n  z = iconst.i64 0\n  one = iconst.i64 1\n  three = iconst.i64 3\n  rn = nonnull.i64 r\n  gn = nonnull.i64 g\n  bn = nonnull.i64 b\n  dn = nonnull.i64 dst\n  jump block1(z)\nblock1(i: i64): go = icmp ult i, n\n  brif go, block2, block3\nblock2: next = iadd i, one\n  i3 = imul i, three\n  dp = iadd dn, i3\n  rp = iadd rn, i\n  gp = iadd gn, i\n  bp = iadd bn, i\n  v0 = load.i8 notrap aligned rp\n  v1 = load.i8 notrap aligned gp\n  v2 = load.i8 notrap aligned bp\n  store notrap aligned v0, dp\n  store notrap aligned v1, dp+1\n  store notrap aligned v2, dp+2\n  jump block1(next)\nblock3: return\n}\n";
    for (src, word) in [(split_rgb, 0x4c40_4000u32), (merge_rgb, 0x4c00_4000u32)] {
        for &(t, p) in &targets[..2] {
            for lvl in [O2, O3] {
                let insts = lower_a64(src, "kernel", t, p, lvl);
                let ld: Vec<u32> = insts.iter().filter_map(|i| match *i { MInst::VecLdSt { word, first: 28, .. } => Some(word), _ => None }).collect();
                assert_eq!((ld, shufs(&insts)), (vec![word], 0), "{t} {lvl:?}");
            }
        }
    }

    // 2. f32x3 -> ld3.4s; other record shapes keep shuffles; f32x4 pairwise consumers vs generic shuffles.
    let map3 = "func @map3(i64, i64, i64, i64) export {\nblock0(dst: i64, src: i64, n: i64, d: i64):\n  z = iconst.i64 0\n  one = iconst.i64 1\n  twelve = iconst.i64 12\n  four = iconst.i64 4\n  jump block1(z)\nblock1(i: i64): go = icmp ult i, n\n  brif go, block2, block3\nblock2: off = imul i, twelve\n  p = iadd src, off\n  f0 = load.f32 notrap aligned p\n  f1 = load.f32 notrap aligned p+4\n  f2 = load.f32 notrap aligned p+8\n  a = fmul f0, f1\n  r = fadd a, f2\n  doff = imul i, four\n  q = iadd dst, doff\n  store notrap aligned r, q\n  ni = iadd i, one\n  jump block1(ni)\nblock3: return\n}\n";
    let ld3 = |insts: &[MInst]| insts.iter().filter(|i| matches!(i, MInst::VecLdSt { word: 0x4c40_4800, .. })).count();
    let ld4 = |insts: &[MInst]| insts.iter().filter(|i| matches!(i, MInst::VecLdSt { word: 0x4c40_0800, .. })).count();
    let q_loads = |insts: &[MInst]| insts.iter().map(|i| match i { MInst::Load { op: LoadOp::Q128, .. } => 1, MInst::LoadPair { op: LoadOp::Q128, .. } => 2, _ => 0 }).sum::<usize>();
    for &(t, p) in &targets {
        for lvl in [O2, O3] {
            for src in [map3, &map3.replace("block0(", "  noalias_args 0 1\nblock0(")] {
                let insts = lower_a64(src, "map3", t, p, lvl);
                assert!(ld3(&insts) >= 1 && shufs(&insts) == 0, "{t} {lvl:?}");
            }
        }
    }
    for src in [
        map3.replace("fmul f0, f1", "fmul f0, f0").replace("fadd a, f2", "fadd a, f0"),
        map3.replace("iconst.i64 12", "iconst.i64 16"),
        map3.replace("f32", "f64").replace("i64 12", "i64 24").replace("i64 4", "i64 8").replace("p+8", "p+16").replace("p+4", "p+8"),
    ] {
        let insts = lower_a64(&src, "map3", "aarch64-apple-darwin", Platform::Darwin, O3);
        assert!(ld3(&insts) == 0 && shufs(&insts) > 0 && insts.iter().any(|i| matches!(i, MInst::Load { op: LoadOp::Q128, .. } | MInst::LoadPair { op: LoadOp::Q128, .. })));
    }
    let map4 = |n: &str, ty: &str, body: &str| format!("func @{n}(i64, i64, i64, i64) export {{\nblock0(dst: i64, src: i64, n: i64, d: i64):\n  z = iconst.i64 0\n  one = iconst.i64 1\n  sixteen = iconst.i64 16\n  four = iconst.i64 4\n  jump block1(z)\nblock1(i: i64): go = icmp ult i, n\n  brif go, block2, block3\nblock2: off = imul i, sixteen\n  p = iadd src, off\n  f0 = load.{ty} notrap aligned p\n  f1 = load.{ty} notrap aligned p+4\n  f2 = load.{ty} notrap aligned p+8\n  f3 = load.{ty} notrap aligned p+12\n{body}\n  doff = imul i, four\n  q = iadd dst, doff\n  store notrap aligned r, q\n  ni = iadd i, one\n  jump block1(ni)\nblock3: return\n}}\n");
    let split4 = "func @split(i64, i64, i64, i64, i64, i64) export {\n  noalias_args 0 1 2 3 4\nblock0(dx: i64, dy: i64, dz: i64, dw: i64, src: i64, n: i64):\n  z = iconst.i64 0\n  one = iconst.i64 1\n  sixteen = iconst.i64 16\n  four = iconst.i64 4\n  jump block1(z)\nblock1(i: i64): go = icmp ult i, n\n  brif go, block2, block3\nblock2: off = imul i, sixteen\n  p = iadd src, off\n  f0 = load.f32 notrap aligned p\n  f1 = load.f32 notrap aligned p+4\n  f2 = load.f32 notrap aligned p+8\n  f3 = load.f32 notrap aligned p+12\n  doff = imul i, four\n  qx = iadd dx, doff\n  qy = iadd dy, doff\n  qz = iadd dz, doff\n  qw = iadd dw, doff\n  store notrap aligned f0, qx\n  store notrap aligned f1, qy\n  store notrap aligned f2, qz\n  store notrap aligned f3, qw\n  ni = iadd i, one\n  jump block1(ni)\nblock3: return\n}\n";
    let k4 = [
        map4("fmap","f32","  a = fmul f0, f1\n  b = fmul f2, f3\n  r = fadd a, b"),
        map4("fsub","f32","  a = fmul f0, f1\n  b = fmul f2, f3\n  r = fsub a, b"),
        map4("fsum","f32","  a = fadd f0, f1\n  b = fadd a, f2\n  r = fadd b, f3"),
        map4("fpairs","f32","  a = fadd f0, f1\n  b = fadd f2, f3\n  r = fadd a, b"),
        map4("fprod","f32","  a = fmul f0, f1\n  b = fmul a, f2\n  r = fmul b, f3"),
        map4("umap","i32","  a = imul f0, f1\n  b = imul f2, f3\n  r = iadd a, b"),
        map4("usum","i32","  a = iadd f0, f1\n  b = iadd a, f2\n  r = iadd b, f3"),
        split4.into(),
    ].concat();
    for &(t, p) in &targets {
        for lvl in [O2, O3] {
            for (k, want) in [("fmap",(4,1)),("fsub",(6,0)),("fsum",(6,1)),("fpairs",(0,3)),("umap",(4,1)),("usum",(0,3))] {
                let insts = lower_a64(&k4, k, t, p, lvl);
                let g = q_loads(&insts) / 4;
                assert!(ld4(&insts) == 0 && cnt3(&insts, VecOp3::Zip1) + cnt3(&insts, VecOp3::Zip2) == 0 && g >= 1, "{k} {t} {lvl:?}");
                assert_eq!((cnt3(&insts, VecOp3::Uzp1) + cnt3(&insts, VecOp3::Uzp2), cnt3(&insts, VecOp3::Faddp) + cnt3(&insts, VecOp3::Addp)), (want.0 * g, want.1 * g), "{k} {t} {lvl:?}");
            }
            for k in ["split", "fprod"] {
                let insts = lower_a64(&k4, k, t, p, lvl);
                assert!(ld4(&insts) == 0 && cnt3(&insts, VecOp3::Zip1) + cnt3(&insts, VecOp3::Zip2) >= 8, "{k} {t} {lvl:?}");
            }
        }
    }
    // 3. -Os explicit shuffle loops -> ld4.4s; speed mode keeps plain loads.
    let lanes = |l: [u8; 4]| (0..16).map(|b| (4 * l[b / 4] + (b % 4) as u8).to_string()).collect::<Vec<_>>().join(",");
    let mut flds = String::new();
    for k in 0..4 { writeln!(flds, "  l{k} = load.v128 notrap p+{}", 16 * k).unwrap(); }
    for (j, pk) in [[0,4,1,5],[2,6,3,7]].into_iter().enumerate() { writeln!(flds, "  lo{j} = shuffle l0, l1, [{}]\n  hi{j} = shuffle l2, l3, [{}]", lanes(pk), lanes(pk)).unwrap(); }
    for k in 0..4 { writeln!(flds, "  o{k} = shuffle lo{}, hi{}, [{}]", k / 2, k / 2, lanes(if k % 2 == 0 { [0,1,4,5] } else { [2,3,6,7] })).unwrap(); }
    let os_fn = |n: &str, ps: &str, args: &str, body: &str| format!("func @{n}({ps}i64, i64) export {{\n  opt_size s\nblock0({args}src: i64, n: i64):\n  z = iconst.i64 0\n  one = iconst.i64 1\n  c64 = iconst.i64 64\n  c16 = iconst.i64 16\n  jump block1(z)\nblock1(i: i64): go = icmp ult i, n\n  brif go, block2, block3\nblock2: off = imul i, c64\n  p = iadd src, off\n{flds}  doff = imul i, c16\n{body}  ni = iadd i, one\n  jump block1(ni)\nblock3: return\n}}\n");
    let os_src = os_fn("os_split", "i64,i64,i64,i64,", "dx:i64,dy:i64,dz:i64,dw:i64,", &(0..4).map(|k| format!("  q{k} = iadd {}, doff\n  store notrap o{k}, q{k}\n", ["dx","dy","dz","dw"][k])).collect::<String>())
        + &os_fn("os_fmap", "i64,", "dst:i64,", "  a = vfmul.f32x4 o0, o1\n  b = vfmul.f32x4 o2, o3\n  r = vfadd.f32x4 a, b\n  q = iadd dst, doff\n  store notrap r, q\n");
    for &(t, p) in &targets {
        for n in ["os_split", "os_fmap"] {
            let insts = lower_a64(&os_src, n, t, p, O2);
            assert!(ld4(&insts) == 1 && cnt3(&insts, VecOp3::Zip1) + cnt3(&insts, VecOp3::Zip2) + cnt3(&insts, VecOp3::Uzp1) == 0, "{n} {t}");
            assert_eq!(ld4(&lower_a64(&os_src.replace("  opt_size s\n", ""), n, t, p, O2)), 0, "{n} {t}");
        }
    }

    // 4. Native AArch64 Unix guard-page/tail/overlap execution for f32x3 and f32x4.
    require_cc!();
    if !(common::native() && common::aarch64() && cfg!(unix)) { return; }
    let drv = r#"
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif
typedef void (*kfn)(void*,const void*,long long,long long);
void map3(void*,const void*,long long,long long), fmap(void*,const void*,long long,long long), fsub(void*,const void*,long long,long long), fsum(void*,const void*,long long,long long), fpairs(void*,const void*,long long,long long), fprod(void*,const void*,long long,long long), umap(void*,const void*,long long,long long), usum(void*,const void*,long long,long long);
void split(float*,float*,float*,float*,const float*,long long), os_split(float*,float*,float*,float*,const float*,long long), os_fmap(void*,const void*,long long);
static float fl(uint32_t u){float f;memcpy(&f,&u,4);return f;} static uint32_t bits(float f){uint32_t u;memcpy(&u,&f,4);return u;}
#ifdef __aarch64__
static float mul(float a,float b){float r;__asm__("fmul %s0,%s1,%s2":"=w"(r):"w"(a),"w"(b));return r;}
static float add(float a,float b){float r;__asm__("fadd %s0,%s1,%s2":"=w"(r):"w"(a),"w"(b));return r;}
static float sub(float a,float b){float r;__asm__("fsub %s0,%s1,%s2":"=w"(r):"w"(a),"w"(b));return r;}
#else
static float mul(float a,float b){volatile float r=a*b;return r;} static float add(float a,float b){volatile float r=a+b;return r;} static float sub(float a,float b){volatile float r=a-b;return r;}
#endif
static uint32_t r_map3(const uint32_t *s){return bits(add(mul(fl(s[0]),fl(s[1])),fl(s[2])));}
static uint32_t r_fmap(const uint32_t *s){return bits(add(mul(fl(s[0]),fl(s[1])),mul(fl(s[2]),fl(s[3]))));}
static uint32_t r_fsub(const uint32_t *s){return bits(sub(mul(fl(s[0]),fl(s[1])),mul(fl(s[2]),fl(s[3]))));}
static uint32_t r_fsum(const uint32_t *s){return bits(add(add(add(fl(s[0]),fl(s[1])),fl(s[2])),fl(s[3])));}
static uint32_t r_fpairs(const uint32_t *s){return bits(add(add(fl(s[0]),fl(s[1])),add(fl(s[2]),fl(s[3]))));}
static uint32_t r_fprod(const uint32_t *s){return bits(mul(mul(mul(fl(s[0]),fl(s[1])),fl(s[2])),fl(s[3])));}
static uint32_t r_umap(const uint32_t *s){return s[0]*s[1]+s[2]*s[3];} static uint32_t r_usum(const uint32_t *s){return s[0]+s[1]+s[2]+s[3];}
static const struct{kfn k;uint32_t(*r)(const uint32_t*);int fp,stride;} K[]={{map3,r_map3,1,3},{fmap,r_fmap,1,4},{fsub,r_fsub,1,4},{fsum,r_fsum,1,4},{fpairs,r_fpairs,1,4},{fprod,r_fprod,1,4},{umap,r_umap,0,4},{usum,r_usum,0,4}};
static const uint32_t SP[]={0,0x80000000,1,0x80000001,0x7fffff,0x807fffff,0x800000,0x80800000,0x7f7fffff,0xff7fffff,0x7f800000,0xff800000,0x7fc00000,0xffc00000,0x7fc12345,0xffd54321,0x7f800001,0xff812345,0x7fbfffff,0x3f800000,0xbf800000,0x3fc00000,0x40490fdb,0x4b800000,0x33800000,0x5f000000,0x1f000000,0x3effffff,0x3f000001,0x4f7fffff};
static uint64_t seed=0x9e3779b97f4a7c15ull;
static uint32_t nx(void){seed^=seed<<13;seed^=seed>>7;seed^=seed<<17;return (uint32_t)(seed>>11);}
static uint32_t val(int fp){uint32_t r=nx();if(!fp)return (r&3)?nx():SP[nx()%30]^(r&4?~0u:0);return r%4==0?SP[nx()%30]:r%4==1?nx():bits((float)((int)(nx()%4001)-2000)*0.03125f);}
int main(void){
  size_t pg=(size_t)sysconf(_SC_PAGESIZE), dlen=((32768+pg-1)/pg)*pg;
  unsigned char *mem=mmap(0,dlen+pg,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
  if(mem==MAP_FAILED||mprotect(mem+dlen,pg,PROT_NONE))return 2;
  for(int k=0;k<8;k++){
    int st=K[k].stride;
    for(long long n=0;n<=257;n++){
      memset(mem,0x5A,dlen); uint32_t *src=(uint32_t*)(mem+dlen-(size_t)(4*st)*(size_t)n), *dst=(uint32_t*)(mem+64+4*(size_t)(n%4));
      for(long long i=0;i<st*n;i++)src[i]=val(K[k].fp); memset(dst+n,0xA5,64); K[k].k(dst,src,n,0);
      for(long long r=0;r<n;r++) if(dst[r]!=K[k].r(src+st*r)) return 3;
      for(int b=0;b<64;b++) if(((unsigned char*)(dst+n))[b]!=0xA5||((unsigned char*)dst)[-1-b]!=0x5A) return 4;
    }
    for(int n=0;n<=40;n+=3) for(int d=-8;d<=13;d++){
      uint32_t buf[300],ref[300]; for(int i=0;i<300;i++)ref[i]=buf[i]=val(K[k].fp);
      for(int i=0;i<n;i++)ref[8+d+i]=K[k].r(ref+8+st*i); K[k].k(buf+8+d,buf+8,n,0);
      if(memcmp(buf,ref,sizeof buf)) return 5;
    }
  }
  for(long long n=0;n<=257;n++) for(int ld4=0;ld4<=(n%4==0);ld4++){
    memset(mem,0x5A,dlen); float *src=(float*)(mem+dlen-16*(size_t)n), *out[4];
    for(int f=0;f<4;f++){out[f]=(float*)(mem+64+(size_t)f*4352+4*(size_t)(n%4));memset(out[f]+n,0xA5,64);}
    for(long long i=0;i<4*n;i++)((uint32_t*)src)[i]=val(1);
    if(ld4)os_split(out[0],out[1],out[2],out[3],src,n/4); else split(out[0],out[1],out[2],out[3],src,n);
    for(long long r=0;r<n;r++) for(int f=0;f<4;f++) if(memcmp(&out[f][r],&src[4*r+f],4)) return 6;
    for(int f=0;f<4;f++) for(int b=0;b<64;b++) if(((unsigned char*)(out[f]+n))[b]!=0xA5||((unsigned char*)out[f])[-1-b]!=0x5A) return 7;
  }
  for(long long g=0;g<=64;g++){
    memset(mem,0x5A,dlen); uint32_t *src=(uint32_t*)(mem+dlen-64*(size_t)g), *dst=(uint32_t*)(mem+64);
    for(long long i=0;i<16*g;i++)src[i]=val(1); os_fmap(dst,src,g);
    for(long long r=0;r<4*g;r++) if(dst[r]!=r_fmap(src+4*r)) return 8;
    if(((unsigned char*)(dst+4*g))[0]!=0x5A||((unsigned char*)dst)[-1]!=0x5A) return 9;
  }
  munmap(mem,dlen+pg); puts("ok");
}
"#;
    common::run_opts("f32x34_guard", &format!("{map3}{k4}{os_src}"), drv, &[O2, O3], "ok\n");
}

#[test]
fn vec_guard_bounds_checked_lerp_and_stencil() {
    let lerp = |ty: &str, alpha: bool| {
        let (sh, d) = if ty == "f64" { (3, "fconst.f64 0x3fd8000000000000") } else { (2, "fconst.f32 0x3ec00000") };
        let scale = if alpha { format!("load.{ty} notrap pd") } else { d.into() };
        format!("decl @panic_bounds(i64, i64) import\nfunc @kernel(i64, i64, i64, i64, i64, i64) export {{\n  noalias_args 0 2 4\nblock0(buf: i64, nbuf: i64, a: i64, na: i64, b: i64, nb: i64): zero = iconst.i64 0\n  jump block1(zero)\nblock1(i: i64): go = icmp ugt nbuf, i\n  brif go, block4, block5\nblock2: sh = iconst.i64 {sh}\n  off = ishl i, sh\n  pa = iadd a, off\n  x = load.{ty} notrap pa\n  okb = icmp ugt nb, i\n  brif okb, block3, block6\nblock3: pb = iadd b, off\n  y = load.{ty} notrap pb\n  pd = iadd buf, off\n  diff = fsub y, x\n  s = {scale}\n  m = fmul s, diff\n  r = fadd x, m\n  store notrap r, pd\n  jump block1(next)\nblock4: one = iconst.i64 1\n  next = iadd i, one\n  oka = icmp ugt na, i\n  brif oka, block2, block7\nblock5: return\nblock6: cold\n  call @panic_bounds(i, nb)\n  trap 1\nblock7: cold\n  call @panic_bounds(i, na)\n  trap 1\n}}\n")
    };
    let stencil = |c: i64| format!("decl @panic_bounds(i64, i64) import\nfunc @kernel(i64, i64, i64, i64) export {{\nblock0(v: i64, nv: i64, header: i64, n: i64): c = iconst.i64 {c}\n  mc = iconst.i64 -{c}\n  end = iadd n, mc\n  jump block1(c)\nblock1(i: i64): go = icmp ult i, end\n  brif go, block2, block7\nblock2: one = iconst.i64 1\n  next = iadd i, one\n  y = load.i64 notrap aligned header+8\n  ny = load.i64 notrap aligned header+16\n  ok0 = icmp ult i, ny\n  brif ok0, block3, block8\nblock3: sh = iconst.i64 3\n  off = ishl i, sh\n  p = iadd y, off\n  x = load.f64 notrap aligned p\n  twice = fadd x, x\n  left = load.f64 notrap aligned p-8\n  ok1 = icmp ult next, ny\n  brif ok1, block4, block9\nblock4: right = load.f64 notrap aligned p+8\n  lr = fadd left, right\n  dx = fsub lr, twice\n  up = load.f64 notrap aligned p-{b}\n  far = iadd i, c\n  ok2 = icmp ult far, ny\n  brif ok2, block5, block10\nblock5: down = load.f64 notrap aligned p+{b}\n  ud = fadd up, down\n  dz = fsub ud, twice\n  ok3 = icmp ult i, nv\n  brif ok3, block6, block11\nblock6: q = iadd v, off\n  old = load.f64 notrap aligned q\n  eight = fconst.f64 0x4020000000000000\n  dx8 = fmul dx, eight\n  dz8 = fmul dz, eight\n  sum = fadd dx8, dz8\n  moved = fadd old, sum\n  k = fconst.f64 0x3fefae147ae147ae\n  new = fmul k, moved\n  store notrap aligned new, q\n  jump block1(next)\nblock7: return\nblock8: cold\n  call @panic_bounds(i, ny)\n  trap 1\nblock9: cold\n  call @panic_bounds(next, ny)\n  trap 1\nblock10: cold\n  call @panic_bounds(far, ny)\n  trap 1\nblock11: cold\n  call @panic_bounds(i, nv)\n  trap 1\n}}\n", b = 8 * c);

    // Disassembly checks on x86-64 and AArch64.
    let has_packed = |dis: &str, op: &str, suf: &str| dis.is_empty() || dis.lines().any(|l| {
        let m = l.split_whitespace().nth(1).unwrap_or_default();
        if suf.is_empty() { m == op || m == format!("v{op}") } else { (m == op && l.contains(suf)) || m == format!("{op}{suf}") }
    });
    for (ty, x86, suf) in [("f64", ["subpd","mulpd","addpd"], ".2d"), ("f32", ["subps","mulps","addps"], ".4s")] {
        for alpha in [false, true] {
            let ir = lerp(ty, alpha);
            let dx = common::disasm_for(&ir, "x86_64-unknown-linux-gnu", O3);
            let da = common::disasm_for(&ir, "aarch64-unknown-linux-gnu", O3);
            for op in x86 { assert!(has_packed(&dx, op, ""), "{ty} {op}"); }
            for op in ["fsub","fmul","fadd"] { assert!(has_packed(&da, op, suf), "{ty} {op}"); }
        }
    }
    for c in [1, 5, 109] {
        let ir = stencil(c);
        for (triple, ops, suf) in [("x86_64-unknown-linux-gnu", ["addpd","subpd","mulpd"], ""), ("aarch64-unknown-linux-gnu", ["fadd","fsub","fmul"], ".2d"), ("aarch64-apple-darwin", ["fadd","fsub","fmul"], ".2d")] {
            let dis = common::disasm_for(&ir, triple, O3);
            for op in ops { assert!(has_packed(&dis, op, suf), "stencil({c}) {triple} {op}"); }
        }
    }

    require_cc!();
    if !common::native() { return; }
    // Lerp guard panic execution.
    let ldrv_c = "#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\nvoid kernel(double*,long long,const double*,long long,const double*,long long);\nstatic double buf[64],a[64],b[64]; static long long cur;\nstatic void dump(void){for(long long k=0;k<cur;k++){unsigned long long u;memcpy(&u,&buf[k],8);printf(\" %016llx\",u);}printf(\"\\n\");}\nvoid panic_bounds(long long i,long long n){printf(\"panic %lld %lld:\",i,n);dump();exit(0);}\nint main(int argc,char**argv){long long n=atoll(argv[1]),na=atoll(argv[2]),nb=atoll(argv[3]);for(long long k=0;k<64;k++){buf[k]=(k%3)*0.5;a[k]=2.0+k*0.25;b[k]=4.0-k;}if(argc>4){buf[0]=0;buf[1]=0.5;buf[2]=1;a[0]=a[1]=a[2]=2;b[0]=b[1]=4;}cur=n;kernel(buf,n,a,na,b,nb);printf(\"ok:\");dump();}\n";
    let lexp = |n: usize, na: usize, nb: usize, medic: bool| {
        let (mut buf, mut a, mut b): (Vec<f64>, Vec<f64>, Vec<f64>) = ((0..64).map(|k| (k % 3) as f64 * 0.5).collect(), (0..64).map(|k| 2.0 + k as f64 * 0.25).collect(), (0..64).map(|k| 4.0 - k as f64).collect());
        if medic { buf[..3].copy_from_slice(&[0.0, 0.5, 1.0]); a[..3].copy_from_slice(&[2.0; 3]); b[..2].copy_from_slice(&[4.0; 2]); }
        let d = |v: &[f64]| v[..n].iter().map(|x| format!(" {:016x}", x.to_bits())).collect::<String>();
        for i in 0..n { if i >= na || i >= nb { return format!("panic {i} {}:{}\n", if i >= na { na } else { nb }, d(&buf)); } buf[i] = a[i] + buf[i] * (b[i] - a[i]); }
        format!("ok:{}\n", d(&buf))
    };
    let drv = common::build_driver("vec_guard", &lerp("f64", true), ldrv_c, O3, "c");
    assert_eq!(drv.run(&["3", "3", "2", "medic"]), lexp(3, 3, 2, true));
    for n in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 33, 63] {
        let sh = n.saturating_sub(1);
        for (na, nb) in [(n, n), (64, 64), (n, sh), (sh, n), (0, n), (n, 0), (64, n / 2), (n / 2 + 1, 64)] {
            let a = [n.to_string(), na.to_string(), nb.to_string()];
            assert_eq!(drv.run(&[&a[0], &a[1], &a[2]]), lexp(n, na, nb, false));
        }
    }
    // Stencil guard panic + overlap execution.
    let sdrv_c = "#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\nstruct hdr{long long cap;double *ptr;long long len;};\nvoid kernel(double*,long long,const struct hdr*,long long);\nstatic double mem[1024];\nstatic void dump(void){unsigned long long h=0,u;for(int k=0;k<1024;k++){memcpy(&u,&mem[k],8);h=(h<<5|h>>59)^u;}printf(\" %016llx\\n\",h);}\nvoid panic_bounds(long long i,long long n){printf(\"panic %lld %lld\",i,n);dump();exit(0);}\nint main(int argc,char**argv){long long at=atoll(argv[1]),nv=atoll(argv[2]),ny=atoll(argv[3]),n=atoll(argv[4]);static const unsigned long long odd[4]={0x8000000000000000ull,0x7ff0000000000000ull,1,0x7fefffffffffffffull};for(int k=0;k<1024;k++)mem[k]=(k%37)*0.25-4.0;if(argc>5)for(int k=0;k<1024;k+=41)memcpy(&mem[k],&odd[k%4],8);struct hdr y={ny,mem,ny};kernel(mem+at,nv,&y,n);printf(\"ok\");dump();}\n";
    let sexp = |c: usize, [at, nv, ny, n]: [usize; 4], odd: bool| {
        let mut mem: Vec<f64> = (0..1024).map(|k| (k % 37) as f64 * 0.25 - 4.0).collect();
        if odd { for k in (0..1024).step_by(41) { mem[k] = [-0.0, f64::INFINITY, f64::from_bits(1), f64::MAX][k % 4]; } }
        let d = |v: &[f64]| v.iter().fold(0u64, |h, x| h.rotate_left(5) ^ x.to_bits());
        for i in c..n - c {
            for (idx, len) in [(i, ny), (i + 1, ny), (i + c, ny), (i, nv)] { if idx >= len { return format!("panic {idx} {len} {:016x}\n", d(&mem)); } }
            let t = 2.0 * mem[i];
            mem[at + i] = 0.99 * (mem[at + i] + (8.0 * (mem[i - 1] + mem[i + 1] - t) + 8.0 * (mem[i - c] + mem[i + c] - t)));
        }
        format!("ok {:016x}\n", d(&mem))
    };
    for c in [1usize, 109] {
        let sdrv = common::build_driver(&format!("stencil_{c}"), &stencil(c as i64), sdrv_c, O3, "c");
        let chk = |r: [usize; 4], odd: bool| {
            let mut a: Vec<String> = r.iter().map(usize::to_string).collect();
            if odd { a.push("odd".into()); }
            let refs: Vec<&str> = a.iter().map(String::as_str).collect();
            assert_eq!(sdrv.run(&refs), sexp(c, r, odd), "C={c} {r:?}");
        };
        for trips in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 31, 64] {
            let n = 2 * c + trips;
            chk([512, n, n, n], false);
            for sh in [1, 2, 5, trips / 2 + 1].into_iter().filter(|&s| s <= trips) {
                chk([512, n - c - sh, n, n], false);
                chk([512, n, n - sh, n], false);
            }
        }
        for at in [0usize, 1, 2, 3, 4, c, c + 1, 2 * c, 200] { chk([at, 400, 400, 400], false); }
        chk([512, 2 * c + 33, 2 * c + 33, 2 * c + 33], true);
    }
}

#[test]
fn widening_reductions_and_lane_multiplies_x86_and_wasm() {
    let kernel = "func @kernel(PTR, PTR) -> i64 export {\nblock0(p: PTR, end: PTR): zero = iconst.i64 0\n  jump block1(p, zero, zero)\nblock1(cur: PTR, sum: i64, squares: i64): ptr = nonnull.PTR cur\n  more = icmp ne ptr, end\n  brif more, block2, block3\nblock2: x = load.i32 ptr\n  wide = uext.i64 x\n  sq = imul wide, wide\n  s1 = iadd sum, wide\n  s2 = iadd squares, sq\n  four = iconst.PTR 4\n  next = iadd ptr, four\n  jump block1(next, s1, s2)\nblock3: r = bxor sum, squares\n  return r\n}\n";
    // 1. Wasm SIMD128 widening reduction (always check opcodes; run in node if rust-lld & node exist).
    let wopts = forge::CompileOptions { triple: "wasm32-unknown-unknown".into(), opt_level: O3, verify: true, threads: 1, ..Default::default() };
    let wobj = common::compile_ir_with(&format!("ptr32\nwasm_simd\n{}", kernel.replace("PTR", "i32")), &wopts);
    for op in [&[0xfd, 0x00][..], &[0xfd, 0xca, 0x01], &[0xfd, 0xdf, 0x01]] { assert!(wobj.windows(op.len()).any(|x| x == op)); }
    let sysroot = String::from_utf8(Command::new("rustc").args(["--print", "sysroot"]).output().unwrap().stdout).unwrap();
    let lld = std::path::Path::new(sysroot.trim()).join("lib/rustlib").join(forge::Triple::host().text).join("bin").join(format!("rust-lld{}", std::env::consts::EXE_SUFFIX));
    if lld.is_file() && Command::new("node").arg("--version").output().is_ok_and(|o| o.status.success()) {
        let dir = common::tmpdir().join(format!("widening-wasm-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (o, w) = (dir.join("k.o"), dir.join("k.wasm"));
        std::fs::write(&o, &wobj).unwrap();
        assert!(Command::new(lld).args(["-flavor","wasm","--no-entry","--export=kernel","--export-memory"]).arg(&o).arg("-o").arg(&w).status().unwrap().success());
        let js = "const assert=require('node:assert/strict');const{kernel,memory}=new WebAssembly.Instance(new WebAssembly.Module(require('node:fs').readFileSync(process.argv[1]))).exports;const d=new DataView(memory.buffer);const s=[42,0xffffffff,0x80000000,0x7fffffff,67,0x80000000,99,0xfffffffe,2];for(const e of[d.byteLength,d.byteLength-1])for(let n=0;n<=s.length;n++){const st=e-4*n;let sm=0n,sq=0n;for(let i=0;i<n;i++){d.setUint32(st+4*i,s[i],true);const x=BigInt(s[i]);sm+=x;sq+=x*x;}assert.equal(kernel(st,e),BigInt.asIntN(64,sm^sq));}";
        assert!(Command::new("node").args(["-e", js]).arg(&w).status().unwrap().success());
        let _ = std::fs::remove_dir_all(dir);
    }

    require_cc!();
    if !common::test_triple().starts_with("x86_64") { return; }
    // 2. x86-64 packed widening reduction + SSE/AVX2 32-bit lane multiplies.
    let mut ir = format!("decl @__forge_x86_vpmovsxdq_256(v128) -> v256 import\n{}", kernel.replace("PTR", "i64"));
    for (name, avx2, body) in [
        ("mul_epu32", false, "a = load.v128 pa\n  b = load.v128 pb\n  m = vconst 0xffffffff, 0xffffffff\n  x = vband.i64x2 a, m\n  y = vband.i64x2 b, m\n  r = vimul.i64x2 x, y"),
        ("mul_epu32_const", false, "a = load.v128 pa\n  m = vconst 0xffffffff, 0xffffffff\n  x = vband.i64x2 a, m\n  k = vconst 0x9e3779b1, 0xffffffff\n  r = vimul.i64x2 x, k"),
        ("mul_narrow_mask", false, "a = load.v128 pa\n  b = load.v128 pb\n  m = vconst 0xffffffff, 0xffffffff\n  n = vconst 0xffff, 0xffff\n  x = vband.i64x2 a, n\n  y = vband.i64x2 b, m\n  r = vimul.i64x2 x, y"),
        ("mul_high_halves", false, "a = load.v128 pa\n  b = load.v128 pb\n  m = vconst 0xffffffff, 0xffffffff\n  n = vconst 32, 32\n  x = vushr.i64x2 a, n\n  y = vband.i64x2 b, m\n  r = vimul.i64x2 x, y"),
        ("mul_xxh3_round", false, "a = load.v128 pa\n  b = load.v128 pb\n  k = vbxor.i64x2 a, b\n  hi = shuffle k, k, [4,5,6,7,0,1,2,3,12,13,14,15,0,1,2,3]\n  m = vconst 0xffffffff, 0xffffffff\n  x = vband.i64x2 k, m\n  y = vband.i64x2 hi, m\n  r = vimul.i64x2 x, y"),
        ("mul_epi32", false, "a = load.v128 pa\n  b = load.v128 pb\n  n = vconst 32, 32\n  a1 = shuffle a, a, [0,1,2,3,8,9,10,11,0,1,2,3,8,9,10,11]\n  a2 = shuffle a1, a1, [0,1,2,3,0,1,2,3,4,5,6,7,4,5,6,7]\n  x = vsshr.i64x2 a2, n\n  b1 = shuffle b, b, [0,1,2,3,8,9,10,11,0,1,2,3,8,9,10,11]\n  b2 = shuffle b1, b1, [0,1,2,3,0,1,2,3,4,5,6,7,4,5,6,7]\n  y = vsshr.i64x2 b2, n\n  r = vimul.i64x2 x, y"),
        ("mul_signed_high_halves", false, "a = load.v128 pa\n  b = load.v128 pb\n  n = vconst 32, 32\n  x = vsshr.i64x2 a, n\n  y = vsshr.i64x2 b, n\n  r = vimul.i64x2 x, y"),
        ("mul_i64", false, "a = load.v128 pa\n  b = load.v128 pb\n  r = vimul.i64x2 a, b"),
        ("mul_epu32_256", true, "a = load.v256 pa\n  b = load.v256 pb\n  h = vconst 0xffffffff, 0xffffffff\n  m = vconcat h, h\n  x = vband.i64x4 a, m\n  y = vband.i64x4 b, m\n  r = vimul.i64x4 x, y"),
        ("mul_epi32_256", true, "a = load.v256 pa\n  b = load.v256 pb\n  al = vhalf.lo a\n  ah = vhalf.hi a\n  a1 = shuffle al, ah, [0,1,2,3,8,9,10,11,16,17,18,19,24,25,26,27]\n  x = call @__forge_x86_vpmovsxdq_256(a1)\n  bl = vhalf.lo b\n  bh = vhalf.hi b\n  b1 = shuffle bl, bh, [0,1,2,3,8,9,10,11,16,17,18,19,24,25,26,27]\n  y = call @__forge_x86_vpmovsxdq_256(b1)\n  r = vimul.i64x4 x, y"),
        ("mul_i64_256", true, "a = load.v256 pa\n  b = load.v256 pb\n  r = vimul.i64x4 a, b"),
    ] {
        writeln!(ir, "func @{name}(i64, i64, i64) export{} {{\nblock0(pa: i64, pb: i64, pr: i64):\n  {body}\n  store r, pr\n  return\n}}", if avx2 { " target_features \"avx2\"" } else { "" }).unwrap();
    }
    let c = r#"
#include <cpuid.h>
#include <stdint.h>
#include <string.h>
uint64_t kernel(const void*,const void*);
typedef void kfn(const uint64_t*,const uint64_t*,uint64_t*); typedef uint64_t sfn(uint64_t,uint64_t,unsigned);
kfn mul_epu32,mul_epu32_const,mul_narrow_mask,mul_high_halves,mul_xxh3_round,mul_epi32,mul_signed_high_halves,mul_i64,mul_epu32_256,mul_epi32_256,mul_i64_256;
static uint64_t lo(uint64_t x){return (uint32_t)x;} static int64_t slo(uint64_t x){return (int32_t)x;}
static uint64_t r0(uint64_t a,uint64_t b,unsigned l){(void)l;return lo(a)*lo(b);}
static uint64_t r1(uint64_t a,uint64_t b,unsigned l){(void)b;return lo(a)*(l?0xffffffffu:0x9e3779b1u);}
static uint64_t r2(uint64_t a,uint64_t b,unsigned l){(void)l;return (a&0xffff)*lo(b);}
static uint64_t r3(uint64_t a,uint64_t b,unsigned l){(void)l;return (a>>32)*lo(b);}
static uint64_t r4(uint64_t a,uint64_t b,unsigned l){(void)l;return lo(a^b)*((a^b)>>32);}
static uint64_t r5(uint64_t a,uint64_t b,unsigned l){(void)l;return (uint64_t)(slo(a)*slo(b));}
static uint64_t r6(uint64_t a,uint64_t b,unsigned l){(void)l;return (uint64_t)(slo(a>>32)*slo(b>>32));}
static uint64_t r7(uint64_t a,uint64_t b,unsigned l){(void)l;return a*b;}
static const uint64_t E[]={0,1,2,0xffff,0x10000,0x7fffffff,0x80000000,0xffffffff,1ull<<32,(1ull<<32)+1,0x7fffffff00000000ull,0x7fffffffffffffffull,1ull<<63,0x8000000080000000ull,0xffffffff00000000ull,0xffffffff00000001ull,0xffffffff7fffffffull,0xffffffff80000000ull,~1ull,~0ull,0x0123456789abcdefull,0xdeadbeefcafebabeull,0x9e3779b185ebca87ull};
static int chk(kfn *k,sfn *ref,unsigned ln){for(unsigned i=0;i<23;i++)for(unsigned j=0;j<23;j++){uint64_t a[4],b[4],r[4];for(unsigned l=0;l<ln;l++){a[l]=E[(i+7*l)%23];b[l]=E[(j+11*l)%23];}k(a,b,r);for(unsigned l=0;l<ln;l++)if(r[l]!=ref(a[l],b[l],l))return 1;}return 0;}
static int avx2(void){unsigned a,b,c,d,x,h;if(!__get_cpuid(1,&a,&b,&c,&d)||(c&(3u<<27))!=(3u<<27))return 0;__asm__("xgetbv":"=a"(x),"=d"(h):"c"(0));return (x&6)==6&&__get_cpuid_count(7,0,&a,&b,&c,&d)&&(b&(1u<<5));}
int main(void){
  const uint32_t s[]={42,0xffffffff,0x80000000,0x7fffffff,67,0x80000000,99,0xfffffffe,2}; _Alignas(16) unsigned char d[1+sizeof s]; memcpy(d+1,s,sizeof s);
  uint64_t sm=0,sq=0; for(unsigned n=0;n<=9;n++){if(kernel(d+1,d+1+4*n)!=(sm^sq))return 1;if(n<9){uint64_t x=s[n];sm+=x;sq+=x*x;}}
  int bad=chk(mul_epu32,r0,2)|chk(mul_epu32_const,r1,2)|chk(mul_narrow_mask,r2,2)|chk(mul_high_halves,r3,2)|chk(mul_xxh3_round,r4,2)|chk(mul_epi32,r5,2)|chk(mul_signed_high_halves,r6,2)|chk(mul_i64,r7,2);
  if(avx2()) bad|=chk(mul_epu32_256,r0,4)|chk(mul_epi32_256,r5,4)|chk(mul_i64_256,r7,4);
  return bad;
}
"#;
    for opt in [O0, O3] {
        let obj = common::compile_ir(&ir, opt);
        assert!(obj.windows(3).any(|w| w == [0x66, 0x0f, 0xf4]) && obj.windows(4).any(|w| w == [0x66, 0x0f, 0x38, 0x28]), "{opt:?}");
        assert!(obj.windows(3).any(|w| w[0] == 0xc5 && w[1] & 7 == 5 && w[2] == 0xf4) && obj.windows(4).any(|w| w[0] == 0xc4 && w[1] & 0x1f == 2 && w[2] & 7 == 5 && w[3] == 0x28), "{opt:?}");
        assert_eq!(common::run_opt("widening", &ir, c, opt), "", "{opt:?}");
    }
}

#[test]
fn auto_vec_sad_reduction_exits_and_promoted_sums() {
    let sad = "func @sad(i64, i64, i64, i64) -> i64 export {\nblock0(a: i64, b: i64, n: i64, init: i64): zero = iconst.i64 0\n  jump block1(zero, init)\nblock1(i: i64, acc: i64): go = icmp ult i, n\n  brif go, block2, block3\nblock2: pa = iadd a, i\n  pb = iadd b, i\n  x = load.i8 notrap pa\n  y = load.i8 notrap pb\n  wx = uext.i32 x\n  wy = uext.i32 y\n  d = isub wx, wy\n  z = iconst.i32 0\n  below = icmp slt d, z\n  neg = ineg.i32 d\n  mag = select below, neg, d\n  byte = trunc.i8 mag\n  wide = uext.i64 byte\n  sum = iadd acc, wide\n  one = iconst.i64 1\n  next = iadd i, one\n  jump block1(next, sum)\nblock3: return acc\n}\n";
    let count = "func @count(i64, i64, i32) -> i64 export {\nblock0(src: i64, n: i64, threshold: i32): zero = iconst.i64 0\n  init = iconst.i32 0\n  empty = icmp eq n, zero\n  brif empty, block3(zero), block1(zero, init)\nblock1(i: i64, acc: i32): shift = iconst.i64 2\n  offset = ishl i, shift\n  p = iadd src, offset\n  x = load.i32 p\n  hit = icmp ugt x, threshold\n  bit = uext.i32 hit\n  sum = iadd acc, bit\n  one = iconst.i64 1\n  next = iadd i, one\n  go = icmp ult next, n\n  brif go, block1(next, sum), block2\nblock2: wide = uext.i64 sum\n  jump block3(wide)\nblock3(result: i64): return result\n}\n";
    let sum = "func @sum(i64, i64, i64, i32) export {\n  noalias_args 0 2\nblock0(src: i64, n: i64, dst: i64, k: i32): store k, dst\n  zero = iconst.i64 0\n  jump block1(zero)\nblock1(i: i64): go = icmp ult i, n\n  brif go, block2, block3\nblock2: p = iadd src, i\n  x = load.i8 p\n  w = uext.i32 x\n  old = load.i32 dst\n  sum = iadd old, w\n  store sum, dst\n  one = iconst.i64 1\n  next = iadd i, one\n  jump block1(next)\nblock3: return\n}\n";

    // Object-code instruction checks (AArch64 DotProd gating, CMHI/PCMPGTD, UDOT/PSADBW).
    let text_of = |ir: &str, t: &str, lvl: forge::OptLevel| {
        let obj = common::compile_ir_with(ir, &forge::CompileOptions { triple: t.into(), opt_level: lvl, verify: true, threads: 1, ..Default::default() });
        object::File::parse(&*obj).unwrap().sections().filter(|s| s.kind() == SectionKind::Text).flat_map(|s| s.data().unwrap().to_vec()).collect::<Vec<u8>>()
    };
    let a64_cnt = |b: &[u8], op: u32| b.as_chunks::<4>().0.iter().filter(|&&w| u32::from_le_bytes(w) & 0xffe0_fc00 == op).count();
    let (uabd, udot) = { let t = text_of(sad, "aarch64-apple-darwin", O3); (a64_cnt(&t, 0x6e20_7400), a64_cnt(&t, 0x6e80_9400)) };
    assert_eq!(udot, 5);
    for t in ["aarch64-unknown-linux-gnu", "aarch64-apple-ios"] {
        let b = text_of(sad, t, O3);
        let (p, n) = (a64_cnt(&b, 0x6e20_7400), a64_cnt(&b, 0x6e80_9400));
        assert!(n == 0 && p > 0 && uabd == p + udot, "{t}");
    }
    let b2 = text_of(sad, "aarch64-apple-darwin", O2);
    assert!(a64_cnt(&b2, 0x6e20_7400) > 0 && a64_cnt(&b2, 0x6e80_9400) == 0);
    assert!(a64_cnt(&text_of(count, "aarch64-apple-darwin", O3), 0x6ea0_3400) > 0);
    assert!(text_of(count, "x86_64-unknown-linux-gnu", O3).windows(3).any(|w| w == [0x66, 0x0f, 0x66]));
    assert!(a64_cnt(&text_of(sum, "aarch64-apple-darwin", O3), 0x6e80_9400) > 0);
    assert!(text_of(sum, "x86_64-unknown-linux-gnu", O3).windows(2).any(|w| w == [0x0f, 0xf6]));

    require_cc!();
    let sum_u = count.replace("@count", "@sum_u").replace("block1(zero, init)", "block1(zero, threshold)").replace("  hit = icmp ugt x, threshold\n  bit = uext.i32 hit\n  sum = iadd acc, bit", "  sum = iadd acc, x");
    let full_ir = [
        sad.to_string(), count.into(), sum_u.clone(),
        sum_u.replace("@sum_u", "@sum_s").replace("uext.i64", "sext.i64"),
        sum_u.replace("@sum_u", "@previous").replace("uext.i64 sum", "uext.i64 acc"),
        sum_u.replace("@sum_u", "@rotate").replace("sum = iadd acc, x", "step = iconst.i32 1\n  rot = rotl acc, step\n  sum = iadd rot, x"),
        sum_u.replace("@sum_u", "@early").replace("go = icmp ult next, n", "more = icmp ult next, n\n  nz = icmp ne x, init\n  go = band more, nz"),
        sum.into(),
        sum.replace("@sum", "@signed_sum").replace("uext", "sext"),
        sum.replace("@sum", "@alias_sum").replace("noalias_args 0 2", ""),
        sum.replace("@sum", "@volatile_sum").replace("load.i32 dst", "load.i32 volatile dst").replace("store sum", "store volatile sum"),
        sum.replace("@sum", "@atomic_sum").replace("load.i32 dst", "atomic_load.i32 relaxed dst").replace("store sum", "atomic_store relaxed sum"),
        sum.replace("@sum", "@early_sum").replace("  one =", "  stop = iconst.i8 255\n  hit = icmp eq x, stop\n  brif hit, block3, block4\nblock4:\n  one ="),
        sum.replace("@sum", "@float_sum").replace("i32", "f32").replace("p = iadd src, i\n  x = load.i8 p\n  w = uext.f32 x", "sh = iconst.i64 2\n  off = ishl i, sh\n  p = iadd src, off\n  w = load.f32 p").replace("iadd old", "fadd old"),
    ].concat();
    let c = r#"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
unsigned long long sad(const unsigned char*,const unsigned char*,long long,unsigned long long);
uint64_t count(const uint32_t*,size_t,uint32_t),sum_u(const uint32_t*,size_t,uint32_t),sum_s(const uint32_t*,size_t,uint32_t),previous(const uint32_t*,size_t,uint32_t),rotate(const uint32_t*,size_t,uint32_t),early(const uint32_t*,size_t,uint32_t);
void sum(const uint8_t*,size_t,uint32_t*,uint32_t),signed_sum(const uint8_t*,size_t,uint32_t*,uint32_t),volatile_sum(const uint8_t*,size_t,uint32_t*,uint32_t),atomic_sum(const uint8_t*,size_t,uint32_t*,uint32_t),alias_sum(const uint8_t*,size_t,uint32_t*,uint32_t),early_sum(const uint8_t*,size_t,uint32_t*,uint32_t),float_sum(const float*,size_t,float*,float);
static unsigned char sa[70000], sb[70000];
static int chk_sad(void){
  static const long long ns[]={0,1,15,16,17,31,32,33,63,64,65,127,128,129,143,144,191,192,255,256,1023,4096,65535,65536,65537,69000};
  for(unsigned k=0;k<26;k++)for(int off=0;off<16;off++)for(int sd=0;sd<2;sd++){
    unsigned long long init=sd?~0ull-7:5, w=init;
    for(long long i=0;i<ns[k];i++) w+=sa[off+i]>sb[i]?sa[off+i]-sb[i]:sb[i]-sa[off+i];
    if(sad(sa+off,sb,ns[k],init)!=w) return 1;
  }
  return 0;
}
int main(void){
  for(unsigned k=0;k<70000;k++){sa[k]=(unsigned char)(k*71+(k>>8));sb[k]=(unsigned char)(255-k*19);}
  if(chk_sad()) return 1;
  memset(sa,255,sizeof sa); memset(sb,0,sizeof sb); if(chk_sad()) return 2;
  const size_t lens[]={255,256,257,4096}; const uint32_t vals[]={0,1,INT32_MIN,INT32_MAX,UINT32_MAX}; uint32_t data[4096];
  for(size_t j=0;j<5;j++){
    uint32_t k=vals[j]; for(size_t i=0;i<4096;i++)data[i]=i%7<5?vals[(i%7+j)%5]:(uint32_t)i*2654435761u;
    for(size_t t=0;t<70;t++){
      size_t n=t<66?t:lens[t-66]; const uint32_t *p=n?data:NULL;
      uint32_t hits=0,sm=n?k:0,prev=0,rot=sm,pfx=sm;
      for(size_t i=0;i<n;i++){hits+=p[i]>k;prev=sm;sm+=p[i];rot=((rot<<1)|(rot>>31))+p[i];}
      for(size_t i=0;i<n;i++){pfx+=p[i];if(!p[i])break;}
      if(count(p,n,k)!=hits||sum_u(p,n,k)!=sm||sum_s(p,n,k)!=(uint64_t)(int64_t)(int32_t)sm||previous(p,n,k)!=prev||rotate(p,n,k)!=rot||early(p,n,k)!=pfx) return 3;
    }
  }
  const size_t plens[]={0,1,7,15,16,17,31,32,63,64,127,128,129,4095,4096}; uint8_t bytes[4097]; float fv[4096]; const float tr[]={0x1p25f,1.f,-0x1p25f,-0.5f};
  for(size_t i=0;i<4096;i++){bytes[i+1]=(uint8_t)(i*73+129);fv[i]=tr[i%4];}
  for(size_t j=0;j<15;j++){
    size_t n=plens[j]; const uint8_t *p=n?bytes+1:NULL; uint32_t sd=UINT32_MAX-7,u=sd,s=sd,e=sd,g=0; volatile float ord=-0.f; float res;
    for(size_t i=0;i<n;i++){u+=p[i];s+=(int8_t)p[i];ord+=fv[i];} for(size_t i=0;i<n;i++){e+=p[i];if(p[i]==255)break;}
    sum(p,n,&g,sd); if(g!=u)return 4; g=0; volatile_sum(p,n,&g,sd); if(g!=u)return 5; g=0; atomic_sum(p,n,&g,sd); if(g!=u)return 6;
    g=0; signed_sum(p,n,&g,sd); if(g!=s)return 7; g=0; early_sum(p,n,&g,sd); if(g!=e)return 8;
    float_sum(fv,n,&res,-0.f); float ex=ord; if(memcmp(&ex,&res,4))return 9;
  }
  uint32_t a[64],b[64];
  for(size_t off=0;off<64;off++){memcpy(a,bytes+1,sizeof a);memcpy(b,a,sizeof b);a[off]=123;for(size_t i=0;i<sizeof a;i++)a[off]+=((uint8_t*)a)[i];alias_sum((uint8_t*)b,sizeof b,&b[off],123);if(memcmp(a,b,sizeof a))return 10;}
  puts("ok");
}
"#;
    common::run_opts("sad_red_prom", &full_ir, c, &[O2, O3], "ok\n");
}
