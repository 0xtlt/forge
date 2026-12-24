//! Differential torture of single operations against `forge-interp`: every
//! integer op at i8..i128, overflow ops, compares (including constants), unary
//! bit ops, dense/sparse/offset switches, float arithmetic/compares/rounding,
//! and all int <-> float conversions, plus constant-folded variants, at O0..O3.

mod common;

use forge::ir::Type;
use forge_interp::Val;
use std::collections::BTreeSet;
use std::fmt::Write;

const INT_TYS: [Type; 5] = [Type::I8, Type::I16, Type::I32, Type::I64, Type::I128];
const CANON_NAN64: u64 = 0x7ff8_0000_0000_0000;

fn edge_u128() -> Vec<u128> {
    let mut v = vec![
        0, 1, 2, 3, 5, 7, 8, 0x7f, 0x80, 0xff, 0x7fff, 0x8000, 0xffff, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff,
        0x7fff_ffff_ffff_ffff, 0x8000_0000_0000_0000, u64::MAX as u128, 1 << 64, i128::MAX as u128,
        i128::MIN as u128, u128::MAX, u128::MAX - 1, u128::MAX - 6, 63, 64, 65, 127, 128,
    ];
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); s };
    for _ in 0..10 {
        let (a, b) = (next(), next());
        v.extend([(a as u128) << 64 | b as u128, (a >> (b % 64)) as u128, (!(a >> (b % 64))) as i64 as i128 as u128]);
    }
    v
}

const EDGE_F64: &[f64] = &[
    0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 1.5, 2.5, -2.5, 0.49999999999999994, f64::NAN, f64::INFINITY, f64::NEG_INFINITY,
    f64::MIN_POSITIVE, 5e-324, -5e-324, f64::MAX, f64::MIN, 127.5, 128.0, -128.5, -129.0, 255.9, 256.0, 32767.5,
    -32769.0, 65535.5, 2147483647.5, 2147483648.0, -2147483649.0, 4294967295.5, 4294967296.0, 9.223372036854775e18,
    9.223372036854776e18, -9.223372036854776e18, -9.223372036854778e18, 1.8446744073709552e19, 1.7014118346046923e38,
    -1.7014118346046923e38, 3.402823669209385e38, 3.4028235e38, 1e300, 16777217.0, 9007199254740993.0, -7.75, 1e-40,
];

#[derive(Clone, Copy, PartialEq)]
enum Shape { Plain, FloatToInt, IntToFloat, ReturnsI64, Returns }

struct Case { name: String, wire: Type, shape: Shape, body: String, inputs: Vec<(u128, u128)> }

fn wire_of(t: Type) -> Type { if t == Type::I128 { Type::I128 } else { Type::I64 } }
fn narrow(w: &str, out: &str, t: Type, wire: Type) -> String {
    if t == wire { format!("  {out} = bor {w}, {w}\n") } else { format!("  {out} = trunc.{t} {w}\n") }
}
fn widen(v: &str, t: Type, wire: Type) -> String {
    if t == wire { format!("  r = bor {v}, {v}\n") } else { format!("  r = sext.{wire} {v}\n") }
}
fn float_out(v: &str, t: Type) -> String {
    let bits = if t == Type::F32 { format!("  fb = bitcast.i32 {v}\n  fw = uext.i64 fb\n") } else { format!("  fw = bitcast.i64 {v}\n") };
    format!("{bits}  fu = fcmp uno {v}, {v}\n  fc = iconst.i64 {}\n  r = select fu, fc, fw\n", CANON_NAN64 as i64)
}
fn float_in(w: &str, out: &str, t: Type) -> String {
    if t == Type::F32 { format!("  {out}t = trunc.i32 {w}\n  {out} = bitcast.f32 {out}t\n") } else { format!("  {out} = bitcast.f64 {w}\n") }
}
fn flag(f: &str, out: &str, t: Type) -> String {
    if t == Type::I8 { format!("  {out} = bor {f}, {f}\n") } else { format!("  {out} = uext.{t} {f}\n") }
}

fn int_pairs(t: Type, all: &[u128]) -> Vec<(u128, u128)> {
    let mask = if t == Type::I128 { u128::MAX } else { (1u128 << t.bits()) - 1 };
    let w = wire_of(t);
    let sext = |v: u128| {
        let v = v & mask;
        let x = if t == Type::I128 { v } else { (((v << (128 - t.bits())) as i128) >> (128 - t.bits())) as u128 };
        if w == Type::I128 { x } else { x & u64::MAX as u128 }
    };
    let mut out = Vec::new();
    for (i, &a) in all.iter().enumerate() {
        for (j, &b) in all.iter().enumerate() {
            if i < 30 && j < 30 || (i * 7 + j * 13) % 9 == 0 {
                out.push((sext(a), sext(b)));
            }
        }
    }
    out
}

fn const_text(name: &str, t: Type, v: u128) -> String {
    if t == Type::I128 {
        let (lo, hi) = (v as u64 as i64, (v >> 64) as u64 as i64);
        format!("  {name}l = iconst.i64 {lo}\n  {name}h = iconst.i64 {hi}\n  {name}a = uext.i128 {name}l\n  {name}b = uext.i128 {name}h\n  {name}s = iconst.i128 64\n  {name}c = ishl {name}b, {name}s\n  {name} = bor {name}a, {name}c\n")
    } else {
        format!("  {name} = iconst.i64 {}\n", v as u64 as i64)
    }
}

fn cases() -> Vec<Case> {
    let ints = edge_u128();
    let mut cs = Vec::new();
    for &t in &INT_TYS {
        let (w, pre) = (wire_of(t), format!("{}{}", narrow("a", "x", t, wire_of(t)), narrow("b", "y", t, wire_of(t))));
        let pairs = int_pairs(t, &ints);
        let singles: Vec<(u128, u128)> = pairs.iter().map(|&(a, _)| (a, 0)).collect::<BTreeSet<_>>().into_iter().collect();
        for op in ["iadd", "isub", "imul", "smulhi", "umulhi", "sdiv", "udiv", "srem", "urem", "band", "bor", "bxor", "ishl", "ushr", "sshr", "rotl", "rotr", "smin", "smax", "umin", "umax"] {
            if !(matches!(op, "smulhi" | "umulhi") && t == Type::I128) {
                cs.push(Case { name: format!("{op}_{t}"), wire: w, shape: Shape::Plain, body: format!("{pre}  z = {op} x, y\n{}", widen("z", t, w)), inputs: pairs.clone() });
            }
        }
        for op in ["uadd", "sadd", "usub", "ssub", "umul", "smul"] {
            let body = format!("{pre}  z, o = {op}_overflow x, y\n{}  oz = bxor z, ow\n  ox = iconst.{t} 1\n  oy = ishl ow, ox\n  oq = bxor oz, oy\n{}", flag("o", "ow", t), widen("oq", t, w));
            cs.push(Case { name: format!("{op}_overflow_{t}"), wire: w, shape: Shape::Plain, body, inputs: pairs.clone() });
        }
        for cc in ["eq", "ne", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge"] {
            let body = format!("{pre}  c = icmp {cc} x, y\n  s = select c, x, y\n{}  cs = iconst.{t} 3\n  cv = ishl s, cs\n  z = bxor cv, cw\n{}", flag("c", "cw", t), widen("z", t, w));
            cs.push(Case { name: format!("icmp_{cc}_{t}"), wire: w, shape: Shape::Plain, body, inputs: pairs.clone() });
        }
        let smin: i128 = if t == Type::I128 { i128::MIN } else { -(1i128 << (t.bits() - 1)) };
        let smax: i128 = if t == Type::I128 { i128::MAX } else { (1i128 << (t.bits() - 1)) - 1 };
        for (kn, k) in [("0", 0i128), ("1", 1), ("m1", -1), ("smin", smin), ("smin1", smin.wrapping_add(1)), ("smax", smax), ("smaxm1", smax - 1), ("100", 100)] {
            let kt = const_text("kk", t, k as u128 & if t == Type::I128 { u128::MAX } else { u64::MAX as u128 });
            let kt = if t == Type::I128 { kt } else { kt.replace("iconst.i64", &format!("iconst.{t}")) };
            for cc in ["eq", "ne", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge"] {
                let body = format!(
                    "{pre}{kt}  c = icmp {cc} x, kk\n{}  brif c, block1, block2\nblock1:\n  one = iconst.{t} 5\n  s1 = bxor cw, one\n{}  return r1\nblock2:\n  two = iconst.{t} 9\n  s2 = bxor cw, two\n{}  return r2\n",
                    flag("c", "cw", t), widen("s1", t, w).replace("  r =", "  r1 ="), widen("s2", t, w).replace("  r =", "  r2 =")
                );
                cs.push(Case { name: format!("icmpk_{cc}_{kn}_{t}"), wire: w, shape: Shape::Returns, body, inputs: singles.clone() });
            }
        }
        for op in ["ineg", "bnot", "clz", "ctz", "popcnt", "bswap", "bitrev"] {
            if !(op == "bswap" && t == Type::I8) {
                cs.push(Case { name: format!("{op}_{t}"), wire: w, shape: Shape::Plain, body: format!("{pre}  z = {op}.{t} x\n{}", widen("z", t, w)), inputs: singles.clone() });
            }
        }
        for &u in INT_TYS.iter().filter(|u| u.bits() < t.bits()) {
            let body = format!("{pre}  n = trunc.{u} x\n  se = sext.{t} n\n  ze = uext.{t} n\n  k = iconst.{t} 1\n  zs = ishl ze, k\n  z = bxor se, zs\n{}", widen("z", t, w));
            cs.push(Case { name: format!("ext_{u}_{t}"), wire: w, shape: Shape::Plain, body, inputs: singles.clone() });
        }
        if t != Type::I128 {
            let max = if t == Type::I64 { i64::MAX } else { (1i64 << (t.bits() - 1)) - 1 };
            let min = -max - 1;
            let sets: [(&str, Vec<i64>); 3] = [
                ("dense", (-6..7).collect()),
                ("sparse", [min, -1000, -3, 0, 1, 100, 1000, max].into_iter().filter(|&v| v >= min && v <= max).collect()),
                ("offset", (0..9).map(|k| (max / 2).wrapping_add(k)).collect()),
            ];
            for (sn, mut vals) in sets {
                vals.sort();
                vals.dedup();
                let arms = vals.iter().enumerate().map(|(k, v)| format!("{v}: block{}", k + 2)).collect::<Vec<_>>().join(", ");
                let mut body = format!("{pre}  switch x, block1 [{arms}]\nblock1:\n  d = iconst.i64 -1\n  return d\n");
                for (k, v) in vals.iter().enumerate() {
                    writeln!(body, "block{}:\n  c{k} = iconst.i64 {}\n  return c{k}", k + 2, v.wrapping_mul(31).wrapping_add(k as i64)).unwrap();
                }
                let mut inputs = singles.clone();
                for v in &vals {
                    for d in [-1i64, 0, 1] {
                        let x = v.wrapping_add(d);
                        if x >= min && x <= max { inputs.push((x as u64 as u128, 0)); }
                    }
                }
                inputs.sort();
                inputs.dedup();
                cs.push(Case { name: format!("switch_{sn}_{t}"), wire: w, shape: Shape::ReturnsI64, body, inputs });
            }
        }
    }
    for ft in [Type::F32, Type::F64] {
        let bits = |x: f64| if ft == Type::F32 { (x as f32).to_bits() as u128 } else { x.to_bits() as u128 };
        let mut fpairs = Vec::new();
        for (i, &a) in EDGE_F64.iter().enumerate() {
            for (j, &b) in EDGE_F64.iter().enumerate() {
                if i < 20 && j < 20 || (i * 5 + j * 11) % 7 == 0 { fpairs.push((bits(a), bits(b))); }
            }
        }
        let fsingle: Vec<(u128, u128)> = EDGE_F64.iter().map(|&a| (bits(a), 0)).collect();
        let pre = format!("{}{}", float_in("a", "x", ft), float_in("b", "y", ft));
        for op in ["fadd", "fsub", "fmul", "fdiv", "fmin", "fmax", "fcopysign"] {
            cs.push(Case { name: format!("{op}_{ft}"), wire: Type::I64, shape: Shape::Plain, body: format!("{pre}  z = {op} x, y\n{}", float_out("z", ft)), inputs: fpairs.clone() });
        }
        for cc in ["eq", "ne", "lt", "le", "gt", "ge", "ord", "uno"] {
            cs.push(Case { name: format!("fcmp_{cc}_{ft}"), wire: Type::I64, shape: Shape::Plain, body: format!("{pre}  c = fcmp {cc} x, y\n  r = uext.i64 c\n"), inputs: fpairs.clone() });
        }
        for op in ["fneg", "fabs", "sqrt", "floor", "ceil", "ftrunc", "nearest", "round"] {
            cs.push(Case { name: format!("{op}_{ft}"), wire: Type::I64, shape: Shape::Plain, body: format!("{pre}  z = {op}.{ft} x\n{}", float_out("z", ft)), inputs: fsingle.clone() });
        }
        let (other, conv) = if ft == Type::F32 { (Type::F64, "fpromote") } else { (Type::F32, "fdemote") };
        cs.push(Case { name: format!("{conv}_{ft}"), wire: Type::I64, shape: Shape::Plain, body: format!("{pre}  z = {conv}.{other} x\n{}", float_out("z", other)), inputs: fsingle.clone() });
        for &t in &INT_TYS {
            let w = wire_of(t);
            for op in ["ftos_sat", "ftou_sat"] {
                cs.push(Case { name: format!("{op}_{ft}_{t}"), wire: w, shape: Shape::FloatToInt, body: format!("{}  z = {op}.{t} x\n{}", float_in("a", "x", ft), widen("z", t, w)), inputs: fsingle.clone() });
            }
            let inputs: Vec<(u128, u128)> = int_pairs(t, &ints).into_iter().map(|(a, _)| (a, 0)).collect::<BTreeSet<_>>().into_iter().collect();
            for op in ["stof", "utof"] {
                cs.push(Case { name: format!("{op}_{t}_{ft}"), wire: w, shape: Shape::IntToFloat, body: format!("{}  z = {op}.{ft} x\n{}", narrow("a", "x", t, w), float_out("z", ft)), inputs: inputs.clone() });
            }
        }
    }
    cs
}

fn sig(c: &Case) -> (Type, Type) {
    match c.shape {
        Shape::Plain | Shape::Returns => (c.wire, c.wire),
        Shape::FloatToInt => (Type::I64, c.wire),
        Shape::IntToFloat | Shape::ReturnsI64 => (c.wire, Type::I64),
    }
}

fn fold_inputs(c: &Case) -> Vec<(u128, u128)> {
    (0..6).map(|k| c.inputs[(k * 2654435761usize) % c.inputs.len()]).collect()
}

fn module(cs: &[Case]) -> String {
    let mut ir = String::new();
    for c in cs {
        let (p, r) = sig(c);
        let tail = if matches!(c.shape, Shape::Returns | Shape::ReturnsI64) { "" } else { "  return r\n" };
        writeln!(ir, "func @{}({p}, {p}) -> {r} export {{\nblock0(a: {p}, b: {p}):\n{}{tail}}}", c.name, c.body).unwrap();
        writeln!(ir, "func @l_{}({p}, {p}) -> {r} local {{\nblock0(a: {p}, b: {p}):\n{}{tail}}}", c.name, c.body).unwrap();
        writeln!(ir, "func @k_{}() -> {r} export {{\nblock0:\n  acc0 = iconst.{r} 0", c.name).unwrap();
        for (n, &(a, b)) in fold_inputs(c).iter().enumerate() {
            writeln!(ir, "{}{}  kr{n} = call @l_{}(ka{n}, kb{n})\n  sh{n} = iconst.{r} 7\n  ro{n} = rotl acc{n}, sh{n}\n  acc{} = bxor ro{n}, kr{n}", const_text(&format!("ka{n}"), p, a), const_text(&format!("kb{n}"), p, b), c.name, n + 1).unwrap();
        }
        writeln!(ir, "  return acc{}\n}}", fold_inputs(c).len()).unwrap();
    }
    ir
}

fn expected(m: &forge::ir::Module, cs: &[Case]) -> Vec<(Vec<Option<u128>>, Option<u128>)> {
    forge_interp::eval::set_x86_nans(common::test_triple().starts_with("x86_64"));
    let val = |t: Type, v: u128| Val::new(t, if t == Type::I128 { v } else { v & u64::MAX as u128 });
    let run = |name: &str, args: &[Val]| match forge_interp::run_outcome(m, m.decls.func_by_name(name).unwrap(), args, 10_000).result {
        Ok(v) => Some(v[0].bits),
        Err(t) if t.is_ub() => None,
        Err(t) => panic!("{name}: trap {t:?}"),
    };
    cs.iter().map(|c| {
        let p = sig(c).0;
        let each = c.inputs.iter().map(|&(a, b)| run(&c.name, &[val(p, a), val(p, b)])).collect();
        let k = if fold_inputs(c).iter().any(|&(a, b)| run(&c.name, &[val(p, a), val(p, b)]).is_none()) { None } else { run(&format!("k_{}", c.name), &[]) };
        (each, k)
    }).collect()
}

fn driver(cs: &[Case], exp: &[(Vec<Option<u128>>, Option<u128>)]) -> String {
    let ctype = |t: Type| if t == Type::I128 { "unsigned __int128" } else { "uint64_t" };
    let lit = |t: Type, v: u128| if t == Type::I128 { format!("(((unsigned __int128){:#x}ull<<64)|{:#x}ull)", (v >> 64) as u64, v as u64) } else { format!("{:#x}ull", v as u64) };
    let mut c = String::from("#include <stdio.h>\n#include <stdint.h>\nstatic int bad;\nstatic void fail(const char *n,int i,unsigned __int128 g,unsigned __int128 w){if(bad++<40)printf(\"MISMATCH %s #%d got %016llx%016llx want %016llx%016llx\\n\",n,i,(unsigned long long)(g>>64),(unsigned long long)g,(unsigned long long)(w>>64),(unsigned long long)w);}\n");
    for (ci, cs_) in cs.iter().enumerate() {
        let (p, r) = sig(cs_);
        let (pc, rc) = (ctype(p), ctype(r));
        writeln!(c, "{rc} {}({pc},{pc}); {rc} k_{}(void);\nstatic void run{ci}(void){{", cs_.name, cs_.name).unwrap();
        let rows: Vec<String> = cs_.inputs.iter().zip(&exp[ci].0).filter_map(|(&(a, b), e)| e.map(|e| format!("{{{},{},{}}}", lit(p, a), lit(p, b), lit(r, e)))).collect();
        if !rows.is_empty() {
            writeln!(c, "  static const struct{{{pc} a,b;{rc} r;}}t[]={{{}}};\n  for(unsigned i=0;i<sizeof t/sizeof t[0];i++){{{rc} g={}(t[i].a,t[i].b);if(g!=t[i].r)fail(\"{}\",i,g,t[i].r);}}", rows.join(","), cs_.name, cs_.name).unwrap();
        }
        if let Some(k) = exp[ci].1 {
            writeln!(c, "  {{{rc} g=k_{}();if(g!={})fail(\"k_{}\",-1,g,{});}}", cs_.name, lit(r, k), cs_.name, lit(r, k)).unwrap();
        }
        c += "}\n";
    }
    c += "int main(void){\n";
    for ci in 0..cs.len() { writeln!(c, "  run{ci}();").unwrap(); }
    c + "  printf(\"done %d\\n\",bad);return 0;\n}\n"
}

fn run_level(opt: forge::OptLevel) {
    require_cc!();
    let cs = cases();
    let ir = module(&cs);
    let m = forge::ir::parse::parse_module(&ir).unwrap_or_else(|e| panic!("parse error: {e}"));
    let exp = expected(&m, &cs);
    let checks: usize = exp.iter().map(|(e, k)| e.iter().flatten().count() + usize::from(k.is_some())).sum();
    assert!(checks > 30_000, "only {checks} checks");
    let out = common::run_opt("torture", &common::win64::c_fixture(&ir), &driver(&cs, &exp), opt);
    assert_eq!(out.trim_end().lines().last(), Some("done 0"), "{opt:?}:\n{out}");
}

#[test] fn torture_o0() { run_level(forge::OptLevel::O0); }
#[test] fn torture_o1() { run_level(forge::OptLevel::O1); }
#[test] fn torture_o2() { run_level(forge::OptLevel::O2); }
#[test] fn torture_o3() { run_level(forge::OptLevel::O3); }
