//! Differential torture of single operations against the reference
//! interpreter: every integer operation at every width (i128 included),
//! overflow-flag operations, comparisons, unary bit operations, switches
//! with negative / sparse / dense cases, float arithmetic, comparisons and
//! rounding, and every int <-> float conversion. Each operation is one
//! exported function, called by a C driver on edge-case and random inputs at
//! run time; a second function per operation applies it to compile-time
//! constants so the optimizer's constant folding is checked against the
//! interpreter too. Compiled at -O0..-O3.
//!
//! Operands and results travel as `i64` (or `i128`) so the C side needs no
//! knowledge of the narrow types' ABI extension rules; NaN results are
//! canonicalized (payloads differ between targets by design).

mod common;

use forge::ir::Type;
use forge_interp::Val;
use std::fmt::Write;

const INT_TYS: [Type; 5] = [Type::I8, Type::I16, Type::I32, Type::I64, Type::I128];
const CANON_NAN64: u64 = 0x7ff8_0000_0000_0000;

fn edge_u128() -> Vec<u128> {
    let mut v = vec![
        0,
        1,
        2,
        3,
        5,
        7,
        8,
        0x7f,
        0x80,
        0xff,
        0x7fff,
        0x8000,
        0xffff,
        0x7fff_ffff,
        0x8000_0000,
        0xffff_ffff,
        0x7fff_ffff_ffff_ffff,
        0x8000_0000_0000_0000,
        u64::MAX as u128,
        1 << 64,
        i128::MAX as u128,
        i128::MIN as u128,
        u128::MAX,
        u128::MAX - 1,
        u128::MAX - 6,
        63,
        64,
        65,
        127,
        128,
    ];
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..10 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let a = s;
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        v.push((a as u128) << 64 | s as u128);
        v.push((a >> (s % 64)) as u128);
        v.push((!(a >> (s % 64))) as i64 as i128 as u128);
    }
    v
}

fn edge_f64() -> Vec<f64> {
    vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        -0.5,
        1.5,
        2.5,
        -2.5,
        0.49999999999999994,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MIN_POSITIVE,
        5e-324,
        -5e-324,
        f64::MAX,
        f64::MIN,
        127.5,
        128.0,
        -128.5,
        -129.0,
        255.9,
        256.0,
        32767.5,
        -32769.0,
        65535.5,
        2147483647.5,
        2147483648.0,
        -2147483649.0,
        4294967295.5,
        4294967296.0,
        9.223372036854775e18,
        9.223372036854776e18,
        -9.223372036854776e18,
        -9.223372036854778e18,
        1.8446744073709552e19,
        1.7014118346046923e38,
        -1.7014118346046923e38,
        3.402823669209385e38,
        3.4028235e38,
        1e300,
        16777217.0,
        9007199254740993.0,
        -7.75,
        1e-40,
    ]
}

/// One operation under test: an exported `@name(a, b) -> r` working on the
/// wire types, and the interpreter-side arguments of each test input.
struct Case {
    name: String,
    /// Wire type of both operands and of the result: I64 or I128.
    wire: Type,
    shape: Shape,
    /// The body, from `a`, `b` to `r` (or returning by itself).
    body: String,
    inputs: Vec<(u128, u128)>,
}

#[derive(Clone, Copy, PartialEq)]
enum Shape {
    /// Operands and result on `wire`; the body defines `r`.
    Plain,
    /// A float in an i64 to an integer on `wire`.
    FloatToInt,
    /// An integer on `wire` to a float in an i64.
    IntToFloat,
    /// Operands on `wire`, the body returns an i64 by itself.
    ReturnsI64,
    /// Operands and result on `wire`, the body returns by itself.
    Returns,
}

fn int_name(t: Type) -> &'static str {
    match t {
        Type::I8 => "i8",
        Type::I16 => "i16",
        Type::I32 => "i32",
        Type::I64 => "i64",
        Type::I128 => "i128",
        Type::F32 => "f32",
        Type::F64 => "f64",
        _ => unreachable!(),
    }
}

/// Text taking wire operand `w` to `out` of type `t`.
fn narrow(w: &str, out: &str, t: Type, wire: Type) -> String {
    if t == wire { format!("  {out} = bor {w}, {w}\n") } else { format!("  {out} = trunc.{} {w}\n", int_name(t)) }
}

/// Text widening `v` of type `t` to the wire result `r` (sign-extending, so
/// the high bits are checked too).
fn widen(v: &str, t: Type, wire: Type) -> String {
    if t == wire { format!("  r = bor {v}, {v}\n") } else { format!("  r = sext.{} {v}\n", int_name(wire)) }
}

/// A float result `v` of type `t` as canonical i64 bits in `r`.
fn float_out(v: &str, t: Type) -> String {
    let bits = if t == Type::F32 { format!("  fb = bitcast.i32 {v}\n  fw = uext.i64 fb\n") } else { format!("  fw = bitcast.i64 {v}\n") };
    format!("{bits}  fu = fcmp uno {v}, {v}\n  fc = iconst.i64 {}\n  r = select fu, fc, fw\n", CANON_NAN64 as i64)
}

/// Text taking wire bits `w` (an i64) to a float `out` of type `t`.
fn float_in(w: &str, out: &str, t: Type) -> String {
    if t == Type::F32 { format!("  {out}t = trunc.i32 {w}\n  {out} = bitcast.f32 {out}t\n") } else { format!("  {out} = bitcast.f64 {w}\n") }
}

/// A flag (`i8`) widened to `t`.
fn flag(f: &str, out: &str, t: Type) -> String {
    if t == Type::I8 { format!("  {out} = bor {f}, {f}\n") } else { format!("  {out} = uext.{} {f}\n", int_name(t)) }
}

fn wire_of(t: Type) -> Type {
    if t == Type::I128 { Type::I128 } else { Type::I64 }
}

fn int_pairs(t: Type, all: &[u128]) -> Vec<(u128, u128)> {
    let mask = if t == Type::I128 { u128::MAX } else { (1u128 << t.bits()) - 1 };
    let sext = |v: u128| {
        let v = v & mask;
        let w = wire_of(t);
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

fn cases() -> Vec<Case> {
    let ints = edge_u128();
    let mut cs = Vec::new();
    for &t in &INT_TYS {
        let w = wire_of(t);
        let tn = int_name(t);
        let pairs = int_pairs(t, &ints);
        let pre = format!("{}{}", narrow("a", "x", t, w), narrow("b", "y", t, w));
        for op in [
            "iadd", "isub", "imul", "smulhi", "umulhi", "sdiv", "udiv", "srem", "urem", "band", "bor", "bxor", "ishl", "ushr", "sshr", "rotl",
            "rotr", "smin", "smax", "umin", "umax",
        ] {
            if matches!(op, "smulhi" | "umulhi") && t == Type::I128 {
                continue;
            }
            cs.push(Case { name: format!("{op}_{tn}"), wire: w, shape: Shape::Plain, body: format!("{pre}  z = {op} x, y\n{}", widen("z", t, w)), inputs: pairs.clone() });
        }
        for op in ["uadd", "sadd", "usub", "ssub", "umul", "smul"] {
            let body = format!(
                "{pre}  z, o = {op}_overflow x, y\n{}  oz = bxor z, ow\n  ox = iconst.{tn} 1\n  oy = ishl ow, ox\n  oq = bxor oz, oy\n{}",
                flag("o", "ow", t),
                widen("oq", t, w)
            );
            cs.push(Case { name: format!("{op}_overflow_{tn}"), wire: w, shape: Shape::Plain, body, inputs: pairs.clone() });
        }
        for cc in ["eq", "ne", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge"] {
            // The compare as a value, and as a select between the operands.
            let body = format!("{pre}  c = icmp {cc} x, y\n  s = select c, x, y\n{}  cs = iconst.{tn} 3\n  cv = ishl s, cs\n  z = bxor cv, cw\n{}", flag("c", "cw", t), widen("z", t, w));
            cs.push(Case { name: format!("icmp_{cc}_{tn}"), wire: w, shape: Shape::Plain, body, inputs: pairs.clone() });
        }
        // Compares against constants: zero, the signed and unsigned
        // extremes and their neighbours (the backends turn several of
        // these into sign-bit and zero tests), as a value and as a branch.
        let singles_k: Vec<(u128, u128)> = pairs.iter().map(|&(a, _)| (a, 0)).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
        let bits = t.bits();
        let smin: i128 = if bits == 128 { i128::MIN } else { -(1i128 << (bits - 1)) };
        let smax: i128 = if bits == 128 { i128::MAX } else { (1i128 << (bits - 1)) - 1 };
        for (kn, k) in [("0", 0i128), ("1", 1), ("m1", -1), ("smin", smin), ("smin1", smin.wrapping_add(1)), ("smax", smax), ("smaxm1", smax - 1), ("100", 100)] {
            for cc in ["eq", "ne", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge"] {
                let kt = const_text("kk", t, k as u128 & if t == Type::I128 { u128::MAX } else { u64::MAX as u128 });
                let kt = if t == Type::I128 { kt } else { kt.replace("iconst.i64", &format!("iconst.{tn}")) };
                let body = format!(
                    "{pre}{kt}  c = icmp {cc} x, kk\n{}  brif c, block1, block2\nblock1:\n  one = iconst.{tn} 5\n  s1 = bxor cw, one\n{}  return r1\nblock2:\n  two = iconst.{tn} 9\n  s2 = bxor cw, two\n{}  return r2\n",
                    flag("c", "cw", t),
                    widen("s1", t, w).replace("  r =", "  r1 ="),
                    widen("s2", t, w).replace("  r =", "  r2 =")
                );
                cs.push(Case { name: format!("icmpk_{cc}_{kn}_{tn}"), wire: w, shape: Shape::Returns, body, inputs: singles_k.clone() });
            }
        }
        let singles: Vec<(u128, u128)> = pairs.iter().map(|&(a, _)| (a, 0)).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
        for op in ["ineg", "bnot", "clz", "ctz", "popcnt", "bswap", "bitrev"] {
            if op == "bswap" && t == Type::I8 {
                continue;
            }
            cs.push(Case { name: format!("{op}_{tn}"), wire: w, shape: Shape::Plain, body: format!("{pre}  z = {op}.{tn} x\n{}", widen("z", t, w)), inputs: singles.clone() });
        }
        // Extensions from and truncations to every narrower width.
        for &u in &INT_TYS {
            if u.bits() >= t.bits() {
                continue;
            }
            let un = int_name(u);
            let body = format!(
                "{pre}  n = trunc.{un} x\n  se = sext.{tn} n\n  ze = uext.{tn} n\n  k = iconst.{tn} 1\n  zs = ishl ze, k\n  z = bxor se, zs\n{}",
                widen("z", t, w)
            );
            cs.push(Case { name: format!("ext_{un}_{tn}"), wire: w, shape: Shape::Plain, body, inputs: singles.clone() });
        }
        // Switches: dense around zero (negative cases), sparse, and a range
        // far from zero; each case a distinct constant.
        if t != Type::I128 {
            let max = if t == Type::I64 { i64::MAX } else { (1i64 << (t.bits() - 1)) - 1 };
            let min = -max - 1;
            let sets: [(&str, Vec<i64>); 3] = [
                ("dense", (-6..7).collect()),
                ("sparse", vec![min, -1000, -3, 0, 1, 100, 1000, max].into_iter().filter(|v| *v >= min && *v <= max).collect()),
                ("offset", (0..9).map(|k| (max / 2).wrapping_add(k)).collect()),
            ];
            for (sn, vals) in sets {
                let mut vals = vals;
                vals.sort();
                vals.dedup();
                let mut body = pre.clone();
                body += "  switch x, block1 [";
                body += &vals.iter().enumerate().map(|(k, v)| format!("{v}: block{}", k + 2)).collect::<Vec<_>>().join(", ");
                body += "]\nblock1:\n  d = iconst.i64 -1\n  return d\n";
                for (k, v) in vals.iter().enumerate() {
                    write!(body, "block{}:\n  c{k} = iconst.i64 {}\n  return c{k}\n", k + 2, v.wrapping_mul(31).wrapping_add(k as i64)).unwrap();
                }
                let mut inputs: Vec<(u128, u128)> = singles.clone();
                for v in &vals {
                    for d in [-1i64, 0, 1] {
                        let x = v.wrapping_add(d);
                        if x >= min && x <= max {
                            inputs.push((x as u64 as u128, 0));
                        }
                    }
                }
                inputs.sort();
                inputs.dedup();
                cs.push(Case { name: format!("switch_{sn}_{tn}"), wire: w, shape: Shape::ReturnsI64, body, inputs });
            }
        }
    }
    // Floats.
    let fs = edge_f64();
    for &ft in &[Type::F32, Type::F64] {
        let fname = int_name(ft);
        let bits = |x: f64| if ft == Type::F32 { (x as f32).to_bits() as u128 } else { x.to_bits() as u128 };
        let mut fpairs = Vec::new();
        for (i, &a) in fs.iter().enumerate() {
            for (j, &b) in fs.iter().enumerate() {
                if i < 20 && j < 20 || (i * 5 + j * 11) % 7 == 0 {
                    fpairs.push((bits(a), bits(b)));
                }
            }
        }
        let fsingle: Vec<(u128, u128)> = fs.iter().map(|&a| (bits(a), 0)).collect();
        let pre = format!("{}{}", float_in("a", "x", ft), float_in("b", "y", ft));
        for op in ["fadd", "fsub", "fmul", "fdiv", "fmin", "fmax", "fcopysign"] {
            cs.push(Case { name: format!("{op}_{fname}"), wire: Type::I64, shape: Shape::Plain, body: format!("{pre}  z = {op} x, y\n{}", float_out("z", ft)), inputs: fpairs.clone() });
        }
        for cc in ["eq", "ne", "lt", "le", "gt", "ge", "ord", "uno"] {
            let body = format!("{pre}  c = fcmp {cc} x, y\n  r = uext.i64 c\n");
            cs.push(Case { name: format!("fcmp_{cc}_{fname}"), wire: Type::I64, shape: Shape::Plain, body, inputs: fpairs.clone() });
        }
        for op in ["fneg", "fabs", "sqrt", "floor", "ceil", "ftrunc", "nearest", "round"] {
            cs.push(Case { name: format!("{op}_{fname}"), wire: Type::I64, shape: Shape::Plain, body: format!("{pre}  z = {op}.{fname} x\n{}", float_out("z", ft)), inputs: fsingle.clone() });
        }
        let other = if ft == Type::F32 { Type::F64 } else { Type::F32 };
        let conv = if ft == Type::F32 { "fpromote" } else { "fdemote" };
        cs.push(Case {
            name: format!("{conv}_{fname}"),
            wire: Type::I64,
            shape: Shape::Plain,
            body: format!("{pre}  z = {conv}.{} x\n{}", int_name(other), float_out("z", other)),
            inputs: fsingle.clone(),
        });
        for &t in &INT_TYS {
            let tn = int_name(t);
            let w = wire_of(t);
            for op in ["ftos_sat", "ftou_sat"] {
                // Float in an i64, integer out on the integer's wire type.
                let body = format!("{}  z = {op}.{tn} x\n{}", float_in("a", "x", ft), widen("z", t, w));
                cs.push(Case { name: format!("{op}_{fname}_{tn}"), wire: w, shape: Shape::FloatToInt, body, inputs: fsingle.clone() });
            }
            for op in ["stof", "utof"] {
                let body = format!("{}  z = {op}.{fname} x\n{}", narrow("a", "x", t, w), float_out("z", ft));
                let inputs = int_pairs(t, &ints).into_iter().map(|(a, _)| (a, 0)).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
                cs.push(Case { name: format!("{op}_{tn}_{fname}"), wire: w, shape: Shape::IntToFloat, body, inputs });
            }
        }
    }
    cs
}

/// Signature of a case: (parameter wire type, result wire type).
fn sig(c: &Case) -> (Type, Type) {
    match c.shape {
        Shape::Plain | Shape::Returns => (c.wire, c.wire),
        Shape::FloatToInt => (Type::I64, c.wire),
        Shape::IntToFloat | Shape::ReturnsI64 => (c.wire, Type::I64),
    }
}

fn ctype(t: Type) -> &'static str {
    if t == Type::I128 { "unsigned __int128" } else { "uint64_t" }
}

/// The module: per case `@name(a, b) -> r`, and `@k_name() -> r` folding
/// the case at a few constant inputs (combined into one value).
fn module(cs: &[Case]) -> String {
    let mut ir = String::new();
    for c in cs {
        let (p, r) = sig(c);
        let (pn, rn) = (int_name(p), int_name(r));
        let body = &c.body;
        let tail = if matches!(c.shape, Shape::Returns | Shape::ReturnsI64) { "" } else { "  return r\n" };
        writeln!(ir, "func @{}({pn}, {pn}) -> {rn} export {{\nblock0(a: {pn}, b: {pn}):\n{body}{tail}}}", c.name).unwrap();
        // The folded variant: the same operation on constants, called
        // through a local copy the inliner takes in.
        writeln!(ir, "func @l_{}({pn}, {pn}) -> {rn} local {{\nblock0(a: {pn}, b: {pn}):\n{body}{tail}}}", c.name).unwrap();
        let mut k = format!("func @k_{}() -> {rn} export {{\nblock0:\n  acc0 = iconst.{rn} 0\n", c.name);
        for (n, &(a, b)) in fold_inputs(c).iter().enumerate() {
            write!(k, "{}{}", const_text(&format!("ka{n}"), p, a), const_text(&format!("kb{n}"), p, b)).unwrap();
            write!(k, "  kr{n} = call @l_{}(ka{n}, kb{n})\n  sh{n} = iconst.{rn} 7\n  ro{n} = rotl acc{n}, sh{n}\n  acc{} = bxor ro{n}, kr{n}\n", c.name, n + 1).unwrap();
        }
        writeln!(k, "  return acc{}\n}}", fold_inputs(c).len()).unwrap();
        ir += &k;
    }
    ir
}

fn fold_inputs(c: &Case) -> Vec<(u128, u128)> {
    let n = c.inputs.len();
    (0..6).map(|k| c.inputs[(k * 2654435761usize) % n]).collect()
}

fn const_text(name: &str, t: Type, v: u128) -> String {
    if t == Type::I128 {
        let (lo, hi) = (v as u64 as i64, (v >> 64) as u64 as i64);
        format!(
            "  {name}l = iconst.i64 {lo}\n  {name}h = iconst.i64 {hi}\n  {name}a = uext.i128 {name}l\n  {name}b = uext.i128 {name}h\n  {name}s = iconst.i128 64\n  {name}c = ishl {name}b, {name}s\n  {name} = bor {name}a, {name}c\n"
        )
    } else {
        format!("  {name} = iconst.i64 {}\n", v as u64 as i64)
    }
}

fn val(t: Type, v: u128) -> Val {
    Val::new(t, if t == Type::I128 { v } else { v & u64::MAX as u128 })
}

/// Interpreter results: per case, the expected value of each input (`None`
/// where the input is undefined behaviour, e.g. a division by zero) and of
/// the folded function.
fn expected(m: &forge::ir::Module, cs: &[Case]) -> Vec<(Vec<Option<u128>>, Option<u128>)> {
    forge_interp::eval::set_x86_nans(common::test_triple().starts_with("x86_64"));
    let run = |name: &str, args: &[Val]| -> Option<u128> {
        let id = m.decls.func_by_name(name).unwrap();
        match forge_interp::run_outcome(m, id, args, 10_000).result {
            Ok(v) => Some(v[0].bits),
            Err(t) if t.is_ub() => None,
            Err(t) => panic!("{name}: interpreter trap {t:?}"),
        }
    };
    cs.iter()
        .map(|c| {
            let (p, _) = sig(c);
            let each = c.inputs.iter().map(|&(a, b)| run(&c.name, &[val(p, a), val(p, b)])).collect();
            // A fold whose constants hit undefined behaviour is skipped.
            let k = if fold_inputs(c).iter().any(|&(a, b)| run(&c.name, &[val(p, a), val(p, b)]).is_none()) { None } else { run(&format!("k_{}", c.name), &[]) };
            (each, k)
        })
        .collect()
}

fn c_lit(t: Type, v: u128) -> String {
    if t == Type::I128 { format!("(((unsigned __int128){:#x}ull << 64) | {:#x}ull)", (v >> 64) as u64, v as u64) } else { format!("{:#x}ull", v as u64) }
}

fn driver(cs: &[Case], exp: &[(Vec<Option<u128>>, Option<u128>)]) -> String {
    let mut c = String::from("#include <stdio.h>\n#include <stdint.h>\nstatic int bad;\n");
    c += "static void fail(const char *n, int i, unsigned __int128 got, unsigned __int128 want) { if (bad++ < 40) printf(\"MISMATCH %s #%d got %016llx%016llx want %016llx%016llx\\n\", n, i, (unsigned long long)(got >> 64), (unsigned long long)got, (unsigned long long)(want >> 64), (unsigned long long)want); }\n";
    for (ci, cs_) in cs.iter().enumerate() {
        let (p, r) = sig(cs_);
        let (pc, rc) = (ctype(p), ctype(r));
        writeln!(c, "{rc} {}({pc}, {pc});\n{rc} k_{}(void);", cs_.name, cs_.name).unwrap();
        writeln!(c, "static void run{ci}(void) {{").unwrap();
        let rows: Vec<String> = cs_
            .inputs
            .iter()
            .zip(&exp[ci].0)
            .filter_map(|(&(a, b), e)| e.map(|e| format!("{{{}, {}, {}}}", c_lit(p, a), c_lit(p, b), c_lit(r, e))))
            .collect();
        if !rows.is_empty() {
            writeln!(c, "  static const struct {{ {pc} a, b; {rc} r; }} t[] = {{\n    {}\n  }};", rows.join(",\n    ")).unwrap();
            writeln!(c, "  for (unsigned i = 0; i < sizeof t / sizeof t[0]; i++) {{ {rc} g = {}(t[i].a, t[i].b); if (g != t[i].r) fail(\"{}\", i, g, t[i].r); }}", cs_.name, cs_.name).unwrap();
        }
        if let Some(k) = exp[ci].1 {
            writeln!(c, "  {{ {rc} g = k_{}(); if (g != {}) fail(\"k_{}\", -1, g, {}); }}", cs_.name, c_lit(r, k), cs_.name, c_lit(r, k)).unwrap();
        }
        c += "}\n";
    }
    c += "int main(void) {\n";
    for ci in 0..cs.len() {
        writeln!(c, "  run{ci}();").unwrap();
    }
    c += "  printf(\"done %d\\n\", bad);\n  return 0;\n}\n";
    c
}

fn run_level(opt: forge::OptLevel) {
    if !common::have_cc() {
        eprintln!("skipping: no C compiler");
        return;
    }
    let cs = cases();
    let ir = module(&cs);
    let m = forge::ir::parse::parse_module(&ir).unwrap_or_else(|e| panic!("parse error: {e}"));
    let exp = expected(&m, &cs);
    let checks: usize = exp.iter().map(|(e, k)| e.iter().flatten().count() + k.is_some() as usize).sum();
    assert!(checks > 30_000, "only {checks} checks");
    let out = common::run_opt("torture", &common::win64::c_fixture(&ir), &driver(&cs, &exp), opt);
    assert_eq!(out.trim_end().lines().last(), Some("done 0"), "{opt:?}:\n{out}");
}

#[test]
fn torture_o0() {
    run_level(forge::OptLevel::O0);
}
#[test]
fn torture_o1() {
    run_level(forge::OptLevel::O1);
}
#[test]
fn torture_o2() {
    run_level(forge::OptLevel::O2);
}
#[test]
fn torture_o3() {
    run_level(forge::OptLevel::O3);
}
