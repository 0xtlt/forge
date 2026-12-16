//! Every scalar opcode on every type, compiled and run on hardware, compared
//! with the reference semantics in `common/reference.rs`.
//!
//! Each test function has the C signature `uint64_t f(uint64_t a, uint64_t b)`;
//! narrow integer operands are produced by `trunc` (so their registers carry
//! garbage in the upper bits, exercising the narrow-int invariant) and float
//! operands by `bitcast`. Binary ops are also tested with a constant second
//! operand to cover immediate forms.

mod common;

use common::reference as rf;
use forge::ir::*;

const INTS: &[Type] = &[Type::I8, Type::I16, Type::I32, Type::I64];
const FLOATS: &[Type] = &[Type::F32, Type::F64];

#[derive(Clone)]
enum Case {
    Unary(UnaryOp, Type, Type),
    Binary(BinaryOp, Type, Option<u64>),
    Icmp(IntCC, Type, Option<u64>),
    /// icmp fused into a branch
    IcmpBr(IntCC, Type, Option<u64>),
    /// icmp fused into a select
    IcmpSel(IntCC, Type),
    Fcmp(FloatCC, Type),
    FcmpBr(FloatCC, Type),
    Overflow(OverflowOp, Type, usize),
    /// overflow flag fused into a branch
    OverflowBr(OverflowOp, Type),
    /// overflow flag selecting a constant (`saturating_sub`); `true`: the
    /// constant is the second operand
    OverflowSel(OverflowOp, Type, u64, bool),
    /// the flag added to the value (a carry, `cinc`); `true`: added to `b`
    OverflowInc(OverflowOp, Type, bool),
    /// one compare for a select and an add of its zero-extension
    IcmpSelInc(IntCC, Type),
    /// one compare for a select and a branch
    IcmpSelBr(IntCC, Type),
    /// one float compare for an integer select and an add of its extension
    FcmpSelInc(FloatCC, Type),
    /// one float compare for a select and a branch
    FcmpSelBr(FloatCC, Type),
}

struct Gen {
    ir: String,
    n: usize,
}

impl Gen {
    /// Code that turns i64 parameter `src` into a value of `ty` named `dst`.
    fn unpack(&self, src: &str, dst: &str, ty: Type) -> String {
        match ty {
            Type::I64 => format!("  {dst} = band {src}, {src}\n"),
            Type::I8 | Type::I16 | Type::I32 => format!("  {dst} = trunc.{ty} {src}\n"),
            Type::F64 => format!("  {dst} = bitcast.f64 {src}\n"),
            Type::F32 => format!("  {dst}t = trunc.i32 {src}\n  {dst} = bitcast.f32 {dst}t\n"),
            _ => unreachable!(),
        }
    }
    fn pack(&self, src: &str, ty: Type) -> String {
        self.pack_as(src, ty, "r")
    }
    /// `pack` with its own value names (`{tag}z`, `{tag}b`), for a second
    /// return in the same function.
    fn pack_as(&self, src: &str, ty: Type, tag: &str) -> String {
        match ty {
            Type::I64 => format!("  return {src}\n"),
            Type::I8 | Type::I16 | Type::I32 => format!("  {tag}z = uext.i64 {src}\n  return {tag}z\n"),
            Type::F64 => format!("  {tag}b = bitcast.i64 {src}\n  return {tag}b\n"),
            Type::F32 => format!("  {tag}b = bitcast.i32 {src}\n  {tag}z = uext.i64 {tag}b\n  return {tag}z\n"),
            _ => unreachable!(),
        }
    }
    fn konst(ty: Type, name: &str, c: u64) -> String {
        format!("  {name} = iconst.{ty} {}\n", rf::sext(ty, c & ty.mask()))
    }

    fn func(&mut self, case: &Case) -> String {
        let name = format!("c{}", self.n);
        self.n += 1;
        let mut b = format!("func @{name}(i64, i64) -> i64 export {{\nblock0(p0: i64, p1: i64):\n");
        match case {
            Case::Unary(op, from, to) => {
                b += &self.unpack("p0", "a", *from);
                b += &format!("  r = {}.{} a\n", op.name(), to);
                b += &self.pack("r", *to);
            }
            Case::Binary(op, ty, k) => {
                b += &self.unpack("p0", "a", *ty);
                match k {
                    Some(c) => b += &Self::konst(*ty, "b", *c),
                    None => b += &self.unpack("p1", "b", *ty),
                }
                b += &format!("  r = {} a, b\n", op.name());
                b += &self.pack("r", *ty);
            }
            Case::Icmp(cc, ty, k) => {
                b += &self.unpack("p0", "a", *ty);
                match k {
                    Some(c) => b += &Self::konst(*ty, "b", *c),
                    None => b += &self.unpack("p1", "b", *ty),
                }
                b += &format!("  r = icmp {} a, b\n", cc.name());
                b += &self.pack("r", Type::I8);
            }
            Case::IcmpBr(cc, ty, k) => {
                b += &self.unpack("p0", "a", *ty);
                match k {
                    Some(c) => b += &Self::konst(*ty, "b", *c),
                    None => b += &self.unpack("p1", "b", *ty),
                }
                b += &format!(
                    "  r = icmp {} a, b\n  brif r, block1, block2\nblock1:\n  one = iconst.i64 1\n  return one\nblock2:\n  zero = iconst.i64 0\n  return zero\n",
                    cc.name()
                );
            }
            Case::IcmpSel(cc, ty) => {
                b += &self.unpack("p0", "a", *ty);
                b += &self.unpack("p1", "b", *ty);
                b += &format!("  c = icmp {} a, b\n  r = select c, a, b\n", cc.name());
                b += &self.pack("r", *ty);
            }
            Case::Fcmp(cc, ty) => {
                b += &self.unpack("p0", "a", *ty);
                b += &self.unpack("p1", "b", *ty);
                b += &format!("  r = fcmp {} a, b\n", cc.name());
                b += &self.pack("r", Type::I8);
            }
            Case::FcmpBr(cc, ty) => {
                b += &self.unpack("p0", "a", *ty);
                b += &self.unpack("p1", "b", *ty);
                b += &format!(
                    "  r = fcmp {} a, b\n  brif r, block1, block2\nblock1:\n  one = iconst.i64 1\n  return one\nblock2:\n  zero = iconst.i64 0\n  return zero\n",
                    cc.name()
                );
            }
            Case::Overflow(op, ty, which) => {
                b += &self.unpack("p0", "a", *ty);
                b += &self.unpack("p1", "b", *ty);
                b += &format!("  v, f = {} a, b\n", op.name());
                b += &self.pack(if *which == 0 { "v" } else { "f" }, if *which == 0 { *ty } else { Type::I8 });
            }
            Case::OverflowBr(op, ty) => {
                b += &self.unpack("p0", "a", *ty);
                b += &self.unpack("p1", "b", *ty);
                b += &format!(
                    "  v, f = {} a, b\n  brif f, block1, block2\nblock1:\n  one = iconst.i64 1\n  return one\nblock2:\n  zero = iconst.i64 0\n  return zero\n",
                    op.name()
                );
            }
            Case::OverflowSel(op, ty, k, second) => {
                b += &self.unpack("p0", "a", *ty);
                b += &self.unpack("p1", "b", *ty);
                b += &format!("  v, f = {} a, b\n", op.name());
                b += &Self::konst(*ty, "k", *k);
                b += if *second { "  r = select f, v, k\n" } else { "  r = select f, k, v\n" };
                b += &self.pack("r", *ty);
            }
            Case::OverflowInc(op, ty, to_b) => {
                b += &self.unpack("p0", "a", *ty);
                b += &self.unpack("p1", "b", *ty);
                b += &format!("  v, f = {} a, b\n", op.name());
                // (An `i8` flag is added as it is: no extension to fold.)
                let e = if *ty == Type::I8 {
                    "f"
                } else {
                    b += &format!("  e = uext.{ty} f\n");
                    "e"
                };
                b += &if *to_b { format!("  r = iadd {e}, b\n") } else { format!("  r = iadd v, {e}\n") };
                b += &self.pack("r", *ty);
            }
            Case::IcmpSelInc(cc, ty) => {
                b += &self.unpack("p0", "a", *ty);
                b += &self.unpack("p1", "b", *ty);
                b += &format!("  c = icmp {} a, b\n  s = select c, a, b\n", cc.name());
                let e = if *ty == Type::I8 {
                    "c"
                } else {
                    b += &format!("  e = uext.{ty} c\n");
                    "e"
                };
                b += &format!("  r = iadd s, {e}\n");
                b += &self.pack("r", *ty);
            }
            Case::IcmpSelBr(cc, ty) => {
                b += &self.unpack("p0", "a", *ty);
                b += &self.unpack("p1", "b", *ty);
                b += &format!("  c = icmp {} a, b\n  s = select c, a, b\n  brif c, block1, block2\nblock1:\n", cc.name());
                b += &self.pack_as("s", *ty, "t");
                b += &format!("block2:\n  n = bnot.{ty} s\n");
                b += &self.pack_as("n", *ty, "u");
            }
            Case::FcmpSelInc(cc, ty) => {
                b += &self.unpack("p0", "a", *ty);
                b += &self.unpack("p1", "b", *ty);
                b += &format!("  c = fcmp {} a, b\n  s = select c, p0, p1\n  e = uext.i64 c\n  r = iadd s, e\n", cc.name());
                b += &self.pack("r", Type::I64);
            }
            Case::FcmpSelBr(cc, ty) => {
                b += &self.unpack("p0", "a", *ty);
                b += &self.unpack("p1", "b", *ty);
                b += &format!("  c = fcmp {} a, b\n  s = select c, a, b\n  brif c, block1, block2\nblock1:\n", cc.name());
                b += &self.pack_as("s", *ty, "t");
                b += &format!("block2:\n  n = fneg.{ty} s\n");
                b += &self.pack_as("n", *ty, "u");
            }
        }
        b += "}\n";
        self.ir += &b;
        name
    }
}

fn reference(case: &Case, a: u64, b: u64) -> Option<(Type, u64)> {
    Some(match *case {
        Case::Unary(op, from, to) => (to, rf::unary(op, from, to, a)),
        Case::Binary(op, ty, k) => (ty, rf::binary(op, ty, a, k.unwrap_or(b))?),
        Case::Icmp(cc, ty, k) | Case::IcmpBr(cc, ty, k) => (Type::I8, rf::icmp(cc, ty, a, k.unwrap_or(b))),
        Case::IcmpSel(cc, ty) => (ty, if rf::icmp(cc, ty, a, b) != 0 { a } else { b }),
        Case::Fcmp(cc, ty) | Case::FcmpBr(cc, ty) => (Type::I8, rf::fcmp(cc, ty, a, b)),
        Case::Overflow(op, ty, w) => {
            let (v, f) = rf::overflow(op, ty, a, b);
            if w == 0 { (ty, v) } else { (Type::I8, f) }
        }
        Case::OverflowBr(op, ty) => (Type::I8, rf::overflow(op, ty, a, b).1),
        Case::OverflowSel(op, ty, k, second) => {
            let (v, f) = rf::overflow(op, ty, a, b);
            let k = rf::mask(ty, k);
            (ty, if (f != 0) != second { k } else { v })
        }
        Case::OverflowInc(op, ty, to_b) => {
            let (v, f) = rf::overflow(op, ty, a, b);
            (ty, rf::binary(BinaryOp::Iadd, ty, if to_b { b } else { v }, f)?)
        }
        Case::IcmpSelInc(cc, ty) => {
            let c = rf::icmp(cc, ty, a, b);
            (ty, rf::binary(BinaryOp::Iadd, ty, if c != 0 { a } else { b }, c)?)
        }
        Case::IcmpSelBr(cc, ty) => {
            let c = rf::icmp(cc, ty, a, b) != 0;
            let s = rf::mask(ty, if c { a } else { b });
            (ty, if c { s } else { rf::unary(UnaryOp::Bnot, ty, ty, s) })
        }
        Case::FcmpSelInc(cc, ty) => {
            let c = rf::fcmp(cc, ty, a, b);
            (Type::I64, (if c != 0 { a } else { b }).wrapping_add(c))
        }
        Case::FcmpSelBr(cc, ty) => {
            let c = rf::fcmp(cc, ty, a, b) != 0;
            let s = if c { a } else { b };
            (ty, if c { s } else { rf::unary(UnaryOp::Fneg, ty, ty, s) })
        }
    })
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn int_values() -> Vec<u64> {
    let mut v = vec![
        0, 1, 2, 3, 7, 8, 15, 16, 31, 32, 33, 63, 64, 100, 127, 128, 200, 255, 256, 0x7fff, 0x8000, 0xffff, 0x10000,
        0x7fff_ffff, 0x8000_0000, 0xffff_ffff, 0x1_0000_0000, i64::MAX as u64, i64::MIN as u64, u64::MAX,
    ];
    for x in v.clone() {
        v.push(x.wrapping_neg());
    }
    v.extend([0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210, 0xdead_beef, 0x5555_5555_5555_5555, 0x8080_8080]);
    v.sort();
    v.dedup();
    v
}

fn float_values(ty: Type) -> Vec<u64> {
    let xs: &[f64] = &[
        0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 1.5, 2.5, -2.5, 3.5, 0.1, 100.25, -127.5, 127.9, 128.0, -128.0, -129.0, 255.5,
        256.0, 32767.5, -32769.0, 65535.9, 65536.0, 2147483647.0, 2147483648.0, -2147483649.0, 4294967295.5, 4294967296.0,
        9.223_372_036_854_776e18, -9.223_372_036_854_776e18, 1.8446744073709552e19, 3.0e19, -3.0e19, 1e300, -1e-300, 1e-40,
        f64::INFINITY, f64::NEG_INFINITY, f64::NAN, f64::MAX, f64::MIN_POSITIVE,
    ];
    xs.iter().map(|&x| rf::fbits_of(ty, x)).collect()
}

/// Inputs for a case: (a, b) pairs, with garbage in the upper bits of
/// narrow integer operands.
fn inputs(case: &Case, rng: &mut Rng) -> Vec<(u64, u64)> {
    let (aty, bty) = match *case {
        Case::Unary(_, from, _) => (from, from),
        Case::Binary(_, t, _) | Case::Icmp(_, t, _) | Case::IcmpBr(_, t, _) | Case::IcmpSel(_, t) => (t, t),
        Case::Fcmp(_, t) | Case::FcmpBr(_, t) | Case::FcmpSelInc(_, t) | Case::FcmpSelBr(_, t) => (t, t),
        Case::Overflow(_, t, _) | Case::OverflowBr(_, t) | Case::OverflowSel(_, t, _, _) | Case::OverflowInc(_, t, _) => (t, t),
        Case::IcmpSelInc(_, t) | Case::IcmpSelBr(_, t) => (t, t),
    };
    let pool = |t: Type| if t.is_float() { float_values(t) } else { int_values() };
    let (pa, pb) = (pool(aty), pool(bty));
    let garbage = |t: Type, v: u64, r: u64| if t.is_int() && t.bits() < 64 { (v & t.mask()) | (r & !t.mask()) } else { v };
    let mut out = Vec::new();
    let n = if matches!(case, Case::Unary(..)) { pa.len() } else { 48 };
    for k in 0..n {
        let a = if matches!(case, Case::Unary(..)) { pa[k] } else { pa[(rng.next() % pa.len() as u64) as usize] };
        let b = pb[(rng.next() % pb.len() as u64) as usize];
        out.push((garbage(aty, a, rng.next()), garbage(bty, b, rng.next())));
    }
    // A few equal pairs (comparisons, min/max).
    for k in 0..6 {
        let a = pa[(k * 7) % pa.len()];
        out.push((garbage(aty, a, rng.next()), garbage(bty, a, rng.next())));
    }
    out
}

fn cases() -> Vec<Case> {
    use BinaryOp::*;
    use UnaryOp::*;
    let mut v = Vec::new();
    for &t in INTS {
        for op in [Ineg, Bnot, Clz, Ctz, Popcnt, Bswap, Bitrev] {
            v.push(Case::Unary(op, t, t));
        }
        for &t2 in INTS {
            if t2.bits() > t.bits() {
                v.push(Case::Unary(Sext, t, t2));
                v.push(Case::Unary(Uext, t, t2));
            }
            if t2.bits() < t.bits() {
                v.push(Case::Unary(Trunc, t, t2));
            }
        }
        for &f in FLOATS {
            v.push(Case::Unary(SToF, t, f));
            v.push(Case::Unary(UToF, t, f));
            v.push(Case::Unary(FToSSat, f, t));
            v.push(Case::Unary(FToUSat, f, t));
        }
        for op in BinaryOp::ALL.iter().copied().filter(|o| !o.is_float() && !o.is_vector_only()) {
            v.push(Case::Binary(op, t, None));
        }
        let consts: &[u64] = &[0, 1, 3, 5, 8, 31, 255, 4095, 4096, 0x0100_0000, 0xff00, u64::MAX, (-4095i64) as u64, 0x5555_5555_5555_5555, 0x0000_0000_ffff_0000, 0x1234_5678_9abc_def0];
        for &c in consts {
            for op in [Iadd, Isub, Imul, Band, Bor, Bxor, Ishl, Ushr, Sshr, Rotl, Rotr, Udiv, Sdiv, Urem, Srem, Smin, Umax] {
                v.push(Case::Binary(op, t, Some(c)));
            }
        }
        for &cc in IntCC::ALL {
            v.push(Case::Icmp(cc, t, None));
            v.push(Case::IcmpBr(cc, t, None));
            v.push(Case::IcmpSel(cc, t));
            v.push(Case::IcmpSelInc(cc, t));
            v.push(Case::IcmpSelBr(cc, t));
            for c in [0u64, 1, 100, 4095, 4096, u64::MAX, 0x8000_0000, (-5i64) as u64] {
                v.push(Case::Icmp(cc, t, Some(c)));
                v.push(Case::IcmpBr(cc, t, Some(c)));
            }
        }
        for &op in OverflowOp::ALL {
            v.push(Case::Overflow(op, t, 0));
            v.push(Case::Overflow(op, t, 1));
            v.push(Case::OverflowBr(op, t));
            for k in [0, u64::MAX] {
                v.push(Case::OverflowSel(op, t, k, false));
                v.push(Case::OverflowSel(op, t, k, true));
            }
            v.push(Case::OverflowInc(op, t, false));
            v.push(Case::OverflowInc(op, t, true));
        }
    }
    for &t in FLOATS {
        for op in [Fneg, Fabs, Sqrt, Floor, Ceil, FTrunc, Nearest, Round] {
            v.push(Case::Unary(op, t, t));
        }
        for op in BinaryOp::ALL.iter().copied().filter(|o| o.is_float()) {
            v.push(Case::Binary(op, t, None));
        }
        for &cc in FloatCC::ALL {
            v.push(Case::Fcmp(cc, t));
            v.push(Case::FcmpBr(cc, t));
            v.push(Case::FcmpSelInc(cc, t));
            v.push(Case::FcmpSelBr(cc, t));
        }
        v.push(Case::Unary(Bitcast, t, t.as_int()));
    }
    v.push(Case::Unary(FPromote, Type::F32, Type::F64));
    v.push(Case::Unary(FDemote, Type::F64, Type::F32));
    v
}

#[test]
fn all_scalar_ops() {
    require_cc!();
    let cases = cases();
    let mut g = Gen { ir: String::new(), n: 0 };
    let mut names = Vec::new();
    for c in &cases {
        names.push(g.func(c));
    }
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let mut calls: Vec<(usize, u64, u64, Type, u64)> = Vec::new();
    for (k, c) in cases.iter().enumerate() {
        for (a, b) in inputs(c, &mut rng) {
            if let Some((ty, want)) = reference(c, a, b) {
                calls.push((k, a, b, ty, want));
            }
        }
    }
    let mut csrc = String::from("#include <stdio.h>\n#include <stdint.h>\ntypedef uint64_t (*fn)(uint64_t, uint64_t);\n");
    for n in &names {
        csrc += &format!("uint64_t {n}(uint64_t, uint64_t);\n");
    }
    csrc += "static const fn fns[] = {";
    for n in &names {
        csrc += n;
        csrc += ",";
    }
    csrc += "};\nstatic const struct { unsigned f; uint64_t a, b; } calls[] = {\n";
    for (k, a, b, _, _) in &calls {
        csrc += &format!("{{{k},{a:#x}ull,{b:#x}ull}},\n");
    }
    csrc += "};\nint main(void) {\n  for (unsigned i = 0; i < sizeof calls / sizeof calls[0]; i++)\n    printf(\"%llx\\n\", (unsigned long long)fns[calls[i].f](calls[i].a, calls[i].b));\n  return 0;\n}\n";
    let out = common::run("ops", &g.ir, &csrc);
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines.len(), calls.len());
    let mut failures = Vec::new();
    for (i, (k, a, b, ty, want)) in calls.iter().enumerate() {
        let got = u64::from_str_radix(lines[i], 16).unwrap();
        if !rf::same(*ty, got, *want) || (ty.is_int() && got & !ty.mask() != 0) {
            failures.push(format!("{} ({}) a={a:#x} b={b:#x}: got {got:#x} want {want:#x}", names[*k], describe(&cases[*k])));
        }
    }
    if !failures.is_empty() {
        let n = failures.len();
        failures.truncate(60);
        panic!("{n} failures (of {} calls, {} functions):\n{}", calls.len(), cases.len(), failures.join("\n"));
    }
    eprintln!("{} functions, {} calls OK", cases.len(), calls.len());
}

fn describe(c: &Case) -> String {
    match c {
        Case::Unary(op, f, t) => format!("{} {f}->{t}", op.name()),
        Case::Binary(op, t, k) => format!("{} {t} k={k:?}", op.name()),
        Case::Icmp(cc, t, k) => format!("icmp {} {t} k={k:?}", cc.name()),
        Case::IcmpBr(cc, t, k) => format!("icmp-br {} {t} k={k:?}", cc.name()),
        Case::IcmpSel(cc, t) => format!("icmp-select {} {t}", cc.name()),
        Case::Fcmp(cc, t) => format!("fcmp {} {t}", cc.name()),
        Case::FcmpBr(cc, t) => format!("fcmp-br {} {t}", cc.name()),
        Case::Overflow(op, t, w) => format!("{} {t} result {w}", op.name()),
        Case::OverflowBr(op, t) => format!("{} {t} br", op.name()),
        Case::OverflowSel(op, t, k, second) => format!("{} {t} select k={k:#x} second={second}", op.name()),
        Case::OverflowInc(op, t, to_b) => format!("{} {t} + flag to_b={to_b}", op.name()),
        Case::IcmpSelInc(cc, t) => format!("icmp {} {t} select + inc", cc.name()),
        Case::IcmpSelBr(cc, t) => format!("icmp {} {t} select + br", cc.name()),
        Case::FcmpSelInc(cc, t) => format!("fcmp {} {t} select + inc", cc.name()),
        Case::FcmpSelBr(cc, t) => format!("fcmp {} {t} select + br", cc.name()),
    }
}
