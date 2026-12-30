//! `llvm.aarch64.*`: NEON, the cryptographic extensions and CRC-32.

use super::{Call, Lowering, OperandTy, Ops};
use crate::a64_intrinsic::A64_INTRINSIC_PREFIX;
use crate::{BinaryOp, Type, UnaryOp, VecShape};

const V: Type = Type::V128;

/// The name of an `llvm.aarch64.` intrinsic without its group and type
/// suffixes: `neon.vsri.v4i32` is `vsri`. `rest` follows `llvm.aarch64.`.
pub fn base_name(rest: &str) -> &str {
    let rest = rest.strip_prefix("neon.").or_else(|| rest.strip_prefix("crypto.")).unwrap_or(rest);
    rest.split('.').next().unwrap_or("")
}

/// What the intrinsic `base` ([`base_name`]) stands for with these operand
/// and result types (several results for a structured load). `imm` reads an
/// operand that must be a constant.
pub fn lookup(base: &str, args: &[OperandTy], ret: &[OperandTy], imm: &mut dyn FnMut(usize) -> Option<i64>) -> Option<Lowering> {
    if let Some(ops) = lookup_ops(base, args, ret) {
        return Some(Lowering::Ops(ops));
    }
    lookup_call(base, args, ret, imm).map(Lowering::Call)
}

/// [`lookup`] for the intrinsics that are one instruction of their own.
pub fn lookup_call(base: &str, args: &[OperandTy], ret: &[OperandTy], imm: &mut dyn FnMut(usize) -> Option<i64>) -> Option<Call> {
    if let Some((load, opcode, n)) = structured(base) {
        return structured_call(load, opcode, n, args, ret);
    }
    let &[ret] = ret else { return None };
    named(base, args, ret, imm)
        .or_else(|| dot_product(base, args, ret))
        .or_else(|| shift_insert(base, args, ret, imm))
        .or_else(|| encoded(base, args, ret, imm))
        .or_else(|| reciprocal(base, args, ret))
        .or_else(|| fixed_point(base, args, ret, imm))
        .or_else(|| across_float(base, args, ret))
        .or_else(|| pairwise(base, args, ret))
        .or_else(|| pairwise_long(base, args, ret))
}

/// A 64- or 128-bit vector operand.
#[derive(Copy, Clone, PartialEq, Eq)]
struct Vector {
    /// The lanes of the whole register.
    shape: VecShape,
    lanes: u32,
    /// 128 bits wide.
    full: bool,
}

fn vector(ty: OperandTy) -> Option<Vector> {
    let OperandTy::Vector { lanes, .. } = ty else { return None };
    let (shape, full) = ty.shape()?;
    (shape.bits() == 128).then_some(Vector { shape, lanes, full })
}

/// A call to the instruction encoded by `word` (register fields zero) on
/// whole registers; `fields` names the register field of the result and of
/// each operand.
fn raw(word: u32, fields: &str, operands: usize) -> Call {
    let types = "v128".repeat(operands + 1);
    Call::new(format!("{A64_INTRINSIC_PREFIX}raw_{word:08x}_{fields}_{types}"), &[V; 4][..operands], &[V])
}

/// Encoding of the saturating add or subtract of whole registers with
/// `bits`-wide lanes. "Three same": 0 Q U 01110 size 1 Rm opcode 1 Rn Rd.
fn saturating_word(add: bool, signed: bool, bits: u32) -> u32 {
    let opcode = if add { 0b00001 } else { 0b00101 };
    0x4E20_0400 | (u32::from(!signed) << 29) | ((bits.trailing_zeros() - 3) << 22) | (opcode << 11)
}

/// Lane-wise saturating add or subtract of two whole registers with integer
/// lanes of `bits` bits.
pub fn saturating(add: bool, signed: bool, bits: u32) -> Call {
    raw(saturating_word(add, signed, bits), "Dnm", 2)
}

/// Float "three same": 0 Q U 01110 a sz 1 Rm opcode 1 Rn Rd.
fn fused_word(shape: VecShape) -> u32 {
    0x4E20_CC00 | (u32::from(shape == VecShape::F64x2) << 22)
}

/// `x * y + z` per `f32` or `f64` lane of three whole registers, rounded
/// once (`fmla`).
pub fn fused_multiply_add(shape: VecShape) -> Call {
    // The accumulator goes last, as the tied operand.
    raw(fused_word(shape), "Dnmt", 3)
}

/// The instructions with a pseudo-op of their own: `fjcvtzs`, CRC-32, AES,
/// SHA, the 64-bit polynomial multiply and the three-way logic operations.
fn named(base: &str, args: &[OperandTy], ret: OperandTy, imm: &mut dyn FnMut(usize) -> Option<i64>) -> Option<Call> {
    const I: Type = Type::I32;
    // `eor3s.v16i8` / `eor3u.v2i64`, `bcaxs` / `bcaxu`: one instruction each.
    let base = match base {
        "eor3s" | "eor3u" => "eor3",
        "bcaxs" | "bcaxu" => "bcax",
        b => b,
    };
    let is = |o: OperandTy, ty: Type| match o {
        OperandTy::Scalar(t) => t == ty,
        v => ty == V && v.vector_bits() == Some(128),
    };
    if base == "xar" {
        if args.len() != 3 || !is(args[0], V) || !is(args[1], V) || !is(ret, V) || args[2].vector_bits().is_some() {
            return None;
        }
        let n = imm(2).filter(|n| (0..64).contains(n))?;
        return Some(Call::new(format!("{A64_INTRINSIC_PREFIX}xar_{n}"), &[V; 2], &[V]).needs("sha3"));
    }
    let (params, result): (&[Type], Type) = match base {
        "fjcvtzs" => (&[Type::F64], I),
        "crc32b" | "crc32h" | "crc32w" | "crc32cb" | "crc32ch" | "crc32cw" => (&[I, I], I),
        "crc32x" | "crc32cx" => (&[I, Type::I64], I),
        "sha256h" | "sha256h2" | "sha256su1" | "sha1su0" | "sha512h" | "sha512h2" | "sha512su1" | "eor3" | "bcax" => (&[V, V, V], V),
        "sha256su0" | "sha1su1" | "aese" | "aesd" | "sha512su0" | "rax1" => (&[V, V], V),
        "aesmc" | "aesimc" => (&[V], V),
        "sha1c" | "sha1p" | "sha1m" => (&[V, I, V], V),
        "sha1h" => (&[I], I),
        "pmull64" => (&[Type::I64, Type::I64], V),
        _ => return None,
    };
    if args.len() != params.len() || args.iter().zip(params).any(|(&a, &p)| !is(a, p)) || !is(ret, result) {
        return None;
    }
    let call = Call::new(format!("{A64_INTRINSIC_PREFIX}{base}"), params, &[result]);
    Some(if base == "fjcvtzs" { call.needs("jsconv") } else { call })
}

/// The dot products and the 8-bit integer matrix multiply-accumulate.
fn dot_product(base: &str, args: &[OperandTy], ret: OperandTy) -> Option<Call> {
    let matrix = matches!(base, "smmla" | "ummla" | "usmmla");
    if !matrix && !matches!(base, "sdot" | "udot" | "usdot") {
        return None;
    }
    let &[acc, x, y] = args else { return None };
    let (r, acc, x, y) = (vector(ret)?, vector(acc)?, vector(x)?, vector(y)?);
    if r != acc || x != y || r.full != x.full || r.shape != VecShape::I32x4 || x.shape != VecShape::I8x16 || (matrix && !r.full) {
        return None;
    }
    let suffix = match (matrix, r.full) {
        (true, _) => "",
        (false, true) => "_4s",
        (false, false) => "_2s",
    };
    Some(Call::new(format!("{A64_INTRINSIC_PREFIX}{base}{suffix}"), &[V; 3], &[V]))
}

/// Encoding of `sli` / `sri` (shift left/right and insert, immediate).
/// Vector: `0 Q 1 011110 immh immb opcode 1 Rn Rd`.
/// Scalar (64-bit, single lane): `0 1 1 111110 immh immb opcode 1 Rn Rd`.
fn shift_insert_word(left: bool, lane: u32, full: bool, amount: u32) -> u32 {
    let opcode = if left { 0b01010 } else { 0b01000 };
    let imm = if left { lane + amount } else { 2 * lane - amount };
    let scalar = lane == 64 && !full;
    let q = u32::from(full || scalar);
    0x2F00_0400 | (q << 30) | (u32::from(scalar) << 28) | (imm << 16) | (opcode << 11)
}

/// `vsli` and `vsri`: `sli` / `sri` by a constant, the first operand being
/// the one the bits are inserted into. Every integer vector, and `i64`.
fn shift_insert(base: &str, args: &[OperandTy], ret: OperandTy, imm: &mut dyn FnMut(usize) -> Option<i64>) -> Option<Call> {
    let left = match base {
        "vsli" => true,
        "vsri" => false,
        _ => return None,
    };
    let &[into, from, amount] = args else { return None };
    if into != ret || from != ret || amount.vector_bits().is_some() {
        return None;
    }
    let (lane, full) = match ret {
        OperandTy::Scalar(Type::I64) => (64, false),
        v => {
            let v = vector(v)?;
            (v.shape.lane_bits(), v.full)
        }
    };
    if matches!(ret, OperandTy::Vector { lane, .. } if lane.is_float()) {
        return None;
    }
    let amount = imm(2)?;
    let valid = if left { (0..i64::from(lane)).contains(&amount) } else { (1..=i64::from(lane)).contains(&amount) };
    if !valid {
        return None;
    }
    let word = shift_insert_word(left, lane, full, amount as u32);
    // The destination goes last, as the tied operand.
    Some(if lane == 64 && !full {
        const D: Type = Type::F64;
        Call::new(format!("{A64_INTRINSIC_PREFIX}raw_{word:08x}_Dnt_f64f64f64"), &[D; 2], &[D]).order(&[1, 0])
    } else {
        raw(word, "Dnt", 2).order(&[1, 0])
    })
}

/// How the operands and the result of an instruction in [`encoded`] relate.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// Integer lanes, result of the operands' shape.
    Same,
    /// Result lanes half as wide.
    Narrow,
    /// Result lanes twice as wide.
    Long,
    /// Float lanes, result of the operands' shape.
    Float,
    /// Narrowing right shift by a constant (the last operand).
    NarrowShift,
    /// `Same` with the first operand updated in place.
    Accum,
    /// Float operands, integer lanes of the same width (a conversion or the
    /// mask of a comparison).
    FloatToInt,
}

/// Instructions on vectors of one shape (halving and saturating arithmetic,
/// shifts by a vector, absolute values), saturating narrowing (also after a
/// shift by a constant), widening multiply and absolute difference of the
/// low halves, float minimum, maximum and estimates. The arrangement is
/// taken from the vector type.
fn encoded(base: &str, args: &[OperandTy], ret: OperandTy, imm: &mut dyn FnMut(usize) -> Option<i64>) -> Option<Call> {
    // "Three same": 0 Q U 01110 size 1 Rm opcode 1 Rn Rd.
    let three = |u: u32, opcode: u32| 0x0E20_0400 | (u << 29) | (opcode << 11);
    // "Two-register miscellaneous": 0 Q U 01110 size 10000 opcode 10 Rn Rd.
    let two = |u: u32, opcode: u32| 0x0E20_0800 | (u << 29) | (opcode << 12);
    // "Three different", long: 0 0 U 01110 size 1 Rm opcode 00 Rn Rd.
    let long = |u: u32, opcode: u32| 0x0E20_0000 | (u << 29) | (opcode << 12);
    // Float "three same": 0 Q U 01110 a sz 1 Rm opcode 1 Rn Rd.
    let fthree = |u: u32, a: u32, opcode: u32| 0x0E20_0400 | (u << 29) | (a << 23) | (opcode << 11);
    // Shift by immediate: 0 Q U 011110 immh immb opcode 1 Rn Rd.
    let shift = |u: u32, opcode: u32| 0x0F00_0400 | (u << 29) | (opcode << 11);
    // (word, operands, kind, widest operand lane)
    let (word, nargs, kind, max_lane) = match base {
        "shadd" => (three(0, 0b00000), 2, Kind::Same, 32),
        "uhadd" => (three(1, 0b00000), 2, Kind::Same, 32),
        "srhadd" => (three(0, 0b00010), 2, Kind::Same, 32),
        "urhadd" => (three(1, 0b00010), 2, Kind::Same, 32),
        "shsub" => (three(0, 0b00100), 2, Kind::Same, 32),
        "uhsub" => (three(1, 0b00100), 2, Kind::Same, 32),
        "sqadd" => (three(0, 0b00001), 2, Kind::Same, 64),
        "uqadd" => (three(1, 0b00001), 2, Kind::Same, 64),
        "sqsub" => (three(0, 0b00101), 2, Kind::Same, 64),
        "uqsub" => (three(1, 0b00101), 2, Kind::Same, 64),
        "sshl" => (three(0, 0b01000), 2, Kind::Same, 64),
        "ushl" => (three(1, 0b01000), 2, Kind::Same, 64),
        "sqshl" => (three(0, 0b01001), 2, Kind::Same, 64),
        "uqshl" => (three(1, 0b01001), 2, Kind::Same, 64),
        "srshl" => (three(0, 0b01010), 2, Kind::Same, 64),
        "urshl" => (three(1, 0b01010), 2, Kind::Same, 64),
        "sqrshl" => (three(0, 0b01011), 2, Kind::Same, 64),
        "uqrshl" => (three(1, 0b01011), 2, Kind::Same, 64),
        "pmul" => (three(1, 0b10011), 2, Kind::Same, 8),
        "abs" => (two(0, 0b01011), 1, Kind::Same, 64),
        "sqabs" => (two(0, 0b00111), 1, Kind::Same, 64),
        "sqneg" => (two(1, 0b00111), 1, Kind::Same, 64),
        "cls" => (two(0, 0b00100), 1, Kind::Same, 32),
        "sqxtn" => (two(0, 0b10100), 1, Kind::Narrow, 32),
        "uqxtn" => (two(1, 0b10100), 1, Kind::Narrow, 32),
        "sqxtun" => (two(1, 0b10010), 1, Kind::Narrow, 32),
        "smull" => (long(0, 0b1100), 2, Kind::Long, 32),
        "umull" => (long(1, 0b1100), 2, Kind::Long, 32),
        "sqdmull" => (long(0, 0b1101), 2, Kind::Long, 32),
        "sabdl" => (long(0, 0b0111), 2, Kind::Long, 32),
        "uabdl" => (long(1, 0b0111), 2, Kind::Long, 32),
        "pmull" => (long(0, 0b1110), 2, Kind::Long, 8),
        "fmaxnm" => (fthree(0, 0, 0b11000), 2, Kind::Float, 64),
        "fminnm" => (fthree(0, 1, 0b11000), 2, Kind::Float, 64),
        "fmulx" => (fthree(0, 0, 0b11011), 2, Kind::Float, 64),
        "fmax" => (fthree(0, 0, 0b11110), 2, Kind::Float, 64),
        "fmin" => (fthree(0, 1, 0b11110), 2, Kind::Float, 64),
        "frecps" => (fthree(0, 0, 0b11111), 2, Kind::Float, 64),
        "frsqrts" => (fthree(0, 1, 0b11111), 2, Kind::Float, 64),
        "fabd" => (fthree(1, 1, 0b11010), 2, Kind::Float, 64),
        "facge" => (fthree(1, 0, 0b11101), 2, Kind::FloatToInt, 64),
        "facgt" => (fthree(1, 1, 0b11101), 2, Kind::FloatToInt, 64),
        "frecpe" => (0x0EA1_D800, 1, Kind::Float, 64),
        "frsqrte" => (0x2EA1_D800, 1, Kind::Float, 64),
        "sqshrun" => (shift(1, 0b10000), 2, Kind::NarrowShift, 32),
        "sqrshrun" => (shift(1, 0b10001), 2, Kind::NarrowShift, 32),
        "sqshrn" => (shift(0, 0b10010), 2, Kind::NarrowShift, 32),
        "uqshrn" => (shift(1, 0b10010), 2, Kind::NarrowShift, 32),
        "sqrshrn" => (shift(0, 0b10011), 2, Kind::NarrowShift, 32),
        "uqrshrn" => (shift(1, 0b10011), 2, Kind::NarrowShift, 32),
        "rshrn" => (shift(0, 0b10001), 2, Kind::NarrowShift, 32),
        // Float to integer with a rounding mode: 0 Q U 01110 a sz 10000 opcode 10 Rn Rd.
        "fcvtns" => (0x0E21_A800, 1, Kind::FloatToInt, 64),
        "fcvtnu" => (0x2E21_A800, 1, Kind::FloatToInt, 64),
        "fcvtms" => (0x0E21_B800, 1, Kind::FloatToInt, 64),
        "fcvtmu" => (0x2E21_B800, 1, Kind::FloatToInt, 64),
        "fcvtas" => (0x0E21_C800, 1, Kind::FloatToInt, 64),
        "fcvtau" => (0x2E21_C800, 1, Kind::FloatToInt, 64),
        "fcvtps" => (0x0EA1_A800, 1, Kind::FloatToInt, 64),
        "fcvtpu" => (0x2EA1_A800, 1, Kind::FloatToInt, 64),
        "sabd" => (three(0, 0b01110), 2, Kind::Same, 32),
        "uabd" => (three(1, 0b01110), 2, Kind::Same, 32),
        "saba" => (three(0, 0b01111), 3, Kind::Accum, 32),
        "uaba" => (three(1, 0b01111), 3, Kind::Accum, 32),
        // 0 Q 1 01110 size 0 Rm 1000 S 1 Rn Rd
        "sqrdmlah" => (0x2E00_8400, 3, Kind::Accum, 32),
        "sqrdmlsh" => (0x2E00_8C00, 3, Kind::Accum, 32),
        _ => return None,
    };
    if args.len() != nargs {
        return None;
    }
    let r = vector(ret)?;
    let args = if kind == Kind::NarrowShift { &args[..1] } else { args };
    let x = vector(args[0])?;
    if args[1..].iter().any(|&a| a != args[0]) {
        return None;
    }
    let lane = x.shape.lane_bits();
    let float = matches!(kind, Kind::Float | Kind::FloatToInt);
    if x.shape.is_float() != float || r.shape.is_float() != (kind == Kind::Float) || x.lanes < 2 || r.lanes < 2 {
        return None;
    }
    let result_lane = r.shape.lane_bits();
    let ok = match kind {
        Kind::Same | Kind::Accum => {
            lane <= max_lane && r.full == x.full && result_lane == lane && (base.starts_with("sqrdml") <= (lane >= 16))
        }
        // The source lanes are twice the result's: at most 64 bits.
        Kind::Narrow | Kind::NarrowShift => lane <= 2 * max_lane && !r.full && x.full && 2 * result_lane == lane,
        Kind::Long => lane <= max_lane && r.full && !x.full && result_lane == 2 * lane,
        Kind::Float | Kind::FloatToInt => r.full == x.full && result_lane == lane,
    };
    if !ok {
        return None;
    }
    let q = u32::from(matches!(kind, Kind::Same | Kind::Float | Kind::Accum | Kind::FloatToInt) && r.full);
    let word = match kind {
        // sz: 0 for f32 lanes, 1 for f64 lanes.
        Kind::Float | Kind::FloatToInt => word | (q << 30) | (u32::from(lane == 64) << 22),
        // immh:immb = source lane width - shift amount.
        Kind::NarrowShift => {
            let amount = imm(1).filter(|n| (1..=i64::from(lane / 2)).contains(n))?;
            word | ((lane - amount as u32) << 16)
        }
        // The size field is the narrower lane's.
        _ => word | (q << 30) | ((lane.min(result_lane).trailing_zeros() - 3) << 22),
    };
    Some(match (kind, args.len()) {
        // The accumulator goes last, as the tied operand.
        (Kind::Accum, _) => raw(word, "Dnmt", 3).order(&[1, 2, 0]),
        (_, 2) => raw(word, "Dnm", 2),
        _ => raw(word, "Dn", 1),
    })
}

/// The reciprocal estimates and refinement steps of one `f32` or `f64`,
/// which have encodings of their own. (The hardware rounding and special
/// cases stay: these are no divisions.)
fn reciprocal(base: &str, args: &[OperandTy], ret: OperandTy) -> Option<Call> {
    let (word, fields, operands) = match base {
        "frecpe" => (0x5EA1_D800, "Dn", 1),
        "frsqrte" => (0x7EA1_D800, "Dn", 1),
        "frecps" => (0x5E20_FC00, "Dnm", 2),
        "frsqrts" => (0x5EA0_FC00, "Dnm", 2),
        _ => return None,
    };
    let OperandTy::Scalar(ty @ (Type::F32 | Type::F64)) = ret else { return None };
    if args.len() != operands || args.iter().any(|&a| a != ret) {
        return None;
    }
    // sz: 0 for f32, 1 for f64.
    let word = word | (u32::from(ty == Type::F64) << 22);
    let types = ty.to_string().repeat(operands + 1);
    Some(Call::new(format!("{A64_INTRINSIC_PREFIX}raw_{word:08x}_{fields}_{types}"), &[ty; 2][..operands], &[ty]))
}

/// Conversions between floats and integers with `n` fraction bits (the
/// last operand): `scvtf`, `ucvtf`, `fcvtzs` and `fcvtzu` with `#n`.
/// Shift by immediate: 0 Q U 011110 immh immb opcode 1 Rn Rd, where
/// immh:immb is twice the lane width less `n`.
fn fixed_point(base: &str, args: &[OperandTy], ret: OperandTy, imm: &mut dyn FnMut(usize) -> Option<i64>) -> Option<Call> {
    let (word, to_float) = match base {
        "vcvtfxs2fp" => (0x0F00_E400, true),
        "vcvtfxu2fp" => (0x2F00_E400, true),
        "vcvtfp2fxs" => (0x0F00_FC00, false),
        "vcvtfp2fxu" => (0x2F00_FC00, false),
        _ => return None,
    };
    let &[x, OperandTy::Scalar(Type::I32)] = args else { return None };
    let (x, r) = (vector(x)?, vector(ret)?);
    let lane = x.shape.lane_bits();
    if x.lanes < 2 || lane < 32 || x.shape.is_float() == to_float || r.shape.is_float() != to_float {
        return None;
    }
    if r.shape.lane_bits() != lane || r.full != x.full {
        return None;
    }
    let n = imm(1).filter(|n| (1..=i64::from(lane)).contains(n))?;
    Some(raw(word | (u32::from(x.full) << 30) | ((2 * lane - n as u32) << 16), "Dn", 1))
}

/// The largest or smallest lane: `fmaxv`, `fminv`, `fmaxnmv` and `fminnmv`,
/// and on two lanes the pairwise instruction to a scalar. (`Fmax` and `Fmin`
/// across the lanes would treat a signaling NaN as a missing number.)
fn across_float(base: &str, args: &[OperandTy], ret: OperandTy) -> Option<Call> {
    let opcode = match base {
        "fmaxv" => 0xF800,
        "fminv" => 0x0080_F800,
        "fmaxnmv" => 0xC800,
        "fminnmv" => 0x0080_C800,
        _ => return None,
    };
    let &[x] = args else { return None };
    let Vector { shape, full, .. } = vector(x)?;
    let word = match (shape, full) {
        (VecShape::F32x4, true) => 0x6E30_0000,
        (VecShape::F32x4, false) => 0x7E30_0000,
        (VecShape::F64x2, true) => 0x7E70_0000,
        _ => return None,
    };
    let to = shape.lane_ty();
    (ret == OperandTy::Scalar(to))
        .then(|| Call::new(format!("{A64_INTRINSIC_PREFIX}raw_{:08x}_Dn_{to}v128", word | opcode), &[V], &[to]))
}

/// The pairwise operations: one `addp`, `smaxp`, .., `fminnmp`.
fn pairwise(base: &str, args: &[OperandTy], ret: OperandTy) -> Option<Call> {
    // "Three same": 0 Q U 01110 size 1 Rm opcode 1 Rn Rd; for floats bit 23
    // picks min over max and bit 22 is the lane size.
    let (word, float, max_lane) = match base {
        "addp" => (0x0E20_BC00, false, 64),
        "smaxp" => (0x0E20_A400, false, 32),
        "umaxp" => (0x2E20_A400, false, 32),
        "sminp" => (0x0E20_AC00, false, 32),
        "uminp" => (0x2E20_AC00, false, 32),
        "faddp" => (0x2E20_D400, true, 64),
        "fmaxp" => (0x2E20_F400, true, 64),
        "fminp" => (0x2EA0_F400, true, 64),
        "fmaxnmp" => (0x2E20_C400, true, 64),
        "fminnmp" => (0x2EA0_C400, true, 64),
        _ => return None,
    };
    let &[x, y] = args else { return None };
    let v = vector(ret)?;
    let lane = v.shape.lane_bits();
    // No pairwise form takes one lane (`.1d`).
    if x != ret || y != ret || v.shape.is_float() != float || lane > max_lane || v.lanes < 2 {
        return None;
    }
    let size = if float { u32::from(lane == 64) } else { lane.trailing_zeros() - 3 };
    Some(raw(word | (u32::from(v.full) << 30) | (size << 22), "Dnm", 2))
}

/// `uaddlp`, `saddlp`, `uadalp` and `sadalp` as `(signed, accumulating)`,
/// with the types of the operand whose lanes are added and of the result.
fn pairwise_long_parts(base: &str, args: &[OperandTy], ret: OperandTy) -> Option<(bool, bool, Vector, Vector)> {
    let (signed, accumulate) = match base {
        "saddlp" => (true, false),
        "uaddlp" => (false, false),
        "sadalp" => (true, true),
        "uadalp" => (false, true),
        _ => return None,
    };
    let x = match (accumulate, args) {
        (false, &[x]) => x,
        (true, &[acc, x]) if acc == ret => x,
        _ => return None,
    };
    let (x, r) = (vector(x)?, vector(ret)?);
    let ok = !x.shape.is_float() && !r.shape.is_float() && x.full == r.full && r.shape.lane_bits() == 2 * x.shape.lane_bits();
    ok.then_some((signed, accumulate, x, r))
}

/// [`pairwise_long_parts`] on 64-bit vectors, as one instruction that reads
/// only their low half.
fn pairwise_long(base: &str, args: &[OperandTy], ret: OperandTy) -> Option<Call> {
    let (signed, accumulate, x, r) = pairwise_long_parts(base, args, ret)?;
    if r.full {
        return None;
    }
    let opcode = if accumulate { 0b00110 } else { 0b00010 };
    let size = x.shape.lane_bits().trailing_zeros() - 3;
    let word = 0x0E20_0800 | (u32::from(!signed) << 29) | (size << 22) | (opcode << 12);
    Some(if accumulate { raw(word, "Dnt", 2).order(&[1, 0]) } else { raw(word, "Dn", 1) })
}

/// The structured loads and stores of 2 to 4 vectors as `(load, opcode,
/// registers)`. Opcode of "load/store multiple structures": `ld4` 0000,
/// `ld3` 0100, `ld2` 1000; `ld1` of 4, 3, 2 registers 0010, 0110, 1010.
fn structured(base: &str) -> Option<(bool, u32, usize)> {
    Some(match base {
        "ld2" => (true, 0b1000, 2),
        "ld3" => (true, 0b0100, 3),
        "ld4" => (true, 0b0000, 4),
        "ld1x2" => (true, 0b1010, 2),
        "ld1x3" => (true, 0b0110, 3),
        "ld1x4" => (true, 0b0010, 4),
        "st2" => (false, 0b1000, 2),
        "st3" => (false, 0b0100, 3),
        "st4" => (false, 0b0000, 4),
        "st1x2" => (false, 0b1010, 2),
        "st1x3" => (false, 0b0110, 3),
        "st1x4" => (false, 0b0010, 4),
        _ => return None,
    })
}

/// One load or store of `n` consecutive registers of 64 or 128 bits (`full`)
/// with lanes of `lane` bits, de-interleaving or interleaving them by lane.
///
/// `load` gives the registers from the address; a store takes them, then the
/// address.
pub fn structure_access(load: bool, n: usize, lane: u32, full: bool) -> Call {
    let opcode = match n {
        2 => 0b1000,
        3 => 0b0100,
        _ => 0b0000,
    };
    multiple(load, opcode, n, lane, full)
}

/// The "load/store multiple structures" call with these fields.
fn multiple(load: bool, opcode: u32, n: usize, lane: u32, full: bool) -> Call {
    // `.1d` (one 64-bit lane) has no de-interleaving form; with one lane
    // there is nothing to de-interleave and `ld1` of the vectors is the same.
    let opcode = if !full && lane == 64 && opcode & 0b0011 == 0 {
        match n {
            2 => 0b1010,
            3 => 0b0110,
            _ => 0b0010,
        }
    } else {
        opcode
    };
    let word =
        0x0C00_0000 | (u32::from(full) << 30) | (u32::from(load) << 22) | (opcode << 12) | ((lane.trailing_zeros() - 3) << 10);
    let symbol = format!("{A64_INTRINSIC_PREFIX}ldst_{word:08x}");
    if load {
        return Call::new(symbol, &[Type::PTR], &[V; 4][..n]);
    }
    let mut call = Call::new(symbol, &[V; 4][..n], &[]);
    call.params.push(Type::PTR);
    call.operands.push(n as u8);
    call
}

fn structured_call(load: bool, opcode: u32, n: usize, args: &[OperandTy], ret: &[OperandTy]) -> Option<Call> {
    const ADDR: OperandTy = OperandTy::Scalar(Type::PTR);
    let vectors = match (load, args.split_last()?) {
        (true, (&ADDR, [])) => ret,
        (false, (&ADDR, vectors)) if ret.is_empty() => vectors,
        _ => return None,
    };
    if vectors.len() != n || vectors.iter().any(|&v| v != vectors[0]) {
        return None;
    }
    let v = vector(vectors[0])?;
    Some(multiple(load, opcode, n, v.shape.lane_bits(), v.full))
}

/// The intrinsics that plain vector operations express, which the optimizer
/// sees through.
fn lookup_ops(base: &str, args: &[OperandTy], ret: &[OperandTy]) -> Option<Ops> {
    let &[ret] = ret else { return None };
    let x = vector(*args.first()?);
    let op = |name: &str, shape: VecShape| {
        Some(match (name, shape.is_float()) {
            ("umax", false) => BinaryOp::Umax,
            ("smax", false) => BinaryOp::Smax,
            ("umin", false) => BinaryOp::Umin,
            ("smin", false) => BinaryOp::Smin,
            ("add", false) => BinaryOp::Iadd,
            ("fadd", true) => BinaryOp::Fadd,
            ("fmaxnm", true) => BinaryOp::Fmax,
            ("fminnm", true) => BinaryOp::Fmin,
            _ => return None,
        })
    };
    match base {
        "fcvtzs" | "fcvtzu" => {
            let (&[_], x, r) = (args, x?, vector(ret)?) else { return None };
            let op = if base == "fcvtzs" { UnaryOp::FToSSat } else { UnaryOp::FToUSat };
            let ok = matches!(x.shape, VecShape::F32x4 | VecShape::F64x2) && r.shape == x.shape.as_int() && r.full == x.full;
            ok.then_some(Ops::Convert { op, shape: r.shape })
        }
        // Those on 64-bit vectors are in `pairwise`. So are `fmaxnmp` and
        // `fminnmp`: the instruction quiets a signaling NaN where `Fmax` and
        // `Fmin` return the number.
        "umaxp" | "smaxp" | "uminp" | "sminp" | "addp" | "faddp" => {
            let v = x.filter(|v| v.full)?;
            if args.len() != 2 || args[1] != args[0] || ret != args[0] {
                return None;
            }
            Some(Ops::Pairwise { op: op(base.strip_suffix('p')?, v.shape)?, shape: v.shape })
        }
        // The result may be a wider integer than the lanes.
        "umaxv" | "smaxv" | "uminv" | "sminv" | "uaddv" | "saddv" => {
            let (&[_], OperandTy::Scalar(to), Vector { shape, full, .. }) = (args, ret, x?) else { return None };
            let name = if matches!(base, "uaddv" | "saddv") { "add" } else { base.strip_suffix('v')? };
            let lane = shape.lane_ty();
            if to.is_float() != lane.is_float() || to.bits() < lane.bits() {
                return None;
            }
            Some(Ops::Across { op: op(name, shape)?, shape, full, signed: base.starts_with('s'), to })
        }
        "uaddlv" | "saddlv" => {
            let (&[_], OperandTy::Scalar(to), Vector { shape, full, .. }) = (args, ret, x?) else { return None };
            if shape.is_float() || to.is_float() || shape.lane_bits() > 32 || to.bits() < 2 * shape.lane_bits() {
                return None;
            }
            Some(Ops::AcrossLong { shape, full, signed: base == "saddlv", to })
        }
        "faddv" => {
            let (&[_], Vector { shape, full, .. }) = (args, x?) else { return None };
            (shape.is_float() && ret == OperandTy::Scalar(shape.lane_ty())).then_some(Ops::AcrossPairs { shape, full })
        }
        "uaddlp" | "saddlp" | "uadalp" | "sadalp" => {
            let (signed, accumulate, _, r) = pairwise_long_parts(base, args, ret)?;
            r.full.then_some(Ops::PairwiseLong { shape: r.shape, signed, accumulate })
        }
        "umax" | "smax" | "umin" | "smin" => {
            let v = x?;
            // There is no such instruction on 64-bit lanes.
            let ok = v.shape.lane_bits() < 64 && args.len() == 2 && args[1] == args[0] && ret == args[0];
            ok.then_some(Ops::Lanes { op: op(base, v.shape)?, shape: v.shape })
        }
        "sqdmulh" | "sqrdmulh" => {
            let v = x.filter(|v| matches!(v.shape, VecShape::I16x8 | VecShape::I32x4))?;
            let op = if base == "sqdmulh" { BinaryOp::Sqdmulh } else { BinaryOp::Sqrdmulh };
            (args.len() == 2 && args[1] == args[0] && ret == args[0]).then_some(Ops::Lanes { op, shape: v.shape })
        }
        "tbl1" | "tbl2" | "tbl3" | "tbl4" | "tbx1" | "tbx2" | "tbx3" | "tbx4" => {
            const TABLE: OperandTy = OperandTy::Vector { lane: Type::I8, lanes: 16 };
            let extend = base.starts_with("tbx");
            let tables = base.as_bytes()[3] - b'0';
            let (first, rest) = args.split_at_checked(usize::from(extend))?;
            let (&index, given) = rest.split_last()?;
            let ok = given.len() == usize::from(tables)
                && given.iter().all(|&t| t == TABLE)
                && first.iter().all(|&d| d == index)
                && ret == index
                && vector(index)?.shape == VecShape::I8x16;
            ok.then_some(Ops::Table { tables, extend })
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::a64_intrinsic::is_intrinsic;

    const fn v(lane: Type, lanes: u32) -> OperandTy {
        OperandTy::Vector { lane, lanes }
    }
    const B16: OperandTy = v(Type::I8, 16);
    const B8: OperandTy = v(Type::I8, 8);
    const H8: OperandTy = v(Type::I16, 8);
    const H4: OperandTy = v(Type::I16, 4);
    const S4: OperandTy = v(Type::I32, 4);
    const S2: OperandTy = v(Type::I32, 2);
    const F4: OperandTy = v(Type::F32, 4);
    const I32: OperandTy = OperandTy::Scalar(Type::I32);
    const I64: OperandTy = OperandTy::Scalar(Type::I64);

    #[test]
    fn encodings() {
        // Register fields zero: op v0, v0, v0.
        assert_eq!(saturating_word(true, true, 8), 0x4E20_0C00); // sqadd.16b
        assert_eq!(saturating_word(true, false, 8), 0x6E20_0C00); // uqadd.16b
        assert_eq!(saturating_word(false, true, 16), 0x4E60_2C00); // sqsub.8h
        assert_eq!(saturating_word(false, false, 64), 0x6EE0_2C00); // uqsub.2d
        assert_eq!(fused_word(VecShape::F32x4), 0x4E20_CC00); // fmla.4s
        assert_eq!(fused_word(VecShape::F64x2), 0x4E60_CC00); // fmla.2d

        // SLI vector & scalar encodings (register fields zero: sli v0/d0, v0/d0, #imm).
        assert_eq!(shift_insert_word(true, 8, false, 0), 0x2F08_5400); // sli.8b #0
        assert_eq!(shift_insert_word(true, 8, false, 3), 0x2F0B_5400); // sli.8b #3
        assert_eq!(shift_insert_word(true, 8, false, 7), 0x2F0F_5400); // sli.8b #7
        assert_eq!(shift_insert_word(true, 8, true, 0), 0x6F08_5400); // sli.16b #0
        assert_eq!(shift_insert_word(true, 8, true, 5), 0x6F0D_5400); // sli.16b #5
        assert_eq!(shift_insert_word(true, 16, false, 0), 0x2F10_5400); // sli.4h #0
        assert_eq!(shift_insert_word(true, 16, false, 15), 0x2F1F_5400); // sli.4h #15
        assert_eq!(shift_insert_word(true, 16, true, 1), 0x6F11_5400); // sli.8h #1
        assert_eq!(shift_insert_word(true, 32, false, 0), 0x2F20_5400); // sli.2s #0
        assert_eq!(shift_insert_word(true, 32, false, 31), 0x2F3F_5400); // sli.2s #31
        assert_eq!(shift_insert_word(true, 32, true, 12), 0x6F2C_5400); // sli.4s #12
        assert_eq!(shift_insert_word(true, 64, true, 0), 0x6F40_5400); // sli.2d #0
        assert_eq!(shift_insert_word(true, 64, true, 63), 0x6F7F_5400); // sli.2d #63
        assert_eq!(shift_insert_word(true, 64, false, 0), 0x7F40_5400); // sli d0, d0, #0
        assert_eq!(shift_insert_word(true, 64, false, 1), 0x7F41_5400); // sli d0, d0, #1
        assert_eq!(shift_insert_word(true, 64, false, 63), 0x7F7F_5400); // sli d0, d0, #63

        // SRI vector & scalar encodings (register fields zero: sri v0/d0, v0/d0, #imm).
        assert_eq!(shift_insert_word(false, 8, false, 1), 0x2F0F_4400); // sri.8b #1
        assert_eq!(shift_insert_word(false, 8, false, 8), 0x2F08_4400); // sri.8b #8
        assert_eq!(shift_insert_word(false, 8, true, 3), 0x6F0D_4400); // sri.16b #3
        assert_eq!(shift_insert_word(false, 16, false, 1), 0x2F1F_4400); // sri.4h #1
        assert_eq!(shift_insert_word(false, 16, false, 16), 0x2F10_4400); // sri.4h #16
        assert_eq!(shift_insert_word(false, 16, true, 7), 0x6F19_4400); // sri.8h #7
        assert_eq!(shift_insert_word(false, 32, false, 1), 0x2F3F_4400); // sri.2s #1
        assert_eq!(shift_insert_word(false, 32, false, 32), 0x2F20_4400); // sri.2s #32
        assert_eq!(shift_insert_word(false, 32, true, 13), 0x6F33_4400); // sri.4s #13
        assert_eq!(shift_insert_word(false, 64, true, 1), 0x6F7F_4400); // sri.2d #1
        assert_eq!(shift_insert_word(false, 64, true, 64), 0x6F40_4400); // sri.2d #64
        assert_eq!(shift_insert_word(false, 64, false, 1), 0x7F7F_4400); // sri d0, d0, #1
        assert_eq!(shift_insert_word(false, 64, false, 64), 0x7F40_4400); // sri d0, d0, #64
    }

    /// The symbol and operand order of an intrinsic that is one instruction.
    fn call(name: &str, args: &[OperandTy], ret: &[OperandTy], imm: i64) -> Option<(String, Vec<usize>)> {
        let found = lookup(base_name(name), args, ret, &mut |_| Some(imm))?;
        let Lowering::Call(c) = &found else { return None };
        assert!(is_intrinsic(&c.symbol), "`{}` is not a pseudo-op", c.symbol);
        Some((c.symbol.clone(), found.operands().into_iter().map(|(i, _)| i).collect()))
    }

    fn ops(name: &str, args: &[OperandTy], ret: &[OperandTy]) -> Option<Ops> {
        match lookup(base_name(name), args, ret, &mut |_| None)? {
            Lowering::Ops(o) => Some(o),
            l => panic!("{name}: {l:?}"),
        }
    }

    #[test]
    fn base_names() {
        assert_eq!(base_name("neon.vsri.v4i32"), "vsri");
        assert_eq!(base_name("crypto.sha256su0"), "sha256su0");
        assert_eq!(base_name("neon.ld1x2.v16i8.p0"), "ld1x2");
        assert_eq!(base_name("crc32b"), "crc32b");
    }

    #[test]
    fn instructions() {
        let some = |s: &str, o: &[usize]| Some((s.to_string(), o.to_vec()));
        // The operand the bits go into is the tied one.
        assert_eq!(call("neon.vsri.v4i32", &[S4, S4, I32], &[S4], 12), some("__forge_a64_raw_6f344400_Dnt_v128v128v128", &[1, 0]));
        assert_eq!(call("neon.vsli.v8i8", &[B8, B8, I32], &[B8], 3), some("__forge_a64_raw_2f0b5400_Dnt_v128v128v128", &[1, 0]));
        let d = v(Type::I64, 1);
        assert_eq!(call("neon.vsli.v1i64", &[d, d, I32], &[d], 1), some("__forge_a64_raw_7f415400_Dnt_f64f64f64", &[1, 0]));
        for amount in [0, 33] {
            assert_eq!(call("neon.vsri.v4i32", &[S4, S4, I32], &[S4], amount), None);
        }
        assert_eq!(call("neon.uaba.v4i32", &[S4, S4, S4], &[S4], 0), some("__forge_a64_raw_6ea07c00_Dnmt_v128v128v128v128", &[1, 2, 0]));
        assert_eq!(call("neon.uqxtn.v8i8", &[H8], &[B8], 0), some("__forge_a64_raw_2e214800_Dn_v128v128", &[0]));
        assert_eq!(call("neon.umull.v8i16", &[B8, B8], &[H8], 0), some("__forge_a64_raw_2e20c000_Dnm_v128v128v128", &[0, 1]));
        assert_eq!(call("neon.sqrshrn.v4i16", &[S4, I32], &[H4], 16), some("__forge_a64_raw_0f109c00_Dn_v128v128", &[0]));
        assert_eq!(call("neon.umull.v8i16", &[B16, B16], &[H8], 0), None);
        assert_eq!(call("crypto.aese", &[B16, B16], &[B16], 0), some("__forge_a64_aese", &[0, 1]));
        assert_eq!(call("neon.pmull64", &[I64, I64], &[B16], 0), some("__forge_a64_pmull64", &[0, 1]));
        assert_eq!(call("crc32cx", &[I32, I64], &[I32], 0), some("__forge_a64_crc32cx", &[0, 1]));
        assert_eq!(call("neon.udot.v2i32.v8i8", &[S2, B8, B8], &[S2], 0), some("__forge_a64_udot_2s", &[0, 1, 2]));
        assert_eq!(call("neon.uminp.v8i8", &[B8, B8], &[B8], 0), some("__forge_a64_raw_2e20ac00_Dnm_v128v128v128", &[0, 1]));
        assert_eq!(call("neon.uadalp.v4i16.v8i8", &[H4, B8], &[H4], 0), some("__forge_a64_raw_2e206800_Dnt_v128v128v128", &[1, 0]));
        assert_eq!(call("neon.ld4.v16i8.p0", &[I64], &[B16; 4], 0), some("__forge_a64_ldst_4c400000", &[0]));
        assert_eq!(call("neon.st2.v4i16.p0", &[H4, H4, I64], &[], 0), some("__forge_a64_ldst_0c008400", &[0, 1, 2]));
        assert_eq!(call("neon.ld2.v1i64.p0", &[I64], &[d; 2], 0), some("__forge_a64_ldst_0c40ac00", &[0]));
        assert_eq!(call("neon.facge.v4i32.v4f32", &[F4, F4], &[S4], 0), some("__forge_a64_raw_6e20ec00_Dnm_v128v128v128", &[0, 1]));
        assert_eq!(call("neon.vcvtfxs2fp.v4f32.v4i32", &[S4, I32], &[F4], 4), some("__forge_a64_raw_4f3ce400_Dn_v128v128", &[0]));
        assert_eq!(call("neon.vcvtfp2fxu.v4i32.v4f32", &[F4, I32], &[S4], 32), some("__forge_a64_raw_6f20fc00_Dn_v128v128", &[0]));
        assert_eq!(call("neon.vcvtfp2fxu.v4i32.v4f32", &[F4, I32], &[S4], 33), None);
        let f32 = OperandTy::Scalar(Type::F32);
        assert_eq!(call("neon.fmaxv.f32.v4f32", &[F4], &[f32], 0), some("__forge_a64_raw_6e30f800_Dn_f32v128", &[0]));
        assert_eq!(call("neon.fminv.f32.v2f32", &[v(Type::F32, 2)], &[f32], 0), some("__forge_a64_raw_7eb0f800_Dn_f32v128", &[0]));
        assert_eq!(call("neon.fminnmv.f32.v4f32", &[F4], &[f32], 0), some("__forge_a64_raw_6eb0c800_Dn_f32v128", &[0]));
        let f64 = OperandTy::Scalar(Type::F64);
        for (name, args, ty, symbol) in [
            ("neon.frecpe.f32", &[f32][..], f32, "raw_5ea1d800_Dn_f32f32"),
            ("neon.frecpe.f64", &[f64], f64, "raw_5ee1d800_Dn_f64f64"),
            ("neon.frsqrte.f32", &[f32], f32, "raw_7ea1d800_Dn_f32f32"),
            ("neon.frsqrte.f64", &[f64], f64, "raw_7ee1d800_Dn_f64f64"),
            ("neon.frecps.f32", &[f32, f32], f32, "raw_5e20fc00_Dnm_f32f32f32"),
            ("neon.frecps.f64", &[f64, f64], f64, "raw_5e60fc00_Dnm_f64f64f64"),
            ("neon.frsqrts.f32", &[f32, f32], f32, "raw_5ea0fc00_Dnm_f32f32f32"),
            ("neon.frsqrts.f64", &[f64, f64], f64, "raw_5ee0fc00_Dnm_f64f64f64"),
        ] {
            assert_eq!(call(name, args, &[ty], 0), some(&format!("__forge_a64_{symbol}"), &[0, 1][..args.len()]));
        }
        assert_eq!(call("neon.frecpe.v4f32", &[F4], &[F4], 0), some("__forge_a64_raw_4ea1d800_Dn_v128v128", &[0]));
        assert_eq!(call("neon.frecps.f32", &[f32, f64], &[f32], 0), None);
        assert_eq!(call("neon.frecpe.f32", &[f32, f32], &[f32], 0), None);
        assert_eq!(call("neon.frsqrte.f16", &[OperandTy::Scalar(Type::F16)], &[OperandTy::Scalar(Type::F16)], 0), None);
        let xar = lookup("xar", &[B16, B16, I64], &[B16], &mut |_| Some(63)).unwrap();
        assert!(matches!(xar, Lowering::Call(Call { feature: Some("sha3"), .. })));
    }

    #[test]
    fn vector_operations() {
        let max = |full| Ops::Across { op: BinaryOp::Umax, shape: VecShape::I16x8, full, signed: false, to: Type::I32 };
        assert_eq!(ops("neon.umaxv.i32.v8i16", &[H8], &[I32]), Some(max(true)));
        assert_eq!(ops("neon.umaxv.i32.v4i16", &[H4], &[I32]), Some(max(false)));
        assert_eq!(ops("neon.addp.v16i8", &[B16, B16], &[B16]), Some(Ops::Pairwise { op: BinaryOp::Iadd, shape: VecShape::I8x16 }));
        assert_eq!(ops("neon.tbl2.v8i8", &[B16, B16, B8], &[B8]), Some(Ops::Table { tables: 2, extend: false }));
        assert_eq!(ops("neon.tbx1.v16i8", &[B16, B16, B16], &[B16]), Some(Ops::Table { tables: 1, extend: true }));
        assert_eq!(ops("neon.tbl2.v8i8", &[B8, B8, B8], &[B8]), None);
        assert_eq!(
            ops("neon.saddlp.v4i32.v8i16", &[H8], &[S4]),
            Some(Ops::PairwiseLong { shape: VecShape::I32x4, signed: true, accumulate: false })
        );
        assert_eq!(ops("neon.faddv.f32.v4f32", &[F4], &[OperandTy::Scalar(Type::F32)]), Some(Ops::AcrossPairs { shape: VecShape::F32x4, full: true }));
        assert_eq!(ops("neon.umaxv.i32.v4f32", &[F4], &[I32]), None);
        let convert = Ops::Convert { op: UnaryOp::FToSSat, shape: VecShape::I32x4 };
        assert_eq!(ops("neon.fcvtzs.v4i32.v4f32", &[F4], &[S4]), Some(convert));
        assert_eq!(ops("neon.fcvtzs.v2i32.v4f32", &[F4], &[S2]), None);
        assert_eq!(ops("neon.no.such", &[S4], &[S4]), None);
    }
}
