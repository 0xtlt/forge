//! Constant folding: scalar constants and constant expressions to bits or
//! `symbol + offset`, and global initializers to bytes plus relocations.

use super::error::{LResult, ReasonKind, malformed, unsupported};
use super::ty::{Sc, big_vec, child_offsets, lerr, sc_of, struct_fields};
use crate::ast::{BinaryOp, CastOp, Constant, ConstExpr, GlobalRef, ICmpPred, Type};
use crate::layout::TypeLayouts;

/// A folded scalar constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SV<'a> {
    /// Raw bits: an integer masked to its width, a float's IEEE bits, a
    /// vector's bytes (lane 0 lowest), or a null pointer (0).
    Bits(u128),
    /// The address of a global plus a byte offset.
    Addr { g: GlobalRef<'a>, off: i64 },
    /// The address `to`, minus that of another global, plus a byte offset.
    Diff { to: GlobalRef<'a>, from: GlobalRef<'a>, off: i64 },
}

/// What [`SV::Diff`] is where no relocation can compute it.
pub(super) fn difference<T>() -> LResult<T> {
    unsupported(ReasonKind::RelativePointer, "difference of two addresses")
}

/// Mask of the low `bits` bits.
pub fn mask(bits: u32) -> u128 {
    if bits >= 128 { u128::MAX } else { (1u128 << bits) - 1 }
}

/// Sign-extends the low `bits` bits of `v` to 128 bits.
pub fn sext(v: u128, bits: u32) -> i128 {
    if bits >= 128 || bits == 0 {
        return v as i128;
    }
    let shift = 128 - bits;
    ((v << shift) as i128) >> shift
}

/// Parses an LLVM integer literal (`42`, `-1`, `u0x..`, `s0x..`) to bits masked to `bits`.
pub fn parse_int(text: &str, bits: u32) -> LResult<u128> {
    let v: u128 = if let Some(h) = text.strip_prefix("u0x").or_else(|| text.strip_prefix("s0x")) {
        match u128::from_str_radix(h, 16) {
            Ok(v) => v,
            Err(_) => return unsupported(ReasonKind::ConstantExpr, format!("integer literal {text}")),
        }
    } else if let Some(neg) = text.strip_prefix('-') {
        match neg.parse::<u128>() {
            Ok(v) => v.wrapping_neg(),
            Err(_) => return unsupported(ReasonKind::ConstantExpr, format!("integer literal {text}")),
        }
    } else {
        match text.parse::<u128>() {
            Ok(v) => v,
            Err(_) => return unsupported(ReasonKind::ConstantExpr, format!("integer literal {text}")),
        }
    };
    Ok(v & mask(bits))
}

/// IEEE bits of an LLVM floating-point literal for a value of kind `sc`.
///
/// Up to LLVM 22 a literal is the exact value, in `double` form. LLVM 23 writes
/// the shortest decimal that reads back as the value in the type itself, and
/// the bits of the type otherwise (`f0x`).
pub fn parse_float(text: &str, sc: Sc) -> LResult<u64> {
    let bad = || unsupported(ReasonKind::FloatFormat, format!("floating-point literal {text}"));
    // The bits of the significand and those of the exponent.
    let (mant, exp) = match sc {
        Sc::Double => (52, 11),
        Sc::Float => (23, 8),
        Sc::Half => (10, 5),
        _ => return bad(),
    };
    if let Some(h) = text.strip_prefix("f0x") {
        return match u64::from_str_radix(h, 16) {
            Ok(v) if h.len() == (1 + mant + exp) / 4 => Ok(v),
            _ => bad(),
        };
    }
    if let Some(name) = text.strip_prefix(['+', '-']).filter(|name| name.starts_with(['i', 'n', 'q', 's'])) {
        let quiet = 1u64 << (mant - 1);
        let payload = |digits: &str| digits.strip_suffix(')').and_then(|h| u64::from_str_radix(h, 16).ok()).filter(|p| *p != 0 && *p < quiet);
        let low = match name {
            "inf" => Some(0),
            "qnan" => Some(quiet),
            _ => match name.strip_prefix("nan(0x") {
                Some(digits) => payload(digits).map(|p| quiet | p),
                None => name.strip_prefix("snan(0x").and_then(payload),
            },
        };
        let sign = u64::from(text.starts_with('-')) << (mant + exp);
        return match low {
            Some(low) => Ok(sign | (((1 << exp) - 1) << mant) | low),
            None => bad(),
        };
    }
    if let Some(h) = text.strip_prefix("0xH") {
        return match (sc, u16::from_str_radix(h, 16)) {
            (Sc::Half, Ok(v)) => Ok(u64::from(v)),
            _ => bad(),
        };
    }
    if let Some(h) = text.strip_prefix("0x") {
        // (Also `0xK`, `0xL`, `0xM` and `0xR`, of the types without a kind here.)
        let Ok(v) = u64::from_str_radix(h, 16) else { return bad() };
        return match sc {
            Sc::Double => Ok(v),
            Sc::Float => Ok(u64::from(double_to_float_bits(v))),
            _ => double_to_half_bits(v).map_or_else(bad, |v| Ok(u64::from(v))),
        };
    }
    match sc {
        Sc::Double => text.parse::<f64>().map_or_else(|_| bad(), |v| Ok(v.to_bits())),
        // (Not through `f64`, which would round twice.)
        Sc::Float => text.parse::<f32>().map_or_else(|_| bad(), |v| Ok(u64::from(v.to_bits()))),
        _ => text.parse::<f64>().ok().and_then(|v| double_to_half_bits(v.to_bits())).map_or_else(bad, |v| Ok(u64::from(v))),
    }
}

/// A `float` constant LLVM printed in `double` form: the value is exactly a
/// `float`, and a NaN keeps the top 23 bits of its payload.
fn double_to_float_bits(b: u64) -> u32 {
    let sign = ((b >> 63) as u32) << 31;
    let exp = ((b >> 52) & 0x7ff) as u32;
    let mant = b & ((1 << 52) - 1);
    if exp == 0x7ff {
        return sign | (0xff << 23) | ((mant >> 29) as u32);
    }
    (f64::from_bits(b) as f32).to_bits()
}

/// The `half` nearest to a `double`. None halfway between two of them: `b` may itself
/// be a rounded decimal, which says nothing about the side the literal is on.
fn double_to_half_bits(b: u64) -> Option<u16> {
    let sign = ((b >> 63) as u16) << 15;
    let exp = ((b >> 52) & 0x7ff) as i32;
    let mant = b & ((1 << 52) - 1);
    if exp == 0x7ff {
        return Some(sign | (0x1f << 10) | ((mant >> 42) as u16));
    }
    let e = exp - 1023 + 15;
    if e >= 0x1f {
        return Some(sign | (0x1f << 10));
    }
    // The bits of the significand below those of the result, whose exponent field takes the
    // hidden bit of a normal value.
    let (field, drop) = if e <= 0 { (0, 43 - e) } else { ((e as u64 - 1) << 10, 42) };
    if exp == 0 || drop > 54 {
        return Some(sign);
    }
    let all = mant | (1 << 52);
    let (kept, lost, half) = (all >> drop, all & ((1 << drop) - 1), 1 << (drop - 1));
    // A carry out of the significand is the next exponent, or infinity.
    (lost != half).then(|| sign | (field + kept + u64::from(lost > half)) as u16)
}

/// Decodes the escapes of a `c"..."` string (`\XX` hex pairs and `\\`).
pub fn decode_cstring(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'\\' {
            if i + 1 < b.len() && b[i + 1] == b'\\' {
                out.push(b'\\');
                i += 2;
                continue;
            }
            if i + 2 < b.len()
                && let (Some(h), Some(l)) = ((b[i + 1] as char).to_digit(16), (b[i + 2] as char).to_digit(16))
            {
                out.push((h * 16 + l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    out
}

/// Decodes a symbol name as the lexer gives it (escapes of a quoted name kept).
pub fn decode_name(s: &str) -> String {
    if !s.contains('\\') {
        return s.to_string();
    }
    String::from_utf8_lossy(&decode_cstring(s)).into_owned()
}

fn int_bits(ty: &Type<'_>) -> Option<u32> {
    match ty {
        Type::Int(b) => Some(*b),
        Type::Ptr(_) => Some(64),
        _ => None,
    }
}

/// Folds a scalar (or 64/128-bit vector) constant of type `ty`.
pub fn fold<'a>(layouts: &mut TypeLayouts<'_, '_>, ty: &Type<'a>, c: &Constant<'a>) -> LResult<SV<'a>> {
    let sc = match sc_of(ty)? {
        Some(sc) => sc,
        None => return malformed(format!("aggregate constant {c:?} where a scalar is expected")),
    };
    match c {
        Constant::Int(t) => match sc {
            Sc::Int(bits) => Ok(SV::Bits(parse_int(t, bits)?)),
            Sc::Ptr => Ok(SV::Bits(parse_int(t, 64)?)),
            _ => malformed(format!("integer literal for {ty:?}")),
        },
        Constant::Bool(b) => Ok(SV::Bits(u128::from(*b))),
        Constant::Float(t) if sc == Sc::Quad => {
            // LLVM prints the low 64 bits first. Do not round through a
            // host float, even for NaNs, signed zeros or subnormals.
            match t.strip_prefix("0xL").filter(|h| h.len() <= 32).and_then(|h| u128::from_str_radix(h, 16).ok()) {
                Some(bits) => Ok(SV::Bits(bits.rotate_left(64))),
                None => unsupported(ReasonKind::FloatFormat, format!("binary128 literal {t}")),
            }
        }
        Constant::Float(t) => Ok(SV::Bits(u128::from(parse_float(t, sc)?))),
        Constant::Null | Constant::ZeroInitializer | Constant::Undef | Constant::Poison => Ok(SV::Bits(0)),
        Constant::Global(g) => Ok(SV::Addr { g: *g, off: 0 }),
        Constant::Vector(elems) => {
            let Sc::Vec { elem, .. } = sc else {
                return unsupported(ReasonKind::VectorMask, "<N x i1> constant");
            };
            let ebits = elem.bits();
            let mut v = 0u128;
            for (i, (ety, e)) in elems.iter().enumerate() {
                let SV::Bits(b) = fold(layouts, ety, e)? else {
                    return unsupported(ReasonKind::ConstantExpr, "vector of addresses");
                };
                v |= (b & mask(ebits)) << (i as u32 * ebits);
            }
            Ok(SV::Bits(v))
        }
        Constant::Splat { elem_ty, elem } => {
            let SV::Bits(b) = fold(layouts, elem_ty, elem)? else {
                return unsupported(ReasonKind::ConstantExpr, "splat of an address");
            };
            match sc {
                Sc::Vec { elem, lanes } => {
                    let ebits = elem.bits();
                    Ok(SV::Bits((0..lanes).fold(0u128, |acc, i| acc | ((b & mask(ebits)) << (i * ebits)))))
                }
                Sc::Mask { .. } => unsupported(ReasonKind::VectorMask, "<N x i1> constant"),
                _ => Ok(SV::Bits(b)),
            }
        }
        Constant::CString(_) | Constant::Array(_) | Constant::IntArray(_) | Constant::Struct { .. } => {
            malformed(format!("aggregate constant for scalar type {ty:?}"))
        }
        Constant::BlockAddress { func, block } => match layouts.block_numbers.get(&(*func, *block)) {
            Some(&n) => Ok(SV::Bits(n.into())),
            None => unsupported(ReasonKind::IndirectBranch, "blockaddress"),
        },
        Constant::DsoLocalEquivalent(_) => unsupported(ReasonKind::ConstantExpr, "dso_local_equivalent"),
        Constant::NoCfi(_) => unsupported(ReasonKind::ConstantExpr, "no_cfi"),
        Constant::None => unsupported(ReasonKind::Type, "token none"),
        Constant::InlineAsm(_) => unsupported(ReasonKind::InlineAsm, "inline asm as a value"),
        Constant::Expr(e) => fold_expr(layouts, ty, e),
    }
}

/// Appends the bytes of a vector constant of type `ty` to `out`: the form of
/// a constant too wide for [`SV::Bits`].
pub fn vector_bytes<'a>(layouts: &mut TypeLayouts<'_, '_>, ty: &Type<'a>, c: &Constant<'a>, out: &mut Vec<u8>) -> LResult<()> {
    let (elem, lanes) = match (big_vec(ty), sc_of(ty)?) {
        (Some(v), _) => v,
        (None, Some(Sc::Vec { elem, lanes })) => (elem, lanes),
        _ => return malformed(format!("{ty:?} is not a vector")),
    };
    let size = (elem.bytes() * lanes) as usize;
    let mut lane = |ty: &Type<'a>, c: &Constant<'a>| match fold(layouts, ty, c)? {
        SV::Bits(b) => Ok(b.to_le_bytes()),
        _ => unsupported(ReasonKind::ConstantExpr, "vector of addresses"),
    };
    let n = elem.bytes() as usize;
    match c {
        Constant::ZeroInitializer | Constant::Undef | Constant::Poison | Constant::Null => out.resize(out.len() + size, 0),
        Constant::Vector(elems) if elems.len() == lanes as usize => {
            for (ty, e) in elems {
                out.extend_from_slice(&lane(ty, e)?[..n]);
            }
        }
        Constant::Splat { elem_ty, elem } => {
            let b = lane(elem_ty, elem)?;
            for _ in 0..lanes {
                out.extend_from_slice(&b[..n]);
            }
        }
        Constant::Expr(e) => match &**e {
            ConstExpr::Cast { op: CastOp::BitCast, from_ty, val, .. } if sc_of(from_ty)?.is_some_and(|f| f.store_bytes() as usize == size) => {
                return vector_bytes(layouts, from_ty, val, out);
            }
            _ => return unsupported(ReasonKind::ConstantExpr, "vector constant expression"),
        },
        _ => return malformed(format!("constant for {ty:?}")),
    }
    Ok(())
}

fn fold_expr<'a>(layouts: &mut TypeLayouts<'_, '_>, ty: &Type<'a>, e: &ConstExpr<'a>) -> LResult<SV<'a>> {
    match e {
        ConstExpr::Cast { op, from_ty, val, to_ty } => {
            let v = fold(layouts, from_ty, val)?;
            let from_bits = int_bits(from_ty);
            let to_bits = int_bits(to_ty);
            match (op, v) {
                (CastOp::BitCast | CastOp::AddrSpaceCast, v) => Ok(v),
                (CastOp::PtrToInt | CastOp::IntToPtr, SV::Addr { g, off }) => {
                    if to_bits == Some(64) { Ok(SV::Addr { g, off }) } else { unsupported(ReasonKind::RelativePointer, "truncated address") }
                }
                (CastOp::PtrToInt | CastOp::IntToPtr | CastOp::Trunc | CastOp::ZExt, SV::Bits(b)) => {
                    Ok(SV::Bits(b & mask(to_bits.unwrap_or(128))))
                }
                (CastOp::SExt, SV::Bits(b)) => {
                    let fb = from_bits.unwrap_or(128);
                    Ok(SV::Bits(sext(b, fb) as u128 & mask(to_bits.unwrap_or(128))))
                }
                (CastOp::Trunc, SV::Addr { .. }) => unsupported(ReasonKind::RelativePointer, "truncated address"),
                // The low half of the difference: a 32-bit relative reference.
                (CastOp::Trunc, SV::Diff { .. }) if to_bits == Some(32) => Ok(v),
                (_, SV::Diff { .. }) => difference(),
                (_, SV::Addr { .. }) => unsupported(ReasonKind::ConstantExpr, format!("{} of an address", op.as_str())),
                (op, SV::Bits(b)) => fold_fp_cast(*op, from_ty, to_ty, b),
            }
        }
        ConstExpr::GetElementPtr { base_ty, ptr_ty, ptr, indices, .. } => {
            if !matches!(ptr_ty, Type::Ptr(0)) {
                return unsupported(ReasonKind::ConstantExpr, "vector getelementptr");
            }
            let base = fold(layouts, ptr_ty, ptr)?;
            let mut idx = Vec::with_capacity(indices.len());
            for (ity, ic) in indices {
                let Some(bits) = int_bits(ity) else {
                    return unsupported(ReasonKind::ConstantExpr, "vector getelementptr index");
                };
                match fold(layouts, ity, ic)? {
                    SV::Bits(b) => {
                        let v = sext(b, bits);
                        let Ok(v) = i64::try_from(v) else {
                            return unsupported(ReasonKind::ConstantExpr, "getelementptr index out of range");
                        };
                        idx.push(v);
                    }
                    _ => return unsupported(ReasonKind::ConstantExpr, "address as a getelementptr index"),
                }
            }
            let off = layouts.gep_const_offset(base_ty, &idx).map_err(lerr)?;
            Ok(match base {
                SV::Bits(b) => SV::Bits((b as i128).wrapping_add(i128::from(off)) as u128 & mask(64)),
                SV::Addr { g, off: o } => SV::Addr { g, off: o.wrapping_add(off) },
                SV::Diff { .. } => return difference(),
            })
        }
        ConstExpr::Binary { op, ty: bty, lhs, rhs } => {
            let bits = match int_bits(bty) {
                Some(b) => b,
                None => return unsupported(ReasonKind::ConstantExpr, format!("{} on {bty:?}", op.as_str())),
            };
            let l = fold(layouts, bty, lhs)?;
            let r = fold(layouts, bty, rhs)?;
            match (op, l, r) {
                (_, SV::Bits(a), SV::Bits(b)) => fold_int_binary(*op, bits, a, b),
                (BinaryOp::Add, SV::Addr { g, off }, SV::Bits(b)) | (BinaryOp::Add, SV::Bits(b), SV::Addr { g, off }) if bits == 64 => {
                    Ok(SV::Addr { g, off: off.wrapping_add(sext(b, 64) as i64) })
                }
                (BinaryOp::Sub, SV::Addr { g, off }, SV::Bits(b)) if bits == 64 => {
                    Ok(SV::Addr { g, off: off.wrapping_sub(sext(b, 64) as i64) })
                }
                (BinaryOp::Sub, SV::Addr { g: g1, off: o1 }, SV::Addr { g: g2, off: o2 }) if g1 == g2 => {
                    Ok(SV::Bits((o1.wrapping_sub(o2) as i128 as u128) & mask(bits)))
                }
                (BinaryOp::Sub, SV::Addr { g: to, off: o1 }, SV::Addr { g: from, off: o2 }) if bits == 64 => {
                    Ok(SV::Diff { to, from, off: o1.wrapping_sub(o2) })
                }
                (BinaryOp::Add, SV::Diff { to, from, off }, SV::Bits(b)) | (BinaryOp::Add, SV::Bits(b), SV::Diff { to, from, off }) => {
                    Ok(SV::Diff { to, from, off: off.wrapping_add(sext(b, bits) as i64) })
                }
                (_, SV::Diff { .. }, _) | (_, _, SV::Diff { .. }) => difference(),
                _ => unsupported(ReasonKind::ConstantExpr, format!("{} of an address", op.as_str())),
            }
        }
        ConstExpr::ICmp { pred, ty: cty, lhs, rhs } => {
            let l = fold(layouts, cty, lhs)?;
            let r = fold(layouts, cty, rhs)?;
            let bits = int_bits(cty).unwrap_or(64);
            match (l, r) {
                (SV::Bits(a), SV::Bits(b)) => Ok(SV::Bits(u128::from(icmp(*pred, bits, a, b)))),
                _ => unsupported(ReasonKind::ConstantExpr, "icmp of an address"),
            }
        }
        ConstExpr::Select { cond_ty, cond, true_ty, true_val, false_ty, false_val } => {
            match fold(layouts, cond_ty, cond)? {
                SV::Bits(c) if c & 1 != 0 => fold(layouts, true_ty, true_val),
                SV::Bits(_) => fold(layouts, false_ty, false_val),
                _ => unsupported(ReasonKind::ConstantExpr, "select on an address"),
            }
        }
        ConstExpr::ExtractElement { vec_ty, vec, idx_ty, idx } => {
            let Some(Sc::Vec { elem, lanes }) = sc_of(vec_ty)? else {
                return unsupported(ReasonKind::ConstantExpr, "extractelement");
            };
            let (SV::Bits(v), SV::Bits(i)) = (fold(layouts, vec_ty, vec)?, fold(layouts, idx_ty, idx)?) else {
                return unsupported(ReasonKind::ConstantExpr, "extractelement of an address");
            };
            let i = (i as u32) % lanes.max(1);
            let _ = ty;
            Ok(SV::Bits((v >> (i * elem.bits())) & mask(elem.bits())))
        }
        other => unsupported(ReasonKind::ConstantExpr, format!("{other:?}").chars().take(80).collect::<String>()),
    }
}

fn fold_fp_cast(op: CastOp, from_ty: &Type<'_>, to_ty: &Type<'_>, b: u128) -> LResult<SV<'static>> {
    let f = |ty: &Type<'_>, b: u128| -> Option<f64> {
        match ty {
            Type::Float => Some(f64::from(f32::from_bits(b as u32))),
            Type::Double => Some(f64::from_bits(b as u64)),
            _ => None,
        }
    };
    let to_float = |ty: &Type<'_>, x: f64| -> Option<u128> {
        match ty {
            Type::Float => Some(u128::from((x as f32).to_bits())),
            Type::Double => Some(u128::from(x.to_bits())),
            _ => None,
        }
    };
    let r = match op {
        CastOp::FPExt | CastOp::FPTrunc => f(from_ty, b).and_then(|x| to_float(to_ty, x)),
        CastOp::SIToFP => match (from_ty, to_ty) {
            (Type::Int(bits), _) => to_float(to_ty, sext(b, *bits) as f64),
            _ => None,
        },
        CastOp::UIToFP => to_float(to_ty, b as f64),
        _ => None,
    };
    match r {
        Some(v) => Ok(SV::Bits(v)),
        None => unsupported(ReasonKind::ConstantExpr, format!("{} constant expression", op.as_str())),
    }
}

fn icmp(pred: ICmpPred, bits: u32, a: u128, b: u128) -> bool {
    let (sa, sb) = (sext(a, bits), sext(b, bits));
    match pred {
        ICmpPred::Eq => a == b,
        ICmpPred::Ne => a != b,
        ICmpPred::Ugt => a > b,
        ICmpPred::Uge => a >= b,
        ICmpPred::Ult => a < b,
        ICmpPred::Ule => a <= b,
        ICmpPred::Sgt => sa > sb,
        ICmpPred::Sge => sa >= sb,
        ICmpPred::Slt => sa < sb,
        ICmpPred::Sle => sa <= sb,
    }
}

fn fold_int_binary(op: BinaryOp, bits: u32, a: u128, b: u128) -> LResult<SV<'static>> {
    let m = mask(bits);
    let sh = (b as u32) % bits.max(1);
    let v = match op {
        BinaryOp::Add => a.wrapping_add(b),
        BinaryOp::Sub => a.wrapping_sub(b),
        BinaryOp::Mul => a.wrapping_mul(b),
        BinaryOp::And => a & b,
        BinaryOp::Or => a | b,
        BinaryOp::Xor => a ^ b,
        BinaryOp::Shl => a << sh,
        BinaryOp::LShr => a >> sh,
        BinaryOp::AShr => (sext(a, bits) >> sh) as u128,
        BinaryOp::UDiv if b != 0 => a / b,
        BinaryOp::URem if b != 0 => a % b,
        BinaryOp::SDiv if b != 0 => sext(a, bits).wrapping_div(sext(b, bits)) as u128,
        BinaryOp::SRem if b != 0 => sext(a, bits).wrapping_rem(sext(b, bits)) as u128,
        _ => return unsupported(ReasonKind::ConstantExpr, format!("constant {}", op.as_str())),
    };
    Ok(SV::Bits(v & m))
}

/// The address of a global in an initializer.
#[derive(Debug, Clone, Copy)]
pub struct ImageReloc<'a> {
    pub offset: u32,
    pub target: GlobalRef<'a>,
    pub addend: i64,
    /// Four bytes, with the distance from the field ([`forge_ir::DataReloc::rel32`]).
    pub rel32: bool,
}

/// Bytes and relocations of a global initializer.
pub struct Image<'a> {
    pub bytes: Vec<u8>,
    pub relocs: Vec<ImageReloc<'a>>,
    /// The global the initializer is of: what its relative references are from.
    of: GlobalRef<'a>,
}

/// Lays out the initializer `c`, of type `ty`, of the global `of` (`None`: zero-initialized).
pub fn image<'a>(layouts: &mut TypeLayouts<'_, '_>, of: GlobalRef<'a>, ty: &Type<'a>, c: Option<&Constant<'a>>) -> LResult<Image<'a>> {
    let size = layouts.size_of(ty).map_err(lerr)?;
    let Ok(size) = usize::try_from(size) else {
        return unsupported(ReasonKind::Type, "global too large");
    };
    if size > (1 << 31) {
        return unsupported(ReasonKind::Type, "global larger than 2 GiB");
    }
    let mut img = Image { bytes: vec![0; size], relocs: Vec::new(), of };
    if let Some(c) = c {
        write(layouts, ty, c, 0, &mut img, 0)?;
    }
    Ok(img)
}

fn write<'a>(layouts: &mut TypeLayouts<'_, '_>, ty: &Type<'a>, c: &Constant<'a>, off: usize, img: &mut Image<'a>, depth: usize) -> LResult<()> {
    if depth > 128 {
        return unsupported(ReasonKind::ConstantExpr, "initializer nesting too deep");
    }
    if matches!(c, Constant::ZeroInitializer | Constant::Null | Constant::Undef | Constant::Poison) {
        return Ok(());
    }
    // Packed flags such as Zig's syscall clobbers can have a wide storage
    // type even when the initializer fits in the low 128 bits. The image
    // starts zeroed, including the rest of the integer and any padding.
    if let (Type::Int(129..), Constant::Int(text)) = (ty, c)
        && let Ok(low) = text.parse::<u128>()
    {
        let Some(dst) = img.bytes.get_mut(off..off + 16) else { return malformed("initializer overflows its global") };
        dst.copy_from_slice(&low.to_le_bytes());
        return Ok(());
    }
    let sc = sc_of(ty)?;
    if big_vec(ty).is_some() || sc.and_then(Sc::vec_bits).is_some_and(|b| b > 128) {
        let mut bytes = Vec::new();
        vector_bytes(layouts, ty, c, &mut bytes)?;
        let Some(dst) = img.bytes.get_mut(off..off + bytes.len()) else { return malformed("initializer overflows its global") };
        dst.copy_from_slice(&bytes);
        return Ok(());
    }
    if let Some(sc) = sc {
        let n = sc.store_bytes() as usize;
        if matches!(sc, Sc::Mask { .. }) {
            return unsupported(ReasonKind::VectorMask, "<N x i1> in an initializer");
        }
        // A vector constant spelled element by element keeps the element order.
        match fold(layouts, ty, c)? {
            SV::Bits(b) => {
                let bytes = b.to_le_bytes();
                if off + n > img.bytes.len() {
                    return malformed("initializer overflows its global");
                }
                img.bytes[off..off + n].copy_from_slice(&bytes[..n]);
            }
            SV::Addr { g, off: addend } => {
                if n != 8 {
                    return unsupported(ReasonKind::RelativePointer, "address in a field narrower than a pointer");
                }
                let Ok(o) = u32::try_from(off) else {
                    return unsupported(ReasonKind::Type, "relocation offset too large");
                };
                img.relocs.push(ImageReloc { offset: o, target: g, addend, rel32: false });
            }
            SV::Diff { to, from, off: addend } => {
                // Swift's metadata: how far `to` is from the field itself,
                // written as an offset from the global the field is in.
                if n != 4 || from != img.of {
                    return difference();
                }
                let Ok(o) = u32::try_from(off) else {
                    return unsupported(ReasonKind::Type, "relocation offset too large");
                };
                img.relocs.push(ImageReloc { offset: o, target: to, addend: addend.wrapping_add(off as i64), rel32: true });
            }
        }
        return Ok(());
    }
    if let Constant::Expr(_) = c {
        return unsupported(ReasonKind::ConstantExpr, "aggregate constant expression");
    }
    if let Type::Array(len, elem) = ty {
        let stride = layouts.size_of(elem).map_err(lerr)? as usize;
        return match c {
            Constant::CString(s) => {
                let bytes = decode_cstring(s);
                if **elem != Type::Int(8) || bytes.len() as u64 != *len {
                    return malformed("c\"...\" initializer does not match its array type");
                }
                let Some(dst) = img.bytes.get_mut(off..off + bytes.len()) else {
                    return malformed("initializer overflows its global");
                };
                dst.copy_from_slice(&bytes);
                Ok(())
            }
            Constant::Array(elems) if elems.len() as u64 == *len => {
                for (i, (ety, e)) in elems.iter().enumerate() {
                    write(layouts, ety, e, off + i * stride, img, depth + 1)?;
                }
                Ok(())
            }
            Constant::IntArray(ints) if ints.len() as u64 == *len => {
                let n = (ints.bits / 8) as usize;
                // The elements say their type again. Only a module LLVM refuses
                // has another one there: each goes where the array has it.
                if n == stride {
                    let Some(dst) = img.bytes.get_mut(off..off + ints.bytes.len()) else {
                        return malformed("initializer overflows its global");
                    };
                    dst.copy_from_slice(&ints.bytes);
                    return Ok(());
                }
                for (i, e) in ints.bytes.chunks_exact(n).enumerate() {
                    let Some(dst) = img.bytes.get_mut(off + i * stride..off + i * stride + n) else {
                        return malformed("initializer overflows its global");
                    };
                    dst.copy_from_slice(e);
                }
                Ok(())
            }
            Constant::Splat { elem_ty, elem } => {
                for i in 0..*len as usize {
                    write(layouts, elem_ty, elem, off + i * stride, img, depth + 1)?;
                }
                Ok(())
            }
            _ => malformed("initializer does not match its array type"),
        };
    }
    let Some((_, types)) = struct_fields(ty, layouts.named_types())? else {
        return malformed(format!("{ty:?} is not an aggregate"));
    };
    match c {
        Constant::Struct { fields, .. } if fields.len() == types.len() => {
            let offsets = child_offsets(layouts, ty, fields.len())?;
            for ((ety, e), o) in fields.iter().zip(offsets) {
                write(layouts, ety, e, off + o as usize, img, depth + 1)?;
            }
            Ok(())
        }
        _ => malformed("initializer does not match its struct type"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn literals() {
        assert_eq!(parse_int("-1", 8).unwrap(), 0xff);
        assert_eq!(parse_int("-1", 24).unwrap(), 0xff_ffff);
        assert_eq!(parse_int("170141183460469231731687303715884105727", 128).unwrap(), i128::MAX as u128);
        assert_eq!(parse_float("1.000000e+00", Sc::Double).unwrap(), 1f64.to_bits());
        assert_eq!(parse_float("0x3FB99999A0000000", Sc::Float).unwrap(), u64::from(0.1f32.to_bits()));
        assert_eq!(parse_float("0x7FF8000000000000", Sc::Float).unwrap(), u64::from(f32::NAN.to_bits()));
        assert_eq!(parse_float("0xH3C00", Sc::Half).unwrap(), 0x3c00);
        assert!(parse_float("0xK3FFF8000000000000000", Sc::Double).is_err());
        assert_eq!(parse_float("0x3E70000000000000", Sc::Half).unwrap(), 1);
        assert_eq!(parse_float("0x40EFFC0000000000", Sc::Half).unwrap(), 0x7bff);
    }

    #[test]
    fn float_literals_of_llvm_23_are_read_in_their_own_type() {
        // What Clang 23 wrote, with the bits its object has.
        let double = [
            ("+qnan", 0x7ff8_0000_0000_0000), ("-nan(0x5)", 0xfff8_0000_0000_0005), ("+snan(0x4000000000000)", 0x7ff4_0000_0000_0000),
            ("+snan(0x123)", 0x7ff0_0000_0000_0123), ("-inf", 0xfff0_0000_0000_0000), ("f0x3FBF9ADD3746E984", 0x3fbf_9add_3746_e984),
            ("1.000000e-310", 1e-310f64.to_bits()), ("-0.000000e+00", 1 << 63),
        ];
        let float = [
            ("+nan(0x7)", 0x7fc0_0007), ("+snan(0x1)", 0x7f80_0001), ("-snan(0x200000)", 0xffa0_0000), ("+nan(0x3FFFFF)", 0x7fff_ffff),
            ("f0x3EAAAAAB", 0x3eaa_aaab), ("1.000000e-01", 0x3dcc_cccd), ("1.401300e-45", 1), ("+inf", 0x7f80_0000),
        ];
        let half = [
            ("+nan(0x3)", 0x7e03), ("3.300780e-01", 0x3548), ("6.550400e+04", 0x7bff), ("5.960460e-08", 1), ("+inf", 0x7c00),
            ("2.048000e+03", 0x6800), ("1.235010e-04", 0x080c), ("9.997550e-02", 0x2e66), ("f0x3C01", 0x3c01), ("-1.000000e+00", 0xbc00),
        ];
        for (sc, cases) in [(Sc::Double, &double[..]), (Sc::Float, &float), (Sc::Half, &half)] {
            for (text, bits) in cases {
                assert_eq!(parse_float(text, sc).unwrap(), *bits, "{text}");
            }
        }
        // Halfway between two floats once rounded to a double, and just above it.
        assert_eq!(parse_float("1.00000005960464477539062500000000001e+00", Sc::Float).unwrap(), 0x3f80_0001);
        // The bits of another type, a NaN that is an infinity, a payload over the quiet bit, a
        // decimal between two halves, and what is no number.
        let refused = [
            ("f0x3C00", Sc::Float), ("f0x3FF0000000000000", Sc::Half), ("f0x3FFF8000000000000000", Sc::Double), ("+snan(0x0)", Sc::Double),
            ("+nan(0x400000)", Sc::Float), ("1.000488281250000e+00", Sc::Half), ("+nan", Sc::Double), ("-infinity", Sc::Double),
        ];
        for (text, sc) in refused {
            assert!(parse_float(text, sc).is_err(), "{text}");
        }
        assert_eq!(decode_cstring("a\\0Ab\\5C\\00"), b"a\nb\\\0");
        assert_eq!(decode_name("\\01_fopen"), "\u{1}_fopen");
        assert_eq!(double_to_half_bits(1f64.to_bits()), Some(0x3c00));
        assert_eq!(double_to_half_bits(5.960464477539063e-8f64.to_bits()), Some(1));
    }
}
