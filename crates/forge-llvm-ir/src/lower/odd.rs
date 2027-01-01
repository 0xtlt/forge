//! Vectors of integers narrower than a byte (`<8 x i3>`, `<16 x i5>`), as Zig's
//! `std.simd` writes them to find or count the true lanes of a mask: a
//! `select` between two of them on a mask, and an `llvm.vector.reduce.*` of
//! the result.
//!
//! Each lane lives in a byte, zero-extended. Truncation from bytes, insertion,
//! shuffling, unsigned comparisons, selects and reductions preserve that
//! invariant. Other uses (a load, a store, a
//! `phi`, arithmetic, a call) goes through [`super::ty::sc_of`], which refuses
//! the type, so the module is left to the real compiler.
//!
//! The same goes for vectors of 192 bits (`<24 x i8>`), which LLVM makes for
//! processors with AVX-512 out of the loads of some fields of a struct: only
//! an `llvm.masked.load` gives one here, and only a `shufflevector` takes it.
//! They live in the low lanes of a register of 256 bits.

use forge_ir::{BinaryOp as FBin, Type as FType, Value};

use super::error::{LResult, ReasonKind, malformed, unsupported};
use super::func::{Fx, LV};
use super::mask::Mask;
use super::ty::{Elem, Sc, sc_of, vec_reg};
use super::wide::Src;
use crate::ast::{Constant, Operand, Type};

/// `(bits, lanes)` of a vector of `iK` lanes, `1 < K < 8`, that fits a
/// vector of bytes Forge has.
pub(crate) fn odd_lanes(ty: &Type<'_>) -> Option<(u32, u32)> {
    match ty {
        Type::Vector { count, scalable: false, elem } => match elem.as_ref() {
            Type::Int(bits @ 2..=7) if matches!(count, 2 | 4 | 8 | 16 | 32 | 64) => Some((*bits, *count)),
            _ => None,
        },
        _ => None,
    }
}

/// The lanes of a vector of 192 bits.
pub(crate) fn partial_lanes(ty: &Type<'_>) -> Option<(Elem, u32)> {
    let Type::Vector { count, scalable: false, elem } = ty else { return None };
    match sc_of(elem) {
        Ok(Some(Sc::Int(bits @ (8 | 16 | 32 | 64)))) if count.checked_mul(bits) == Some(192) => Some((Elem::int(bits), *count)),
        Ok(Some(Sc::Float)) if *count == 6 => Some((Elem::F32, 6)),
        Ok(Some(Sc::Double)) if *count == 3 => Some((Elem::F64, 3)),
        _ => None,
    }
}

impl<'a> Fx<'_, '_, 'a> {
    /// `llvm.masked.load` of `lanes` lanes, 192 bits in all: of a register of
    /// 256 bits, of which the mask leaves out the rest.
    pub(super) fn partial_masked_load(&mut self, (elem, lanes): (Elem, u32), ptr: Value, m: Mask, other: Option<&Operand<'a>>) -> LResult<LV> {
        if !matches!(other, Some(Operand::Const(Constant::ZeroInitializer | Constant::Undef | Constant::Poison))) {
            return unsupported(ReasonKind::WideVector, "llvm.masked.load of 192 bits over another value");
        }
        let m = Mask::Bits(self.mask_bits(m, lanes));
        match self.masked_access(Sc::Vec { elem, lanes: lanes / 3 * 4 }, ptr, m, None, None)? {
            Some(v) => Ok(LV::S(v)),
            None => malformed("llvm.masked.load without a result"),
        }
    }

    /// Lanes `idx` of the vectors `xy` of 192 bits. As many as fit a register.
    pub(super) fn partial_shuffle(&mut self, (elem, lanes): (Elem, u32), xy: [&Operand<'a>; 2], idx: &[Option<u32>]) -> LResult<LV> {
        const BYTES: u32 = 32;
        let eb = elem.bytes();
        if !matches!(idx.len() as u32 * eb, 16 | 32 | 64) {
            return unsupported(ReasonKind::WideVector, format!("shufflevector to <{} x {elem:?}>", idx.len()));
        }
        let mut regs = [None; 2];
        let mut known = [Src::Undef; 2];
        for ((op, reg), known) in xy.into_iter().zip(&mut regs).zip(&mut known) {
            match op {
                Operand::Local(l) => match self.vals.get(l) {
                    Some(&LV::S(v)) if self.b.ty(v) == FType::V256 => *reg = Some(v),
                    _ => return malformed(format!("{l:?} is not of the type it is used with")),
                },
                Operand::Const(Constant::Undef | Constant::Poison) => {}
                Operand::Const(Constant::ZeroInitializer) => *known = Src::Zero,
                _ => return unsupported(ReasonKind::WideVector, format!("constant <{lanes} x {elem:?}>")),
            }
        }
        let out: Vec<Src> = idx
            .iter()
            .flat_map(|s| {
                (0..eb).map(move |k| match *s {
                    Some(s) if regs[(s / lanes) as usize].is_some() => Src::Byte(s / lanes * BYTES + s % lanes * eb + k),
                    Some(s) => known[(s / lanes) as usize],
                    None => Src::Undef,
                })
            })
            .collect();
        let regs = regs.map(|r| r.unwrap_or_else(|| self.zero(FType::V256)));
        Ok(LV::S(self.gather(regs, BYTES, &out)))
    }

    /// The value of an operand of a type of [`odd_lanes`].
    pub(super) fn odd_operand(&mut self, ty: &Type<'a>, op: &Operand<'a>) -> LResult<Value> {
        let Some((bits, lanes)) = odd_lanes(ty) else { return malformed("expected a vector of narrow integers") };
        let reg = vec_reg(lanes * 8);
        match op {
            Operand::Local(l) => match self.vals.get(l) {
                Some(&LV::S(v)) if self.b.ty(v) == reg => Ok(v),
                Some(_) => malformed(format!("{l:?} is not of the type it is used with")),
                None => malformed(format!("use of undefined value {l:?}")),
            },
            Operand::Const(c) => {
                let lane = |c: &Constant<'_>| match c {
                    Constant::Int(t) => t.parse::<i128>().ok().map(|v| (v & ((1 << bits) - 1)) as u8),
                    Constant::ZeroInitializer | Constant::Undef | Constant::Poison => Some(0),
                    _ => None,
                };
                let bytes: Option<Vec<u8>> = match c {
                    Constant::Vector(es) if es.len() == lanes as usize => es.iter().map(|(_, e)| lane(e)).collect(),
                    Constant::Splat { elem, .. } => lane(elem).map(|b| vec![b; lanes as usize]),
                    Constant::ZeroInitializer | Constant::Undef | Constant::Poison => Some(vec![0; lanes as usize]),
                    _ => None,
                };
                let Some(mut bytes) = bytes else {
                    return unsupported(ReasonKind::WideVector, format!("constant <{lanes} x i{bits}>"));
                };
                bytes.resize(reg.bytes() as usize, 0);
                Ok(self.bytes_const(&bytes))
            }
            Operand::Metadata => unsupported(ReasonKind::Other, "metadata operand"),
        }
    }

    /// `select <N x i1> %m, <N x iK> %x, <N x iK> %y`.
    pub(super) fn odd_select(&mut self, cond_ty: &Type<'a>, cond: &Operand<'a>, ty: &Type<'a>, x: &Operand<'a>, y: &Operand<'a>) -> LResult<LV> {
        let Some((_, lanes)) = odd_lanes(ty) else { return malformed("expected a vector of narrow integers") };
        let LV::Mask { m, lanes: n } = self.operand(cond_ty, cond)? else {
            return unsupported(ReasonKind::WideVector, format!("select of <{lanes} x iK> on a scalar"));
        };
        if n != lanes {
            return malformed("select mask and values differ in lanes");
        }
        let (x, y) = (self.odd_operand(ty, x)?, self.odd_operand(ty, y)?);
        Ok(LV::S(self.mask_select(m, lanes, Elem::I8, x, y)))
    }

    /// `llvm.vector.reduce.<op>` of such a vector: an `iK` held in a byte.
    pub(super) fn odd_reduce(&mut self, op: &str, ty: &Type<'a>, val: &Operand<'a>) -> LResult<LV> {
        let Some((bits, lanes)) = odd_lanes(ty) else { return malformed("expected a vector of narrow integers") };
        // The lanes are zero-extended: what does not depend on the bits
        // above the lane's own is right as it is, a sum or a product once
        // cut to them.
        let (f, cut) = match op {
            "add" => (FBin::Iadd, true),
            "mul" => (FBin::Imul, true),
            "and" => (FBin::Band, false),
            "or" => (FBin::Bor, false),
            "xor" => (FBin::Bxor, false),
            "umin" => (FBin::Umin, false),
            "umax" => (FBin::Umax, false),
            _ => return unsupported(ReasonKind::WideVector, format!("llvm.vector.reduce.{op} of <{lanes} x i{bits}>")),
        };
        let v = self.odd_operand(ty, val)?;
        let r = self.reduce_lanes(f, Elem::I8, lanes, v, None)?;
        Ok(LV::S(if cut { self.norm(r, bits) } else { r }))
    }
}
