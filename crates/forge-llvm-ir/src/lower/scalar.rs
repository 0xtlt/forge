//! Arithmetic, comparisons, casts and `select`.
//!
//! An `iN` whose width is not a Forge type lives zero-extended in the next
//! wider one. Operations that only read the low bits run as they are and
//! clear the rest afterwards; those that look at the sign extend it within
//! the container first.

use forge_ir::{BinaryOp as FBin, FloatCC, IntCC, Type as FType, UnaryOp, Value, VecShape};

use super::error::{LResult, ReasonKind, malformed, unsupported};
use super::func::{Fx, LV};
use super::mask::Mask;
use super::ty::{Elem, Sc, big_vec, int_container, scalar_of, sc_of};
use crate::ast::{ArithFlags, BinaryOp, CastOp, FCmpPred, ICmpPred, Operand, Type};

/// How to compute an LLVM float predicate from Forge's: compare with `a`,
/// `or` the compare with `b` if any, invert if `not`.
pub(crate) struct FPred {
    pub a: FloatCC,
    pub b: Option<FloatCC>,
    pub not: bool,
}

pub(crate) fn float_pred(p: FCmpPred) -> Option<FPred> {
    let (a, b, not) = match p {
        FCmpPred::False | FCmpPred::True => return None,
        FCmpPred::Oeq => (FloatCC::Eq, None, false),
        FCmpPred::Ogt => (FloatCC::Gt, None, false),
        FCmpPred::Oge => (FloatCC::Ge, None, false),
        FCmpPred::Olt => (FloatCC::Lt, None, false),
        FCmpPred::Ole => (FloatCC::Le, None, false),
        FCmpPred::One => (FloatCC::Lt, Some(FloatCC::Gt), false),
        FCmpPred::Ord => (FloatCC::Ord, None, false),
        FCmpPred::Ueq => (FloatCC::Lt, Some(FloatCC::Gt), true),
        FCmpPred::Ugt => (FloatCC::Le, None, true),
        FCmpPred::Uge => (FloatCC::Lt, None, true),
        FCmpPred::Ult => (FloatCC::Ge, None, true),
        FCmpPred::Ule => (FloatCC::Gt, None, true),
        FCmpPred::Une => (FloatCC::Ne, None, false),
        FCmpPred::Uno => (FloatCC::Uno, None, false),
    };
    Some(FPred { a, b, not })
}

pub(crate) fn int_cc(p: ICmpPred) -> IntCC {
    match p {
        ICmpPred::Eq => IntCC::Eq,
        ICmpPred::Ne => IntCC::Ne,
        ICmpPred::Ugt => IntCC::Ugt,
        ICmpPred::Uge => IntCC::Uge,
        ICmpPred::Ult => IntCC::Ult,
        ICmpPred::Ule => IntCC::Ule,
        ICmpPred::Sgt => IntCC::Sgt,
        ICmpPred::Sge => IntCC::Sge,
        ICmpPred::Slt => IntCC::Slt,
        ICmpPred::Sle => IntCC::Sle,
    }
}

fn is_signed(p: ICmpPred) -> bool {
    matches!(p, ICmpPred::Sgt | ICmpPred::Sge | ICmpPred::Slt | ICmpPred::Sle)
}

impl<'a> Fx<'_, '_, 'a> {
    /// An integer operation on `iN` values held in their containers.
    pub fn int_binary(&mut self, op: BinaryOp, bits: u32, x: Value, y: Value) -> LResult<Value> {
        let (f, sx, sy, norm) = match op {
            BinaryOp::Add => (FBin::Iadd, false, false, true),
            BinaryOp::Sub => (FBin::Isub, false, false, true),
            BinaryOp::Mul => (FBin::Imul, false, false, true),
            BinaryOp::UDiv => (FBin::Udiv, false, false, false),
            BinaryOp::URem => (FBin::Urem, false, false, false),
            BinaryOp::SDiv => (FBin::Sdiv, true, true, true),
            BinaryOp::SRem => (FBin::Srem, true, true, true),
            BinaryOp::Shl => (FBin::Ishl, false, false, true),
            BinaryOp::LShr => (FBin::Ushr, false, false, false),
            BinaryOp::AShr => (FBin::Sshr, true, false, true),
            BinaryOp::And => (FBin::Band, false, false, false),
            BinaryOp::Or => (FBin::Bor, false, false, false),
            BinaryOp::Xor => (FBin::Bxor, false, false, false),
            BinaryOp::FAdd | BinaryOp::FSub | BinaryOp::FMul | BinaryOp::FDiv | BinaryOp::FRem => {
                return malformed(format!("{} on an integer", op.as_str()));
            }
        };
        let x = if sx { self.sx(x, bits) } else { x };
        let y = if sy { self.sx(y, bits) } else { y };
        let v = self.b.binary(f, x, y);
        Ok(if norm { self.norm(v, bits) } else { v })
    }

    /// A floating-point operation on scalars.
    pub fn float_binary(&mut self, op: BinaryOp, sc: Sc, x: Value, y: Value) -> LResult<Value> {
        let f = match op {
            BinaryOp::FAdd => FBin::Fadd,
            BinaryOp::FSub => FBin::Fsub,
            BinaryOp::FMul => FBin::Fmul,
            BinaryOp::FDiv => FBin::Fdiv,
            BinaryOp::FRem => {
                return Ok(match sc {
                    Sc::Quad => {
                        let name = self.quad_math("fmod")?;
                        self.libcall(&name, &[x, y], FType::F128)
                    }
                    Sc::Double => self.libcall("fmod", &[x, y], FType::F64),
                    Sc::Float => self.libcall("fmodf", &[x, y], FType::F32),
                    _ => {
                        // The remainder of two halves is exact in `half`.
                        let x = self.b.unary(UnaryOp::FPromote, FType::F32, x);
                        let y = self.b.unary(UnaryOp::FPromote, FType::F32, y);
                        let r = self.libcall("fmodf", &[x, y], FType::F32);
                        self.b.unary(UnaryOp::FDemote, FType::F16, r)
                    }
                });
            }
            _ => return malformed(format!("{} on a floating-point value", op.as_str())),
        };
        Ok(self.b.binary(f, x, y))
    }

    pub(super) fn binary(&mut self, op: BinaryOp, flags: ArithFlags, ty: &Type<'a>, lhs: &Operand<'a>, rhs: &Operand<'a>) -> LResult<LV> {
        if super::ty::i128_lanes(ty).is_some() {
            let (LV::Agg(x), LV::Agg(y)) = (self.operand(ty, lhs)?, self.operand(ty, rhs)?) else {
                return malformed("expected i128 lanes");
            };
            let lanes = x.iter().zip(y.iter()).map(|(&a, &b)| self.int_binary(op, 128, a, b)).collect::<LResult<Vec<_>>>()?;
            return Ok(LV::Agg(lanes.into()));
        }
        if big_vec(ty).is_some() {
            return self.big_binary(op, ty, lhs, rhs);
        }
        let sc = scalar_of(ty)?;
        match sc {
            Sc::Mask { lanes } => {
                let (x, y) = (self.operand(ty, lhs)?, self.operand(ty, rhs)?);
                self.mask_binary(op, lanes, x, y)
            }
            Sc::Vec { elem, lanes } => {
                let (x, y) = (self.val(ty, lhs)?, self.val(ty, rhs)?);
                Ok(LV::S(self.vec_binary(op, elem, lanes, x, y)?))
            }
            Sc::Int(bits) => {
                let (x, y) = (self.val(ty, lhs)?, self.val(ty, rhs)?);
                // Clang uses exact division for pointer differences. With no
                // remainder a signed shift also rounds negative inputs correctly.
                if flags.exact
                    && op == BinaryOp::SDiv
                    && bits == 64
                    && let Some(k) = self.b.func.iconst_value(y)
                    && k > 0
                {
                    let shift = self.b.iconst(FType::I64, i64::from(k.trailing_zeros()));
                    let q = self.b.sshr(x, shift);
                    // What is left of the divisor is odd: a multiple of it is
                    // divided by its inverse modulo 2^64 (each step doubles
                    // the low bits that are right, from three).
                    let odd = k >> k.trailing_zeros();
                    let inverse = (0..5).fold(odd, |inv, _| inv.wrapping_mul(2i64.wrapping_sub(odd.wrapping_mul(inv))));
                    return Ok(LV::S(if odd == 1 { q } else { self.b.imul_imm(q, inverse) }));
                }
                let v = self.int_binary(op, bits, x, y)?;
                if flags.nsw && sc.ty().bits() == bits && bits < 64 {
                    self.note_exact(op, v, x, y);
                }
                Ok(LV::S(v))
            }
            Sc::Ptr => malformed(format!("{} on a pointer", op.as_str())),
            _ => {
                let (x, y) = (self.val(ty, lhs)?, self.val(ty, rhs)?);
                Ok(LV::S(self.float_binary(op, sc, x, y)?))
            }
        }
    }

    pub(super) fn fneg(&mut self, ty: &Type<'a>, val: &Operand<'a>) -> LResult<LV> {
        let sc = scalar_of(ty)?;
        let v = self.val(ty, val)?;
        match sc {
            Sc::Vec { elem, lanes } if elem.is_float() => Ok(LV::S(self.vec_unary(UnaryOp::Fneg, elem, lanes, v)?)),
            s if s.is_float() => Ok(LV::S(self.b.unary(UnaryOp::Fneg, s.ty(), v))),
            _ => malformed("fneg on a non-float"),
        }
    }

    pub(super) fn icmp(&mut self, pred: ICmpPred, ty: &Type<'a>, lhs: &Operand<'a>, rhs: &Operand<'a>) -> LResult<LV> {
        let cc = int_cc(pred);
        if let Some((_, lanes)) = super::odd::odd_lanes(ty)
            && !is_signed(pred)
        {
            let (x, y) = (self.odd_operand(ty, lhs)?, self.odd_operand(ty, rhs)?);
            let elem = Elem::I8;
            let v = self.b.vicmp(cc, self.shape(elem, x), x, y);
            return Ok(LV::Mask { m: Mask::Lanes { v, elem }, lanes });
        }
        let sc = scalar_of(ty)?;
        match sc {
            Sc::Int(bits) => {
                let (mut x, mut y) = (self.val(ty, lhs)?, self.val(ty, rhs)?);
                if is_signed(pred) {
                    x = self.sx(x, bits);
                    y = self.sx(y, bits);
                }
                Ok(LV::S(self.b.icmp(cc, x, y)))
            }
            Sc::Ptr => {
                let (x, y) = (self.val(ty, lhs)?, self.val(ty, rhs)?);
                Ok(LV::S(self.b.icmp(cc, x, y)))
            }
            Sc::Vec { elem, lanes } if !elem.is_float() => {
                let (x, y) = (self.val(ty, lhs)?, self.val(ty, rhs)?);
                let v = self.b.vicmp(cc, self.shape(elem, x), x, y);
                Ok(LV::Mask { m: Mask::Lanes { v, elem }, lanes })
            }
            Sc::Mask { .. } => unsupported(ReasonKind::VectorMask, "icmp of <N x i1>"),
            _ => malformed("icmp on floating-point values"),
        }
    }

    /// A scalar float compare with an LLVM predicate.
    pub fn float_cmp(&mut self, pred: FCmpPred, x: Value, y: Value) -> Value {
        let Some(p) = float_pred(pred) else {
            return self.b.iconst(FType::I8, i64::from(pred == FCmpPred::True));
        };
        let mut v = self.b.fcmp(p.a, x, y);
        if let Some(b) = p.b {
            let w = self.b.fcmp(b, x, y);
            v = self.b.bor(v, w);
        }
        if p.not {
            let one = self.b.iconst(FType::I8, 1);
            v = self.b.bxor(v, one);
        }
        v
    }

    pub(super) fn fcmp(&mut self, pred: FCmpPred, ty: &Type<'a>, lhs: &Operand<'a>, rhs: &Operand<'a>) -> LResult<LV> {
        let sc = scalar_of(ty)?;
        let (x, y) = (self.val(ty, lhs)?, self.val(ty, rhs)?);
        match sc {
            Sc::Vec { elem, lanes } if elem.is_float() => self.vec_fcmp(pred, elem, lanes, x, y),
            s if s.is_float() => Ok(LV::S(self.float_cmp(pred, x, y))),
            _ => malformed("fcmp on non-floats"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn select(
        &mut self,
        cond_ty: &Type<'a>,
        cond: &Operand<'a>,
        true_ty: &Type<'a>,
        true_val: &Operand<'a>,
        false_ty: &Type<'a>,
        false_val: &Operand<'a>,
    ) -> LResult<LV> {
        if true_ty != false_ty {
            return malformed("select of two types");
        }
        let c = self.operand(cond_ty, cond)?;
        let x = self.operand(true_ty, true_val)?;
        let y = self.operand(false_ty, false_val)?;
        let vec = match sc_of(true_ty)? {
            Some(Sc::Vec { elem, lanes }) => Some((elem, lanes)),
            _ => None,
        };
        if let LV::Mask { m, lanes } = c {
            let Some((elem, n)) = vec else {
                return unsupported(ReasonKind::VectorMask, "select between <N x i1> values");
            };
            if n != lanes {
                return malformed("select mask and values differ in lanes");
            }
            let (x, y) = (self.single(x)?, self.single(y)?);
            return Ok(LV::S(self.mask_select(m, lanes, elem, x, y)));
        }
        let c = self.single(c)?;
        if vec.is_some() {
            let (x, y) = (self.single(x)?, self.single(y)?);
            return Ok(LV::S(self.vec_select(c, x, y)));
        }
        match (x, y) {
            (LV::Agg(xs), LV::Agg(ys)) => {
                if xs.len() != ys.len() {
                    return malformed("select between different aggregates");
                }
                let mut out = Vec::with_capacity(xs.len());
                for (&x, &y) in xs.iter().zip(ys.iter()) {
                    let wide = self.b.ty(x).is_vector();
                    out.push(if wide { self.vec_select(c, x, y) } else { self.b.select(c, x, y) });
                }
                Ok(LV::Agg(out.into()))
            }
            (LV::Mask { .. }, _) | (_, LV::Mask { .. }) => unsupported(ReasonKind::VectorMask, "select between <N x i1> values"),
            (x, y) => {
                let (x, y) = (self.single(x)?, self.single(y)?);
                Ok(LV::S(self.b.select(c, x, y)))
            }
        }
    }

    /// Notes that `v`, which is `x op y` and does not overflow, is as far from
    /// one operand as a constant says.
    fn note_exact(&mut self, op: BinaryOp, v: Value, x: Value, y: Value) {
        let ty = self.b.ty(v);
        let constant = |v: Value| self.b.func.iconst_value(v).map(|k| (k << (64 - ty.bits())) >> (64 - ty.bits()));
        let (x, k) = match (constant(x), constant(y)) {
            (None, Some(k)) => (x, k),
            (Some(k), None) if op != BinaryOp::Sub => (y, k),
            _ => return,
        };
        let op = match op {
            BinaryOp::Add => FBin::Iadd,
            BinaryOp::Sub => FBin::Isub,
            // (Two multiplications where the narrow one has another use.)
            BinaryOp::Mul if k > 0 && (k as u64).is_power_of_two() => FBin::Imul,
            _ => return,
        };
        self.exact.insert(v, (op, x, k));
    }

    /// `v` as an `i64`. `a[i + 1]` with an `int i` is at `i + 1` elements
    /// from `a` however the sum is computed, since it does not overflow:
    /// extending `i` itself leaves the constant to the address, and one
    /// extension to all the elements near `a[i]`.
    fn sign_extended(&mut self, v: Value) -> Value {
        match self.exact.get(&v) {
            Some(&(op, x, k)) => {
                let x = self.sign_extended(x);
                let k = self.b.iconst(FType::I64, k);
                self.b.binary(op, x, k)
            }
            None => self.b.int_cast(v, FType::I64, true),
        }
    }

    /// `trunc`, `zext` or `sext` between integers held in their containers.
    pub fn int_resize(&mut self, v: Value, from: u32, to: u32, signed: bool) -> Value {
        let (cf, ct) = (Sc::Int(from).ty(), Sc::Int(to).ty());
        if to < from {
            let v = self.b.int_cast(v, ct, false);
            return self.norm(v, to);
        }
        if !signed {
            return self.b.int_cast(v, ct, false);
        }
        if from == 1 && ct != cf {
            // 0/1 to 0/-1: cheaper as a negation in the wide type.
            let v = self.b.int_cast(v, ct, false);
            let v = self.b.unary(UnaryOp::Ineg, ct, v);
            return self.norm(v, to);
        }
        if to == 64 && self.exact.contains_key(&v) {
            return self.sign_extended(v);
        }
        let v = self.sx(v, from);
        let v = self.b.int_cast(v, ct, true);
        self.norm(v, to)
    }

    /// A cast between scalars (not vectors).
    pub fn scalar_cast(&mut self, op: CastOp, from: Sc, to: Sc, v: Value) -> LResult<Value> {
        let bits = |sc: Sc| match sc {
            Sc::Int(b) => Some(b),
            Sc::Ptr => Some(64),
            _ => None,
        };
        let bad = || malformed(format!("{} from {from:?} to {to:?}", op.as_str()));
        match op {
            CastOp::Trunc | CastOp::ZExt | CastOp::SExt | CastOp::PtrToInt | CastOp::IntToPtr => {
                let (Some(f), Some(t)) = (bits(from), bits(to)) else { return bad() };
                Ok(self.int_resize(v, f, t, op == CastOp::SExt))
            }
            CastOp::FPTrunc | CastOp::FPExt => {
                if !from.is_float() || !to.is_float() {
                    return bad();
                }
                Ok(match from.ty().bits().cmp(&to.ty().bits()) {
                    std::cmp::Ordering::Less => self.b.unary(UnaryOp::FPromote, to.ty(), v),
                    std::cmp::Ordering::Greater => self.b.unary(UnaryOp::FDemote, to.ty(), v),
                    std::cmp::Ordering::Equal => v,
                })
            }
            CastOp::FPToSI | CastOp::FPToUI => {
                let Sc::Int(b) = to else { return bad() };
                if !from.is_float() {
                    return bad();
                }
                let op = if op == CastOp::FPToSI { UnaryOp::FToSSat } else { UnaryOp::FToUSat };
                let v = self.b.unary(op, to.ty(), v);
                Ok(self.norm(v, b))
            }
            CastOp::SIToFP | CastOp::UIToFP => {
                let Sc::Int(b) = from else { return bad() };
                if !to.is_float() {
                    return bad();
                }
                let (v, op) = if op == CastOp::SIToFP { (self.sx(v, b), UnaryOp::SToF) } else { (v, UnaryOp::UToF) };
                Ok(self.b.unary(op, to.ty(), v))
            }
            CastOp::BitCast => {
                if from == to {
                    return Ok(v);
                }
                if matches!((from, to), (Sc::Ptr, Sc::Int(64)) | (Sc::Int(64), Sc::Ptr)) {
                    return bad();
                }
                if from.is_odd_int() || to.is_odd_int() || from.ty().bits() != to.ty().bits() || from.is_float() == to.is_float() {
                    return bad();
                }
                Ok(self.b.unary(UnaryOp::Bitcast, to.ty(), v))
            }
            CastOp::AddrSpaceCast => unsupported(ReasonKind::Type, "addrspacecast"),
        }
    }

    pub(super) fn cast(&mut self, op: CastOp, from_ty: &Type<'a>, val: &Operand<'a>, to_ty: &Type<'a>) -> LResult<LV> {
        if op == CastOp::ZExt
            && let Some((_, n)) = super::odd::odd_lanes(from_ty)
            && let Sc::Vec { elem, lanes } = scalar_of(to_ty)?
            && !elem.is_float()
            && lanes == n
        {
            let v = self.odd_operand(from_ty, val)?;
            return Ok(LV::S(if elem == Elem::I8 { v } else { self.vec_cast(op, Elem::I8, elem, lanes, v)? }));
        }
        if op == CastOp::Trunc
            && let Some((bits, n)) = super::odd::odd_lanes(to_ty)
            && let Sc::Vec { elem: Elem::I8, lanes } = scalar_of(from_ty)?
            && n == lanes
        {
            let x = self.val(from_ty, val)?;
            let mask = self.b.iconst(FType::I8, (1 << bits) - 1);
            let shape = self.shape(Elem::I8, x);
            let y = self.b.splat(shape, mask);
            return Ok(LV::S(self.b.vbinary(FBin::Band, shape, x, y)));
        }
        if let Some(n) = super::ty::i128_lanes(from_ty) {
            let Sc::Vec { elem, lanes } = scalar_of(to_ty)? else { return unsupported(ReasonKind::WideVector, "cast of i128 lanes") };
            if n != lanes || elem.is_float() || op != CastOp::Trunc {
                return unsupported(ReasonKind::WideVector, "cast of i128 lanes");
            }
            let LV::Agg(xs) = self.operand(from_ty, val)? else { return malformed("expected i128 lanes") };
            let mut out = self.zero(super::ty::vec_reg(lanes * elem.bits()));
            for (i, &v) in xs.iter().enumerate() {
                let lo = self.b.int_cast(v, elem.lane_ty(), false);
                out = self.set_lane(elem, out, i as u32, lo);
            }
            return Ok(LV::S(out));
        }
        if big_vec(from_ty).is_some() || big_vec(to_ty).is_some() {
            return self.big_cast(op, from_ty, val, to_ty);
        }
        let (from, to) = (scalar_of(from_ty)?, scalar_of(to_ty)?);
        let lv = self.operand(from_ty, val)?;
        if op == CastOp::BitCast {
            return self.bitcast(from, to, lv);
        }
        if let LV::Mask { m, lanes } = lv {
            return self.mask_cast(op, m, lanes, to);
        }
        // A pointer keeps its constant offset through a same-width cast.
        if matches!((op, from, to), (CastOp::PtrToInt, _, Sc::Int(64)) | (CastOp::IntToPtr, Sc::Int(64), _)) {
            return Ok(lv);
        }
        let v = self.single(lv)?;
        match (from, to) {
            (Sc::Vec { elem: fe, lanes: fl }, Sc::Vec { elem: te, lanes: tl }) if fl == tl => {
                Ok(LV::S(self.vec_cast(op, fe, te, fl, v)?))
            }
            (Sc::Vec { elem, lanes: fl }, Sc::Mask { lanes }) if fl == lanes && op == CastOp::Trunc && !elem.is_float() => {
                // Bit 0 of each lane, spread over the lane.
                let shape = self.shape(elem, v);
                let v = if elem == Elem::I8 {
                    // There is no packed arithmetic byte shift on x86.
                    // Equality with one gives all ones for odd bytes, zero for even bytes.
                    let one = self.lane_const(elem, shape.vec_type(), 1);
                    let low = self.b.vbinary(FBin::Band, shape, v, one);
                    self.b.vicmp(IntCC::Eq, shape, low, one)
                } else {
                    let sh = self.lane_const(elem, shape.vec_type(), u64::from(elem.bits() - 1));
                    let v = self.b.vbinary(FBin::Ishl, shape, v, sh);
                    self.b.vbinary(FBin::Sshr, shape, v, sh)
                };
                Ok(LV::Mask { m: Mask::Lanes { v, elem }, lanes })
            }
            (Sc::Vec { .. } | Sc::Mask { .. }, _) | (_, Sc::Vec { .. } | Sc::Mask { .. }) => {
                malformed(format!("{} from {from:?} to {to:?}", op.as_str()))
            }
            _ => Ok(LV::S(self.scalar_cast(op, from, to, v)?)),
        }
    }

    fn bitcast(&mut self, from: Sc, to: Sc, lv: LV) -> LResult<LV> {
        if from == to {
            return Ok(lv);
        }
        match (from, to, &lv) {
            (Sc::Mask { lanes }, Sc::Int(bits), &LV::Mask { m, .. }) if bits == lanes => {
                return Ok(LV::S(self.mask_bits(m, lanes)));
            }
            (Sc::Int(bits), Sc::Mask { lanes }, _) if bits == lanes => {
                let v = self.single(lv)?;
                return Ok(LV::Mask { m: Mask::Bits(v), lanes });
            }
            // To or from a float or a vector: through the integer of its bits.
            (Sc::Mask { lanes }, ..) if matches!(lanes, 8 | 16 | 32 | 64) => {
                let bits = self.bitcast(from, Sc::Int(lanes), lv)?;
                return self.bitcast(Sc::Int(lanes), to, bits);
            }
            (_, Sc::Mask { lanes }, _) if matches!(lanes, 8 | 16 | 32 | 64) => {
                let bits = self.bitcast(from, Sc::Int(lanes), lv)?;
                return self.bitcast(Sc::Int(lanes), to, bits);
            }
            (Sc::Mask { .. }, _, _) | (_, Sc::Mask { .. }, _) => {
                return unsupported(ReasonKind::VectorMask, "bitcast of <N x i1> to or from a vector");
            }
            _ => {}
        }
        let v = self.single(lv)?;
        Ok(LV::S(match (from.vec_bits(), to.vec_bits()) {
            (Some(a), Some(b)) if a == b => v,
            (Some(128), None) if matches!(to, Sc::Int(128) | Sc::Quad) => self.b.unary(UnaryOp::Bitcast, to.ty(), v),
            (None, Some(128)) if matches!(from, Sc::Int(128) | Sc::Quad) => self.b.unary(UnaryOp::Bitcast, FType::V128, v),
            (Some(64), None) if to == Sc::Double => self.b.extract_lane(VecShape::F64x2, v, 0),
            (None, Some(64)) if from == Sc::Double => {
                let z = self.b.vconst(0);
                self.b.insert_lane(VecShape::F64x2, z, 0, v)
            }
            (Some(bits @ ..=64), None) if bits == to.ty().bits() && !to.is_odd_int() => {
                let x = self.vec_low(v, bits);
                if to.is_float() { self.b.unary(UnaryOp::Bitcast, to.ty(), x) } else { x }
            }
            (None, Some(bits @ ..=64)) if bits == from.ty().bits() && !from.is_odd_int() => {
                let x = if from.is_float() { self.b.unary(UnaryOp::Bitcast, int_container(bits), v) } else { v };
                self.vec_of_low(x)
            }
            (None, None) => self.scalar_cast(CastOp::BitCast, from, to, v)?,
            _ => return malformed(format!("bitcast from {from:?} to {to:?}")),
        }))
    }

    /// IEEE 754-2019 `minimum` / `maximum`: a NaN operand gives NaN, and
    /// `-0` orders before `+0`.
    pub fn ieee_minmax(&mut self, max: bool, x: Value, y: Value) -> Value {
        let uno = self.b.fcmp(FloatCC::Uno, x, y);
        let nan = self.b.binary(FBin::Fadd, x, y);
        let m = self.b.binary(if max { FBin::Fmax } else { FBin::Fmin }, x, y);
        self.b.select(uno, nan, m)
    }

    /// The scalar in lane `i` of a vector.
    pub fn get_lane(&mut self, elem: Elem, v: Value, i: u32) -> Value {
        let x = self.b.extract_lane(self.shape(elem, v), v, i as u8);
        if elem == Elem::F16 { self.b.unary(UnaryOp::Bitcast, FType::F16, x) } else { x }
    }

    /// `v` with lane `i` replaced by the scalar `x`.
    pub fn set_lane(&mut self, elem: Elem, v: Value, i: u32, x: Value) -> Value {
        let x = if elem == Elem::F16 { self.b.unary(UnaryOp::Bitcast, FType::I16, x) } else { x };
        self.b.insert_lane(self.shape(elem, v), v, i as u8, x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn holds(cc: FloatCC, x: f64, y: f64) -> bool {
        match cc {
            FloatCC::Eq => x == y,
            FloatCC::Ne => x != y,
            FloatCC::Lt => x < y,
            FloatCC::Le => x <= y,
            FloatCC::Gt => x > y,
            FloatCC::Ge => x >= y,
            FloatCC::Ord => !x.is_nan() && !y.is_nan(),
            FloatCC::Uno => x.is_nan() || y.is_nan(),
        }
    }

    #[test]
    fn float_predicates_match_llvm() {
        use FCmpPred::*;
        let vals = [0.0, -0.0, 1.0, 2.0, f64::NAN, f64::INFINITY];
        for p in [Oeq, Ogt, Oge, Olt, Ole, One, Ord, Ueq, Ugt, Uge, Ult, Ule, Une, Uno] {
            for x in vals {
                for y in vals {
                    let uno = x.is_nan() || y.is_nan();
                    let want = match p {
                        Oeq => x == y,
                        Ogt => x > y,
                        Oge => x >= y,
                        Olt => x < y,
                        Ole => x <= y,
                        One => x.partial_cmp(&y).is_some_and(|o| o.is_ne()),
                        Ord => !uno,
                        Ueq => uno || x == y,
                        Ugt => uno || x > y,
                        Uge => uno || x >= y,
                        Ult => uno || x < y,
                        Ule => uno || x <= y,
                        Une => uno || x != y,
                        Uno => uno,
                        False | True => unreachable!(),
                    };
                    let f = float_pred(p).unwrap();
                    let got = (holds(f.a, x, y) || f.b.is_some_and(|b| holds(b, x, y))) != f.not;
                    assert_eq!(got, want, "{p:?} {x} {y}");
                }
            }
        }
        assert!(float_pred(False).is_none() && float_pred(True).is_none());
    }
}
