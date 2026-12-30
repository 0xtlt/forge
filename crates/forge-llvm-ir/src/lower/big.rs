//! Vectors of more than 512 bits (`<32 x i64>`), which LLVM's optimizer
//! writes where a loop it unrolled completely reads a whole array.
//!
//! Such a value is held as its 512-bit pieces, lowest first, the way an
//! aggregate is ([`LV::Agg`]): loads, stores, `phi`s and `select`s on a
//! scalar take it as one. Here is what works on its lanes. Every other use
//! refuses the type ([`super::ty::scalar_of`]).

use forge_ir::{BinaryOp as FBin, Value};

use super::consts;
use super::error::{LResult, ReasonKind, malformed, unsupported};
use super::func::{Fx, LV};
use super::ty::{BIG_PIECE_BITS, Elem, Sc, big_vec, scalar_of};
use super::wide::Src;
use crate::ast::{BinaryOp, CastOp, Constant, Operand, Type};

/// Lanes of `elem` in one piece.
fn per_piece(elem: Elem) -> u32 {
    BIG_PIECE_BITS / elem.bits()
}

impl<'a> Fx<'_, '_, 'a> {
    pub(super) fn big_constant(&mut self, ty: &Type<'a>, c: &Constant<'a>) -> LResult<LV> {
        let mut bytes = Vec::new();
        consts::vector_bytes(&mut self.cx.layouts, ty, c, &mut bytes)?;
        Ok(LV::Agg(bytes.chunks(BIG_PIECE_BITS as usize / 8).map(|b| self.bytes_const(b)).collect()))
    }

    /// The lanes of a vector of any size, in registers of `n` lanes each.
    fn lanes_by(&mut self, ty: &Type<'a>, op: &Operand<'a>, elem: Elem, n: u32) -> LResult<Vec<Value>> {
        let lv = self.operand(ty, op)?;
        let mut parts = self.scalars(lv)?;
        let mut held = match big_vec(ty) {
            Some(_) => per_piece(elem),
            None => match scalar_of(ty)? {
                Sc::Vec { lanes, .. } => lanes,
                _ => return malformed("expected a vector"),
            },
        };
        while held > n {
            parts = parts.into_iter().flat_map(|v| <[Value; 2]>::from(self.split(v, held * elem.bytes()))).collect();
            held /= 2;
        }
        Ok(parts)
    }

    /// The opposite of [`Self::lanes_by`]: the value of the `lanes` lanes.
    fn lanes_of(&mut self, mut parts: Vec<Value>, elem: Elem, mut n: u32, lanes: u32) -> LV {
        let held = lanes.min(per_piece(elem));
        while n < held {
            n *= 2;
            parts = parts.chunks(2).map(|p| self.join(p[0], p[1], n * elem.bytes())).collect();
        }
        if lanes > held { LV::Agg(parts.into()) } else { LV::S(parts[0]) }
    }

    pub(super) fn big_binary(&mut self, op: BinaryOp, ty: &Type<'a>, lhs: &Operand<'a>, rhs: &Operand<'a>) -> LResult<LV> {
        let Some((elem, _)) = big_vec(ty) else { return malformed("expected a vector of more than 512 bits") };
        let (x, y) = (self.operand(ty, lhs)?, self.operand(ty, rhs)?);
        let (x, y) = (self.scalars(x)?, self.scalars(y)?);
        let mut out = Vec::with_capacity(x.len());
        for (x, y) in x.into_iter().zip(y) {
            out.push(self.vec_binary(op, elem, per_piece(elem), x, y)?);
        }
        Ok(LV::Agg(out.into()))
    }

    /// `f`, of an integer and its width, on each lane.
    pub(super) fn big_int_unary(&mut self, ty: &Type<'a>, val: &Operand<'a>, f: fn(&mut Self, u32, Value) -> Value) -> LResult<LV> {
        let Some((elem, _)) = big_vec(ty) else { return malformed("expected a vector of more than 512 bits") };
        let lv = self.operand(ty, val)?;
        let mut out = self.scalars(lv)?;
        for v in &mut out {
            *v = self.map1(elem, elem, per_piece(elem), *v, |fx, x| Ok(f(fx, elem.bits(), x)))?;
        }
        Ok(LV::Agg(out.into()))
    }

    /// A cast between vectors of which one at least is that big.
    pub(super) fn big_cast(&mut self, op: CastOp, from_ty: &Type<'a>, val: &Operand<'a>, to_ty: &Type<'a>) -> LResult<LV> {
        let lanes_of = |ty: &Type<'a>| match big_vec(ty) {
            Some(v) => Ok(v),
            None => match scalar_of(ty)? {
                Sc::Vec { elem, lanes } => Ok((elem, lanes)),
                _ => unsupported(ReasonKind::WideVector, format!("{} between a vector of more than 512 bits and a mask", op.as_str())),
            },
        };
        let ((from, n), (to, m)) = (lanes_of(from_ty)?, lanes_of(to_ty)?);
        if op == CastOp::BitCast {
            return match from.bits() * n == to.bits() * m {
                true => self.operand(from_ty, val),
                false => malformed("bitcast between vectors of two sizes"),
            };
        }
        if n != m {
            return malformed(format!("{} between vectors of {n} and {m} lanes", op.as_str()));
        }
        let by = per_piece(if from.bits() > to.bits() { from } else { to });
        let mut out = Vec::new();
        for v in self.lanes_by(from_ty, val, from, by)? {
            out.push(self.vec_cast(op, from, to, by, v)?);
        }
        Ok(self.lanes_of(out, to, by, n))
    }

    pub(super) fn big_extract(&mut self, ty: &Type<'a>, vec: &Operand<'a>, at: Option<u32>) -> LResult<LV> {
        let Some((elem, lanes)) = big_vec(ty) else { return malformed("expected a vector of more than 512 bits") };
        let Some(i) = at.filter(|&i| i < lanes) else {
            return unsupported(ReasonKind::WideVector, "lane of a vector of more than 512 bits at a variable index");
        };
        let v = self.operand(ty, vec)?;
        let v = self.scalars(v)?[(i / per_piece(elem)) as usize];
        Ok(LV::S(self.get_lane(elem, v, i % per_piece(elem))))
    }

    pub(super) fn big_insert(&mut self, ty: &Type<'a>, vec: &Operand<'a>, x: Value, at: Option<u32>) -> LResult<LV> {
        let Some((elem, lanes)) = big_vec(ty) else { return malformed("expected a vector of more than 512 bits") };
        let Some(i) = at.filter(|&i| i < lanes) else {
            return unsupported(ReasonKind::WideVector, "lane of a vector of more than 512 bits at a variable index");
        };
        let v = self.operand(ty, vec)?;
        let mut vs = self.scalars(v)?;
        let piece = &mut vs[(i / per_piece(elem)) as usize];
        *piece = self.set_lane(elem, *piece, i % per_piece(elem), x);
        Ok(LV::Agg(vs.into()))
    }

    /// A shuffle into `idx.len()` lanes of operands or a result that big: each
    /// piece of the result from the pieces it has lanes of, two at a time.
    pub(super) fn big_shuffle(&mut self, ty: &Type<'a>, elem: Elem, lanes: u32, v1: &Operand<'a>, v2: &Operand<'a>, idx: &[Option<u32>]) -> LResult<LV> {
        let from = lanes.min(per_piece(elem));
        let mut pieces = self.lanes_by(ty, v1, elem, from)?;
        pieces.extend(self.lanes_by(ty, v2, elem, from)?);
        let (eb, size) = (elem.bytes(), from * elem.bytes());
        let mut out = Vec::new();
        for lanes in idx.chunks(per_piece(elem) as usize) {
            let mut of: Vec<u32> = lanes.iter().flatten().map(|l| l / from).collect();
            of.sort_unstable();
            of.dedup();
            if of.len() > 2 {
                return unsupported(ReasonKind::WideVector, "shufflevector of a vector of more than 512 bits from all over it");
            }
            let (a, b) = (of.first().copied().unwrap_or(0), of.get(1).or(of.first()).copied().unwrap_or(0));
            let mut bytes: Vec<Src> = lanes
                .iter()
                .flat_map(|l| {
                    (0..eb).map(move |k| match *l {
                        None => Src::Undef,
                        Some(l) => Src::Byte(if l / from == a { 0 } else { size } + l % from * eb + k),
                    })
                })
                .collect();
            bytes.resize(bytes.len().max(16), Src::Undef);
            out.push(self.gather([pieces[a as usize], pieces[b as usize]], size, &bytes));
        }
        Ok(if out.len() > 1 { LV::Agg(out.into()) } else { LV::S(out[0]) })
    }

    /// The reduction by `f` (in any order) of all lanes.
    pub(super) fn big_reduce(&mut self, f: FBin, ty: &Type<'a>, val: &Operand<'a>) -> LResult<LV> {
        let Some((elem, _)) = big_vec(ty) else { return malformed("expected a vector of more than 512 bits") };
        let lv = self.operand(ty, val)?;
        let mut vs = self.scalars(lv)?;
        while vs.len() > 1 {
            vs = vs.chunks(2).map(|p| self.b.vbinary(f, self.shape(elem, p[0]), p[0], p[1])).collect();
        }
        Ok(LV::S(self.reduce_lanes(f, elem, per_piece(elem), vs[0], None)?))
    }
}
