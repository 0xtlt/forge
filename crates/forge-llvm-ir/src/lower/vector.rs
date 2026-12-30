//! Vectors of 16 to 512 bits.
//!
//! A vector is a `v128`, `v256` or `v512`; one of 64 bits or less uses the
//! low part of a `v128`, the rest of which holds anything. Operations Forge has no lane
//! form for go lane by lane. Moves between lanes are in `wide`, `<N x i1>`
//! in `mask`.

use forge_ir::{BinaryOp as FBin, InstData, MemFlags, Type as FType, UnaryOp, Value, ValueDef, VecShape};

use super::consts::{self, SV};
use super::error::{LResult, ReasonKind, malformed, unsupported};
use super::func::{Fx, LV, access_flags};
use super::mask::Mask;
use super::scalar::float_pred;
use super::odd::partial_lanes;
use super::ty::{Elem, Sc, big_vec, scalar_of, vec_reg};
use super::wide::{Extend, Src};
use crate::ast::{BinaryOp, CastOp, Constant, FCmpPred, Operand, Type};

impl<'a> Fx<'_, '_, 'a> {
    /// The shape of the register `v` with lanes of `elem`.
    pub(super) fn shape(&self, elem: Elem, v: Value) -> VecShape {
        elem.shape(self.b.ty(v))
    }

    /// Applies `f` to each pair of lanes.
    fn map2(
        &mut self,
        elem: Elem,
        to: Elem,
        lanes: u32,
        x: Value,
        y: Value,
        mut f: impl FnMut(&mut Self, Value, Value) -> LResult<Value>,
    ) -> LResult<Value> {
        let mut out = self.zero(vec_reg(to.bits() * lanes));
        for i in 0..lanes {
            let (a, b) = (self.get_lane(elem, x, i), self.get_lane(elem, y, i));
            let r = f(self, a, b)?;
            out = self.set_lane(to, out, i, r);
        }
        Ok(out)
    }

    /// Applies `f` to each lane.
    pub fn map1(
        &mut self,
        elem: Elem,
        to: Elem,
        lanes: u32,
        x: Value,
        mut f: impl FnMut(&mut Self, Value) -> LResult<Value>,
    ) -> LResult<Value> {
        let mut out = self.zero(vec_reg(to.bits() * lanes));
        for i in 0..lanes {
            let a = self.get_lane(elem, x, i);
            let r = f(self, a)?;
            out = self.set_lane(to, out, i, r);
        }
        Ok(out)
    }

    pub(super) fn vec_binary(&mut self, op: BinaryOp, elem: Elem, lanes: u32, x: Value, y: Value) -> LResult<Value> {
        let direct = match op {
            BinaryOp::Add => Some(FBin::Iadd),
            BinaryOp::Sub => Some(FBin::Isub),
            BinaryOp::Mul => Some(FBin::Imul),
            BinaryOp::And => Some(FBin::Band),
            BinaryOp::Or => Some(FBin::Bor),
            BinaryOp::Xor => Some(FBin::Bxor),
            BinaryOp::Shl => Some(FBin::Ishl),
            BinaryOp::LShr => Some(FBin::Ushr),
            BinaryOp::AShr => Some(FBin::Sshr),
            BinaryOp::FAdd => Some(FBin::Fadd),
            BinaryOp::FSub => Some(FBin::Fsub),
            BinaryOp::FMul => Some(FBin::Fmul),
            BinaryOp::FDiv => Some(FBin::Fdiv),
            BinaryOp::UDiv | BinaryOp::SDiv | BinaryOp::URem | BinaryOp::SRem | BinaryOp::FRem => None,
        };
        let float_op = matches!(op, BinaryOp::FAdd | BinaryOp::FSub | BinaryOp::FMul | BinaryOp::FDiv | BinaryOp::FRem);
        if float_op != elem.is_float() {
            return malformed(format!("{} on lanes of {elem:?}", op.as_str()));
        }
        if let Some(f) = direct
            && elem != Elem::F16
        {
            return Ok(self.b.vbinary(f, self.shape(elem, x), x, y));
        }
        let bits = elem.bits();
        self.map2(elem, elem, lanes, x, y, |fx, a, b| {
            if float_op { fx.float_binary(op, elem.sc(), a, b) } else { fx.int_binary(op, bits, a, b) }
        })
    }

    /// A lane-wise float operation (`fneg`, `fabs`, `sqrt`, rounding).
    pub(super) fn vec_unary(&mut self, op: UnaryOp, elem: Elem, lanes: u32, x: Value) -> LResult<Value> {
        if elem != Elem::F16 {
            return Ok(self.b.vunary(op, self.shape(elem, x), x));
        }
        self.map1(elem, elem, lanes, x, |fx, a| Ok(fx.b.unary(op, FType::F16, a)))
    }

    pub(super) fn vec_cast(&mut self, op: CastOp, from: Elem, to: Elem, lanes: u32, v: Value) -> LResult<Value> {
        let (fb, tb) = (from.bytes(), to.bytes());
        match op {
            CastOp::ZExt | CastOp::Trunc | CastOp::SExt | CastOp::PtrToInt | CastOp::IntToPtr => {
                if from.is_float() || to.is_float() {
                    return malformed(format!("{} between float lanes", op.as_str()));
                }
                Ok(self.resize_lanes(v, fb, tb, lanes, if op == CastOp::SExt { Extend::Sign } else { Extend::Zero }))
            }
            CastOp::SIToFP | CastOp::UIToFP if fb < tb && !from.is_float() && to.is_float() && to != Elem::F16 => {
                if let Some(v) = self.convert_x86(op, from, to, lanes, v) {
                    return Ok(v);
                }
                // The wider integer holds every value, also as a signed one.
                let ext = if op == CastOp::SIToFP { Extend::Sign } else { Extend::Zero };
                let v = self.resize_lanes(v, fb, tb, lanes, ext);
                Ok(self.b.vunary(UnaryOp::SToF, self.shape(to, v), v))
            }
            CastOp::FPToSI | CastOp::FPToUI | CastOp::SIToFP | CastOp::UIToFP
                if fb == tb && from != Elem::F16 && to != Elem::F16 && from.is_float() != to.is_float() =>
            {
                let f = match op {
                    CastOp::FPToSI => UnaryOp::FToSSat,
                    CastOp::FPToUI => UnaryOp::FToUSat,
                    CastOp::SIToFP => UnaryOp::SToF,
                    _ => UnaryOp::UToF,
                };
                Ok(self.b.vunary(f, self.shape(to, v), v))
            }
            CastOp::FPToSI | CastOp::FPToUI | CastOp::SIToFP | CastOp::UIToFP | CastOp::FPTrunc | CastOp::FPExt => {
                if let Some(v) = self.convert_x86(op, from, to, lanes, v) {
                    return Ok(v);
                }
                self.map1(from, to, lanes, v, |fx, a| fx.scalar_cast(op, from.sc(), to.sc(), a))
            }
            CastOp::BitCast | CastOp::AddrSpaceCast => malformed(format!("vector {}", op.as_str())),
        }
    }

    /// Conversions between lanes of 32 and 64 bits that AVX does four at a time.
    fn convert_x86(&mut self, op: CastOp, from: Elem, to: Elem, lanes: u32, v: Value) -> Option<Value> {
        let name = match (op, from, to) {
            (CastOp::SIToFP, Elem::I32, Elem::F64) => "cvtdq2pd_256",
            (CastOp::FPExt, Elem::F32, Elem::F64) => "cvtps2pd_256",
            (CastOp::FPTrunc, Elem::F64, Elem::F32) => "cvtpd2ps_256",
            _ => return None,
        };
        if lanes < 4 || !self.has("avx") {
            return None;
        }
        if lanes == 4 {
            return Some(self.pseudo(&format!("__forge_x86_{name}"), &[v], vec_reg(4 * to.bits())));
        }
        let (lo, hi) = self.split(v, lanes * from.bytes());
        let lo = self.convert_x86(op, from, to, lanes / 2, lo)?;
        let hi = self.convert_x86(op, from, to, lanes / 2, hi)?;
        Some(self.b.vconcat(lo, hi))
    }

    pub(super) fn vec_fcmp(&mut self, pred: FCmpPred, elem: Elem, lanes: u32, x: Value, y: Value) -> LResult<LV> {
        let int = Elem::int(elem.bits());
        let Some(p) = float_pred(pred) else {
            let m = Mask::Const(if pred == FCmpPred::True { consts::mask(lanes) as u64 } else { 0 });
            return Ok(LV::Mask { m, lanes });
        };
        if elem == Elem::F16 {
            let v = self.map2(elem, int, lanes, x, y, |fx, a, b| {
                let c = fx.float_cmp(pred, a, b);
                let c = fx.b.int_cast(c, FType::I16, false);
                Ok(fx.b.unary(UnaryOp::Ineg, FType::I16, c))
            })?;
            return Ok(LV::Mask { m: Mask::Lanes { v, elem: int }, lanes });
        }
        let shape = self.shape(elem, x);
        let mut v = self.b.vfcmp(p.a, shape, x, y);
        if let Some(b) = p.b {
            let w = self.b.vfcmp(b, shape, x, y);
            v = self.b.vbinary(FBin::Bor, shape.as_int(), v, w);
        }
        if p.not {
            v = self.b.vunary(UnaryOp::Bnot, shape.as_int(), v);
        }
        Ok(LV::Mask { m: Mask::Lanes { v, elem: int }, lanes })
    }

    // ---------------------------------------------------------------- lanes

    fn const_index(&mut self, ty: &Type<'a>, op: &Operand<'a>) -> LResult<Option<u32>> {
        let Operand::Const(c) = op else { return Ok(None) };
        match consts::fold(&mut self.cx.layouts, ty, c)? {
            SV::Bits(b) => Ok(Some(u32::try_from(b).unwrap_or(u32::MAX))),
            _ => malformed("lane index is an address"),
        }
    }

    /// The splat of `x` if inserting it in lane `i` of `v` completes one:
    /// `_mm_set1_epi32` and the like insert one lane after the other.
    fn whole_splat(&mut self, elem: Elem, lanes: u32, v: Value, i: u32, x: Value) -> Option<Value> {
        if i + 1 != lanes || elem == Elem::F16 || self.b.ty(v).bits() != lanes * elem.bits() {
            return None;
        }
        let shape = self.shape(elem, v);
        let mut v = v;
        for at in (0..i).rev() {
            let ValueDef::Result(inst, 0) = self.b.func.values[v.index()].def else { return None };
            match *self.b.func.inst(inst) {
                InstData::InsertLane { shape: s, lane, args } if s == shape && u32::from(lane) == at && args[1] == x => v = args[0],
                _ => return None,
            }
        }
        Some(self.b.splat(shape, x))
    }

    /// Address of lane `idx` (taken modulo the lane count) of `v` spilled to a slot.
    fn spill_lane(&mut self, v: Value, elem: Elem, lanes: u32, idx_ty: &Type<'a>, idx: &Operand<'a>) -> LResult<(Value, Value)> {
        let i = self.val(idx_ty, idx)?;
        let i = self.b.int_cast(i, FType::I64, false);
        let i = self.b.band_imm(i, i64::from(lanes.next_power_of_two() - 1));
        let i = self.b.imul_imm(i, i64::from(elem.bytes()));
        let size = self.b.ty(v).bytes();
        let slot = self.b.func.create_stack_slot(size, 16);
        let base = self.b.stack_addr(slot, 0);
        self.b.store(access_flags(size, 16, false), v, base, 0);
        let lane = self.b.iadd(base, i);
        Ok((base, lane))
    }

    pub(super) fn extract_element(&mut self, vec_ty: &Type<'a>, vec: &Operand<'a>, idx_ty: &Type<'a>, idx: &Operand<'a>) -> LResult<LV> {
        let ci = self.const_index(idx_ty, idx)?;
        if let Some(n) = super::ty::i128_lanes(vec_ty) {
            let Some(i) = ci.filter(|&i| i < n) else { return unsupported(ReasonKind::WideVector, "variable i128 lane index") };
            let LV::Agg(xs) = self.operand(vec_ty, vec)? else { return malformed("expected i128 lanes") };
            return Ok(LV::S(xs[i as usize]));
        }
        if big_vec(vec_ty).is_some() {
            return self.big_extract(vec_ty, vec, ci);
        }
        let (elem, lanes) = match scalar_of(vec_ty)? {
            Sc::Vec { elem, lanes } => (elem, lanes),
            Sc::Mask { lanes } => {
                let LV::Mask { m, .. } = self.operand(vec_ty, vec)? else { return malformed("mask operand") };
                let Some(i) = ci.filter(|&i| i < lanes) else {
                    return unsupported(ReasonKind::VectorMask, "extractelement of <N x i1> at a variable index");
                };
                return Ok(LV::S(self.mask_lane(m, i)));
            }
            _ => return malformed("extractelement of a non-vector"),
        };
        let v = self.val(vec_ty, vec)?;
        match ci {
            Some(i) if i < lanes => Ok(LV::S(self.get_lane(elem, v, i))),
            Some(_) => Ok(LV::S(self.bits_const(elem.sc(), 0))),
            None => {
                let (_, lane) = self.spill_lane(v, elem, lanes, idx_ty, idx)?;
                Ok(LV::S(self.b.load(elem.scalar_ty(), MemFlags::ALIGNED, lane, 0)))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn insert_element(
        &mut self,
        vec_ty: &Type<'a>,
        vec: &Operand<'a>,
        elem_ty: &Type<'a>,
        x: &Operand<'a>,
        idx_ty: &Type<'a>,
        idx: &Operand<'a>,
    ) -> LResult<LV> {
        let ci = self.const_index(idx_ty, idx)?;
        if let Some((bits, n)) = super::odd::odd_lanes(vec_ty) {
            let Some(i) = ci.filter(|&i| i < n) else { return unsupported(ReasonKind::WideVector, "variable narrow lane index") };
            if *elem_ty != Type::Int(bits) {
                return malformed("expected a narrow integer lane");
            }
            let v = self.odd_operand(vec_ty, vec)?;
            let x = self.val(elem_ty, x)?;
            return Ok(LV::S(self.set_lane(Elem::I8, v, i, x)));
        }
        if let Some(n) = super::ty::i128_lanes(vec_ty) {
            let Some(i) = ci.filter(|&i| i < n) else { return unsupported(ReasonKind::WideVector, "variable i128 lane index") };
            if *elem_ty != Type::Int(128) {
                return malformed("expected i128 lane");
            }
            let LV::Agg(mut xs) = self.operand(vec_ty, vec)? else { return malformed("expected i128 lanes") };
            std::rc::Rc::make_mut(&mut xs)[i as usize] = self.val(elem_ty, x)?;
            return Ok(LV::Agg(xs));
        }
        if big_vec(vec_ty).is_some() {
            let x = self.val(elem_ty, x)?;
            return self.big_insert(vec_ty, vec, x, ci);
        }
        let (elem, lanes) = match scalar_of(vec_ty)? {
            Sc::Vec { elem, lanes } => (elem, lanes),
            Sc::Mask { lanes } if self.m.module_flag("Swift Version").is_some() && *elem_ty == Type::Int(1) => {
                let Some(i) = ci.filter(|&i| i < lanes) else {
                    return unsupported(ReasonKind::VectorMask, "insertelement into <N x i1> without an in-range constant index");
                };
                let LV::Mask { m, .. } = self.operand(vec_ty, vec)? else { return malformed("mask operand") };
                let bit = self.val(elem_ty, x)?;
                // Use the packed representation that also crosses phi edges.
                let bits = self.mask_bits(m, lanes);
                let ty = self.b.ty(bits);
                let others = self.b.band_imm(bits, !(1_i64 << i));
                let bit = self.b.band_imm(bit, 1);
                let bit = self.b.int_cast(bit, ty, false);
                let amount = self.b.iconst(ty, i64::from(i));
                let inserted = self.b.ishl(bit, amount);
                return Ok(LV::Mask { m: Mask::Bits(self.b.bor(others, inserted)), lanes });
            }
            _ => return unsupported(ReasonKind::VectorMask, "insertelement into <N x i1>"),
        };
        let v = self.val(vec_ty, vec)?;
        let x = self.val(elem_ty, x)?;
        match ci {
            Some(i) if i < lanes => Ok(LV::S(match self.whole_splat(elem, lanes, v, i, x) {
                Some(v) => v,
                None => self.set_lane(elem, v, i, x),
            })),
            Some(_) => Ok(LV::S(v)),
            None => {
                let (base, lane) = self.spill_lane(v, elem, lanes, idx_ty, idx)?;
                self.b.store(MemFlags::ALIGNED, x, lane, 0);
                let reg = self.b.ty(v);
                Ok(LV::S(self.b.load(reg, access_flags(reg.bytes(), 16, false), base, 0)))
            }
        }
    }

    fn shuffle_mask(mask: &Constant<'a>, lanes: u32, count: u32) -> LResult<Vec<Option<u32>>> {
        let pick = |c: &Constant<'a>| -> LResult<Option<u32>> {
            match c {
                Constant::Undef | Constant::Poison => Ok(None),
                Constant::ZeroInitializer => Ok(Some(0)),
                c => match c.as_i64() {
                    Some(i) if (0..i64::from(2 * lanes)).contains(&i) => Ok(Some(i as u32)),
                    _ => malformed("shufflevector index"),
                },
            }
        };
        Ok(match mask {
            Constant::Vector(es) if es.len() == count as usize => es.iter().map(|(_, e)| pick(e)).collect::<LResult<_>>()?,
            Constant::Splat { elem, .. } => vec![pick(elem)?; count as usize],
            Constant::ZeroInitializer => vec![Some(0); count as usize],
            Constant::Undef | Constant::Poison => vec![None; count as usize],
            _ => return malformed("shufflevector mask"),
        })
    }

    pub(super) fn shuffle_vector(&mut self, ty: &Type<'a>, v1: &Operand<'a>, v2: &Operand<'a>, mask_ty: &Type<'a>, mask: &Operand<'a>) -> LResult<LV> {
        let (Type::Vector { count, scalable: false, .. }, Operand::Const(mask)) = (mask_ty, mask) else {
            return malformed("shufflevector mask");
        };
        if let Some(lanes) = super::ty::i128_lanes(ty) {
            if !matches!(*count, 1 | 2 | 4 | 8 | 16 | 32) {
                return unsupported(ReasonKind::WideVector, "width of i128 shuffle");
            }
            let idx = Self::shuffle_mask(mask, lanes, *count)?;
            let (LV::Agg(x), LV::Agg(y)) = (self.operand(ty, v1)?, self.operand(ty, v2)?) else { return malformed("expected i128 lanes") };
            let values = idx.iter().map(|i| {
                let k = i.unwrap_or(0);
                if k < lanes { x[k as usize] } else { y[(k - lanes) as usize] }
            });
            return Ok(LV::Agg(values.collect()));
        }
        let partial = partial_lanes(ty);
        let big = big_vec(ty);
        let odd = super::odd::odd_lanes(ty);
        let (elem, lanes) = match (big.or(partial), odd) {
            (Some((elem, lanes)), _) => (Some(elem), lanes),
            (_, Some((_, lanes))) => (Some(Elem::I8), lanes),
            (None, None) => match scalar_of(ty)? {
                Sc::Vec { elem, lanes } => (Some(elem), lanes),
                Sc::Mask { lanes } => (None, lanes),
                _ => return malformed("shufflevector of a non-vector"),
            },
        };
        // A compact mask (for example zeroinitializer) can describe any
        // number of lanes. Check the result before expanding it, including
        // when a wide input is split into pieces.
        let out_bits = u64::from(*count) * u64::from(elem.map_or(1, Elem::bits));
        if elem.is_none() {
            if !(1..=64).contains(count) {
                return unsupported(ReasonKind::VectorMask, format!("shufflevector to <{count} x i1>"));
            }
        } else if !matches!((out_bits, *count, big.is_some()), (16 | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096, _, _) | (96, 3, _) | (8, 1, true)) {
            return unsupported(ReasonKind::WideVector, format!("shufflevector to {out_bits} bits"));
        }
        let idx = Self::shuffle_mask(mask, lanes, *count)?;
        let Some(elem) = elem else {
            let (LV::Mask { m: x, .. }, LV::Mask { m: y, .. }) = (self.operand(ty, v1)?, self.operand(ty, v2)?) else {
                return malformed("mask operand");
            };
            return self.mask_shuffle(x, y, lanes, &idx);
        };
        if let Some(partial) = partial {
            return self.partial_shuffle(partial, [v1, v2], &idx);
        }
        let eb = elem.bytes();
        if big.is_some() || matches!(out_bits, 1024 | 2048 | 4096) {
            return self.big_shuffle(ty, elem, lanes, v1, v2, &idx);
        }
        let (x, y) = if odd.is_some() { (self.odd_operand(ty, v1)?, self.odd_operand(ty, v2)?) } else { (self.val(ty, v1)?, self.val(ty, v2)?) };
        // Swift and Zig broadcast a scalar by inserting it in one lane
        // and selecting that lane throughout a shuffle. Keep the scalar
        // available to the backend for a single broadcast instruction.
        if out_bits == 128
            && let Some(lane) = idx[0]
            && idx.iter().all(|&i| i == Some(lane))
        {
            let from = if lane < lanes { x } else { y };
            if let ValueDef::Result(inst, 0) = self.b.func.values[from.index()].def
                && let InstData::InsertLane { shape, lane: inserted, args } = *self.b.func.inst(inst)
                && shape == elem.shape(FType::V128)
                && u32::from(inserted) == lane % lanes
            {
                return Ok(LV::S(self.b.splat(shape, args[1])));
            }
        }
        if elem == Elem::I32
            && lanes == 4
            && let Ok(picks) = idx.as_slice().try_into()
            && let Some(v) = self.shuffled_bytes([x, y], picks)
        {
            return Ok(LV::S(v));
        }
        if out_bits > 128 || lanes * elem.bits() > 128 {
            let known = [v1, v2].map(|v| match v {
                Operand::Const(Constant::ZeroInitializer | Constant::Null) => Some(Src::Zero),
                Operand::Const(Constant::Undef | Constant::Poison) => Some(Src::Undef),
                _ => None,
            });
            let mut out: Vec<Src> = idx
                .iter()
                .flat_map(|s| {
                    (0..eb).map(move |k| match *s {
                        None => Src::Undef,
                        Some(s) => known[(s / lanes) as usize].unwrap_or(Src::Byte(s * eb + k)),
                    })
                })
                .collect();
            out.resize(out.len().max(16), Src::Undef);
            return Ok(LV::S(self.gather([x, y], lanes * eb, &out)));
        }
        let mut bytes = [0u8; 16];
        for (i, s) in idx.iter().enumerate() {
            // An undefined lane takes the one at the same place, which keeps
            // the shuffle close to a plain copy.
            let s = s.unwrap_or(i as u32 % lanes);
            let from = if s < lanes { s * eb } else { 16 + (s - lanes) * eb };
            for k in 0..eb {
                bytes[i * eb as usize + k as usize] = (from + k) as u8;
            }
        }
        for (k, b) in bytes.iter_mut().enumerate().skip(out_bits as usize / 8) {
            *b = k as u8;
        }
        Ok(LV::S(self.b.shuffle(x, y, bytes)))
    }

    /// Trace a zero-extended byte through one mask or shift, a lane
    /// rearrangement, and the construction of the four words. Only the
    /// chosen lane of the mask matters. Other lanes can be poison.
    fn word_byte(&self, v: Value, mut lane: usize) -> Option<(Value, u8)> {
        let f = &self.b.func;
        let InstData::VBinary { op, shape: VecShape::I32x4, args: [mut words, mask] } = *f.value_inst_data(v)? else { return None };
        let InstData::Vconst { bits } = *f.value_inst_data(mask)? else { return None };
        let k = (bits[lane / 2] >> (32 * (lane % 2))) as u32;
        let shift = match (op, k) {
            (FBin::Band, 255) => 0,
            (FBin::Ushr, 24) => 24,
            _ => return None,
        };
        if let InstData::Shuffle { args, idx } = *f.value_inst_data(words)? {
            let bytes = &idx[4 * lane..4 * lane + 4];
            let b = bytes[0];
            if b >= 32 || b % 4 != 0 || bytes != [b, b + 1, b + 2, b + 3] {
                return None;
            }
            words = args[usize::from(b / 16)];
            lane = usize::from(b % 16 / 4);
        }
        for _ in 0..4 {
            let x = match *f.value_inst_data(words)? {
                InstData::InsertLane { shape: VecShape::I32x4, lane: at, args: [base, x] } => {
                    if usize::from(at) != lane {
                        words = base;
                        continue;
                    }
                    x
                }
                InstData::Splat { shape: VecShape::I32x4, arg } => arg,
                _ => return None,
            };
            if let Some(&InstData::Binary { op: FBin::Ushr, args: [word, amount] }) = f.value_inst_data(x) {
                let by = u8::try_from(f.iconst_value(amount)?).ok()?;
                if by % 8 != 0 || by > 24 - shift {
                    return None;
                }
                return Some((word, (by + shift) / 8));
            }
            return Some((x, shift / 8));
        }
        None
    }

    /// Swift sometimes splits a byte expansion between an AND and a
    /// logical shift. If each result comes from a byte of the same word,
    /// select those bytes directly and fill the rest of each lane with zero.
    fn shuffled_bytes(&mut self, sources: [Value; 2], idx: &[Option<u32>; 4]) -> Option<Value> {
        let mut bytes = [16; 16];
        let mut word = None;
        for (i, &pick) in idx.iter().enumerate() {
            let pick = pick? as usize;
            let (x, byte) = self.word_byte(*sources.get(pick / 4)?, pick % 4)?;
            if *word.get_or_insert(x) != x {
                return None;
            }
            bytes[4 * i] = byte;
        }
        let v = self.b.splat(VecShape::I32x4, word?);
        let zero = self.b.vconst(0);
        Some(self.b.shuffle(v, zero, bytes))
    }

    /// Folds the lanes of `v` left to right.
    pub(super) fn fold_lanes(
        &mut self,
        elem: Elem,
        lanes: u32,
        v: Value,
        start: Option<Value>,
        mut f: impl FnMut(&mut Self, Value, Value) -> LResult<Value>,
    ) -> LResult<Value> {
        let mut acc = start;
        for i in 0..lanes {
            let x = self.get_lane(elem, v, i);
            acc = Some(match acc {
                None => x,
                Some(a) => f(self, a, x)?,
            });
        }
        match acc {
            Some(a) => Ok(a),
            None => malformed("reduction of an empty vector"),
        }
    }

    /// `vselect` on the sign bit of each lane of `s`.
    pub(super) fn select_negative(&mut self, shape: VecShape, s: Value, x: Value, y: Value) -> Value {
        let z = self.zero(shape.vec_type());
        let m = self.b.vicmp(forge_ir::IntCC::Slt, shape, s, z);
        self.b.vselect(m, x, y)
    }
}
