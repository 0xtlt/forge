//! `<N x i1>` values.
//!
//! A compare gives lanes of all ones or zeros. Clang also turns the integer
//! masks of AVX-512 (`__mmask16`) into `<16 x i1>` and back, so a mask can
//! be the bits of an integer too. It stays in the form it came in until a
//! use asks for the other one.

use forge_ir::{BinaryOp as FBin, IntCC, Type as FType, UnaryOp, Value, VecShape};

use super::error::{LResult, ReasonKind, malformed, unsupported};
use super::func::{Fx, LV};
use super::ty::{Elem, Sc, int_container, vec_reg};
use super::wide::Extend;
use crate::ast::{BinaryOp, CastOp, Constant};

/// The value of a `<N x i1>`.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Mask {
    /// Lanes as wide as `elem`, all ones or zero each.
    Lanes { v: Value, elem: Elem },
    /// Bit `i` of an integer (of type `int_container(N)`) for lane `i`, the
    /// bits past the last lane zero.
    Bits(Value),
    /// [`Mask::Bits`] known here.
    Const(u64),
}

/// The low `lanes` bits.
fn low_bits(lanes: u32) -> u64 {
    u64::MAX >> (64 - lanes.clamp(1, 64))
}

impl<'a> Fx<'_, '_, 'a> {
    /// A register with bit `i` of the integer `bits` in lane `i` as all
    /// ones or zeros, blending `off` (clear) and `on` (set) by AVX-512's
    /// integer masks. `None` without the instruction.
    fn blend(&mut self, bits: Value, elem: Elem, reg: FType, off: Value, on: Value) -> Option<Value> {
        let small = elem.bits() < 32;
        if !self.has("avx512f") || (reg != FType::V512 && !self.has("avx512vl")) || (small && !self.has("avx512bw")) {
            return None;
        }
        let letter = match elem.bits() {
            8 => 'b',
            16 => 'w',
            32 => 'd',
            _ => 'q',
        };
        let k = self.b.int_cast(bits, int_container(elem.shape(reg).lanes()), false);
        Some(self.pseudo(&format!("__forge_x86_vpblendm{letter}_{}", reg.bits()), &[k, off, on], reg))
    }

    /// The mask as lanes as wide as those of `elem`.
    pub(super) fn mask_lanes(&mut self, m: Mask, lanes: u32, elem: Elem) -> Value {
        let elem = Elem::int(elem.bits());
        let reg = vec_reg(lanes * elem.bits());
        match m {
            Mask::Lanes { v, elem: from } => self.resize_lanes(v, from.bytes(), elem.bytes(), lanes, Extend::Mask),
            Mask::Const(bits) => {
                let lane = elem.bytes() as usize;
                let bytes: Vec<u8> = (0..reg.bytes() as usize).map(|i| if bits >> (i / lane).min(63) & 1 != 0 { 0xFF } else { 0 }).collect();
                self.bytes_const(&bytes)
            }
            Mask::Bits(bits) => {
                let (zero, ones) = (self.zero(reg), self.lane_const(elem, reg, u64::MAX));
                match self.blend(bits, elem, reg, zero, ones) {
                    Some(v) => v,
                    None => self.spread_bits(bits, lanes, elem, reg),
                }
            }
        }
    }

    /// Bit `i` of `bits` in every bit of lane `i`.
    fn spread_bits(&mut self, bits: Value, lanes: u32, elem: Elem, reg: FType) -> Value {
        let shape = elem.shape(reg);
        if lanes <= elem.bits() {
            // Every lane gets all bits and keeps its own.
            let x = self.b.int_cast(bits, elem.lane_ty(), false);
            let x = self.b.splat(shape, x);
            let own: Vec<u8> = (0..shape.lanes()).flat_map(|i| (1u64 << i).to_le_bytes().into_iter().take(elem.bytes() as usize)).collect();
            let own = self.bytes_const(&own);
            let x = self.b.vbinary(FBin::Band, shape, x, own);
            return self.b.vicmp(IntCC::Eq, shape, x, own);
        }
        // More lanes than bits in one: byte `i / 8` goes to lane `i`, 16
        // byte lanes at a time.
        let x = self.b.int_cast(bits, FType::I64, false);
        let x = self.vec_of_low(x);
        let own = self.b.vconst(u128::from(0x8040_2010_0804_0201u64) * ((1 << 64) | 1));
        let parts = (0..lanes.div_ceil(16))
            .map(|k| {
                let bytes = std::array::from_fn(|i| (2 * k as usize + i / 8) as u8);
                let x = self.b.shuffle(x, x, bytes);
                let x = self.b.vbinary(FBin::Band, VecShape::I8x16, x, own);
                self.b.vicmp(IntCC::Eq, VecShape::I8x16, x, own)
            })
            .collect();
        let bytes = self.join_all(parts);
        self.resize_lanes(bytes, 1, elem.bytes(), lanes, Extend::Mask)
    }

    /// The mask as an integer of type `int_container(lanes)`.
    pub(super) fn mask_bits(&mut self, m: Mask, lanes: u32) -> Value {
        let ty = int_container(lanes);
        match m {
            Mask::Bits(v) => v,
            Mask::Const(bits) => self.b.iconst(ty, bits as i64),
            Mask::Lanes { v, elem } => {
                let shape = elem.shape(self.b.ty(v));
                let mut x = self.b.vbitmask(shape, v);
                if shape.lanes() > lanes {
                    // The register's unused lanes hold anything.
                    x = self.b.band_imm(x, low_bits(lanes) as i64);
                }
                self.b.int_cast(x, ty, false)
            }
        }
    }

    /// `llvm.vector.reduce.<op>` of a mask: an `i1`. A true lane is 1
    /// unsigned and -1 signed.
    pub(super) fn mask_reduce(&mut self, op: &str, m: Mask, lanes: u32) -> LResult<LV> {
        if self.cx.target.arch == super::target::Arch::AArch64
            && lanes == 16
            && let Mask::Lanes { v, elem: Elem::I8 } = m
            && self.b.ty(v) == FType::V128
        {
            // All bits in a lane agree, so a horizontal byte reduction
            // implements any/all without first packing a scalar bitmask.
            let reduce = match op {
                "or" | "umax" | "smin" => Some(FBin::Umax),
                "and" | "mul" | "umin" | "smax" => Some(FBin::Umin),
                _ => None,
            };
            if let Some(reduce) = reduce {
                let byte = self.b.vreduce(reduce, VecShape::I8x16, v);
                return Ok(LV::S(self.b.icmp_imm(IntCC::Ne, byte, 0)));
            }
        }
        let bits = self.mask_bits(m, lanes);
        let ty = self.b.ty(bits);
        let r = match op {
            "or" | "umax" | "smin" => self.b.icmp_imm(IntCC::Ne, bits, 0),
            "and" | "mul" | "umin" | "smax" => self.b.icmp_imm(IntCC::Eq, bits, low_bits(lanes) as i64),
            "xor" | "add" => {
                let n = self.b.unary(UnaryOp::Popcnt, ty, bits);
                let odd = self.b.band_imm(n, 1);
                self.b.int_cast(odd, FType::I8, false)
            }
            _ => return unsupported(ReasonKind::VectorMask, format!("llvm.vector.reduce.{op} of <N x i1>")),
        };
        Ok(LV::S(r))
    }

    pub(super) fn mask_constant(&mut self, c: &Constant<'a>, lanes: u32) -> LResult<LV> {
        let bit = |c: &Constant<'a>| match c {
            Constant::Bool(b) => Some(*b),
            Constant::Int(t) => Some(*t != "0"),
            Constant::ZeroInitializer | Constant::Undef | Constant::Poison => Some(false),
            _ => None,
        };
        let bits = match c {
            Constant::Vector(es) if es.len() == lanes as usize => {
                es.iter().enumerate().try_fold(0u64, |acc, (i, (_, e))| Some(acc | u64::from(bit(e)?) << i))
            }
            Constant::Splat { elem, .. } => bit(elem).map(|b| if b { low_bits(lanes) } else { 0 }),
            Constant::ZeroInitializer | Constant::Undef | Constant::Poison => Some(0),
            _ => None,
        };
        match bits {
            Some(bits) => Ok(LV::Mask { m: Mask::Const(bits), lanes }),
            None => unsupported(ReasonKind::VectorMask, "<N x i1> constant expression"),
        }
    }

    pub(super) fn mask_binary(&mut self, op: BinaryOp, lanes: u32, x: LV, y: LV) -> LResult<LV> {
        let f = match op {
            BinaryOp::And => FBin::Band,
            BinaryOp::Or => FBin::Bor,
            BinaryOp::Xor => FBin::Bxor,
            _ => return unsupported(ReasonKind::VectorMask, format!("{} of <N x i1>", op.as_str())),
        };
        let (LV::Mask { m: x, .. }, LV::Mask { m: y, .. }) = (x, y) else {
            return malformed("mask operand");
        };
        let elem = match (x, y) {
            (Mask::Const(x), Mask::Const(y)) => {
                let bits = match f {
                    FBin::Band => x & y,
                    FBin::Bor => x | y,
                    _ => x ^ y,
                };
                return Ok(LV::Mask { m: Mask::Const(bits), lanes });
            }
            (Mask::Lanes { elem: a, .. }, Mask::Lanes { elem: b, .. }) => {
                if a.bytes() <= b.bytes() {
                    a
                } else {
                    b
                }
            }
            (Mask::Lanes { elem, .. }, _) | (_, Mask::Lanes { elem, .. }) => elem,
            _ => {
                let (x, y) = (self.mask_bits(x, lanes), self.mask_bits(y, lanes));
                return Ok(LV::Mask { m: Mask::Bits(self.b.binary(f, x, y)), lanes });
            }
        };
        let (x, y) = (self.mask_lanes(x, lanes, elem), self.mask_lanes(y, lanes, elem));
        let shape = elem.shape(self.b.ty(x));
        Ok(LV::Mask { m: Mask::Lanes { v: self.b.vbinary(f, shape, x, y), elem }, lanes })
    }

    /// `sext`, `zext` and the like of a mask.
    pub(super) fn mask_cast(&mut self, op: CastOp, m: Mask, lanes: u32, to: Sc) -> LResult<LV> {
        let Sc::Vec { elem: te, lanes: tl } = to else {
            return unsupported(ReasonKind::VectorMask, format!("{} of <N x i1>", op.as_str()));
        };
        if tl != lanes {
            return malformed("mask cast changes the number of lanes");
        }
        match op {
            CastOp::SExt | CastOp::ZExt if !te.is_float() => {
                let v = self.mask_lanes(m, lanes, te);
                if op == CastOp::SExt {
                    return Ok(LV::S(v));
                }
                let reg = self.b.ty(v);
                let one = self.lane_const(te, reg, 1);
                Ok(LV::S(self.b.vbinary(FBin::Band, te.shape(reg), v, one)))
            }
            _ => unsupported(ReasonKind::VectorMask, format!("{} of <N x i1>", op.as_str())),
        }
    }

    /// Lane `i` of the mask as 0 or 1.
    pub(super) fn mask_lane(&mut self, m: Mask, i: u32) -> Value {
        match m {
            Mask::Const(bits) => self.b.iconst(FType::I8, (bits >> i & 1) as i64),
            Mask::Bits(v) => {
                let n = self.b.iconst(self.b.ty(v), i64::from(i));
                let x = self.b.ushr(v, n);
                let x = self.b.int_cast(x, FType::I8, false);
                self.b.band_imm(x, 1)
            }
            Mask::Lanes { v, elem } => {
                let x = self.b.extract_lane(elem.shape(self.b.ty(v)), v, i as u8);
                let x = self.b.int_cast(x, FType::I8, false);
                self.b.band_imm(x, 1)
            }
        }
    }

    /// `x` in the lanes the mask selects, `y` elsewhere.
    pub(super) fn mask_select(&mut self, m: Mask, lanes: u32, elem: Elem, x: Value, y: Value) -> Value {
        if let Mask::Bits(bits) = m
            && let Some(v) = self.blend(bits, elem, self.b.ty(x), y, x)
        {
            return v;
        }
        let m = self.mask_lanes(m, lanes, elem);
        self.b.vselect(m, x, y)
    }

    /// `x` if the `i1` `c` is set, else `y`, for vectors.
    pub(super) fn vec_select(&mut self, c: Value, x: Value, y: Value) -> Value {
        let m = self.b.unary(UnaryOp::Ineg, FType::I8, c);
        let m = self.b.splat(Elem::I8.shape(self.b.ty(x)), m);
        self.b.vselect(m, x, y)
    }

    /// `shufflevector` of two masks of `lanes` lanes.
    pub(super) fn mask_shuffle(&mut self, x: Mask, y: Mask, lanes: u32, idx: &[Option<u32>]) -> LResult<LV> {
        let out = idx.len() as u32;
        let bit = |m: Mask, i: u32| if let Mask::Const(b) = m { Some(b >> i & 1 != 0) } else { None };
        // Lanes of the first mask that stay in place among constant ones:
        // Clang widens and narrows the masks of short vectors this way.
        let mut kept = 0u64;
        let mut set = 0u64;
        let in_place = out <= 64
            && idx.iter().enumerate().all(|(i, &s)| match s {
                None => true,
                Some(s) if s < lanes && s as usize == i => {
                    kept |= 1 << i;
                    true
                }
                Some(s) => {
                    let known = if s < lanes { bit(x, s) } else { bit(y, s - lanes) };
                    set |= u64::from(known == Some(true)) << i;
                    known.is_some()
                }
            });
        if in_place {
            let ty = int_container(out);
            let v = self.mask_bits(x, lanes);
            let mut v = self.b.int_cast(v, ty, false);
            if kept != low_bits(lanes) {
                v = self.b.band_imm(v, kept as i64);
            }
            if set != 0 {
                let set = self.b.iconst(ty, set as i64);
                v = self.b.bor(v, set);
            }
            return Ok(LV::Mask { m: Mask::Bits(v), lanes: out });
        }
        // One mask after the other (`kunpck`), as integers unless both are
        // short vectors already.
        let joined = out == 2 * lanes && out <= 64 && idx.iter().enumerate().all(|(i, s)| s.is_none_or(|s| s as usize == i));
        if joined && (out > 16 || !matches!((x, y), (Mask::Lanes { .. }, Mask::Lanes { .. }))) {
            let ty = int_container(out);
            let (x, y) = (self.mask_bits(x, lanes), self.mask_bits(y, lanes));
            let (x, y) = (self.b.int_cast(x, ty, false), self.b.int_cast(y, ty, false));
            let by = self.b.iconst(ty, i64::from(lanes));
            let y = self.b.ishl(y, by);
            return Ok(LV::Mask { m: Mask::Bits(self.b.bor(x, y)), lanes: out });
        }
        if lanes > 16 || out > 16 {
            return unsupported(ReasonKind::VectorMask, format!("shufflevector of <{lanes} x i1> to <{out} x i1>"));
        }
        let (x, y) = (self.mask_lanes(x, lanes, Elem::I8), self.mask_lanes(y, lanes, Elem::I8));
        let mut bytes = [0u8; 16];
        for (b, s) in bytes.iter_mut().zip(idx) {
            let s = s.unwrap_or(0);
            *b = if s < lanes { s } else { 16 + s - lanes } as u8;
        }
        Ok(LV::Mask { m: Mask::Lanes { v: self.b.shuffle(x, y, bytes), elem: Elem::I8 }, lanes: out })
    }
}
