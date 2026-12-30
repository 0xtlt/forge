//! Lowering of the 512-bit vector instructions to AVX-512 (`zmm`).
//!
//! Only a function with AVX512F gets here: `Lower::run` refuses a `v512`
//! in any other. An operation is one `EVEX.512` instruction when the
//! function has the feature that instruction needs (AVX512BW for byte and
//! word lanes, AVX512DQ for a few 64-bit ones). Otherwise, and for the
//! operations AVX-512 has no instruction for, the two 256-bit halves go
//! through the 256-bit lowering (AVX512F implies AVX2) and are joined
//! again: `vextracti64x4` / `vinserti64x4`. The result is the same, only
//! slower.
//!
//! Comparisons write the opmask scratch `k1`, which never outlives the
//! machine instruction that writes it (`MInst::EvexCmpVec`,
//! `MInst::EvexEqPool`, `MInst::EvexToGpr`): masks reach the IR as vectors
//! or integers only.

use super::*;
use crate::encode::{KWidth, VecLen};
use crate::evex::{self, EvexOp};

const L512: VecLen = VecLen::L512;

/// Index of a lane size in the `[b, w, d, q]` instruction tables.
fn lane_index(shape: VecShape) -> usize {
    shape.lane_bits().trailing_zeros() as usize - 3
}

/// The `vpcmp` predicate of `cc`, and whether it is the unsigned form.
fn icmp_predicate(cc: IntCC) -> (u8, bool) {
    match cc {
        IntCC::Eq => (0, false),
        IntCC::Ne => (4, false),
        IntCC::Slt => (1, false),
        IntCC::Sle => (2, false),
        IntCC::Sge => (5, false),
        IntCC::Sgt => (6, false),
        IntCC::Ult => (1, true),
        IntCC::Ule => (2, true),
        IntCC::Uge => (5, true),
        IntCC::Ugt => (6, true),
    }
}

/// The `vcmpp{s,d}` predicate of `cc` and whether the operands swap: the
/// predicates of the 128- and 256-bit lowering, so all widths agree on
/// NaNs (`ne` is true for unordered lanes, the others false).
fn fcmp_predicate(cc: FloatCC) -> (u8, bool) {
    match cc {
        FloatCC::Eq => (0, false),
        FloatCC::Lt => (1, false),
        FloatCC::Le => (2, false),
        FloatCC::Uno => (3, false),
        FloatCC::Ne => (4, false),
        FloatCC::Ord => (7, false),
        FloatCC::Gt => (1, true),
        FloatCC::Ge => (2, true),
    }
}

impl<'a> Lower<'a> {
    /// Whether `inst` reads or produces a 512-bit vector and so belongs to
    /// [`Self::lower_vector512`].
    pub(super) fn is_v512_inst(&self, inst: Inst) -> bool {
        match *self.f.inst(inst) {
            InstData::Splat { shape, .. }
            | InstData::ExtractLane { shape, .. }
            | InstData::InsertLane { shape, .. }
            | InstData::VUnary { shape, .. }
            | InstData::VBinary { shape, .. }
            | InstData::VFma { shape, .. }
            | InstData::VIcmp { shape, .. }
            | InstData::VFcmp { shape, .. }
            | InstData::VReduce { shape, .. }
            | InstData::VBitmask { shape, .. } => shape.bits() == 512,
            InstData::VSelect { args } => self.ty(args[0]) == Type::V512,
            InstData::VConcat { args } => self.ty(args[0]) == Type::V256,
            InstData::VHalf { arg, .. } => self.ty(arg) == Type::V512,
            _ => false,
        }
    }

    pub(super) fn lower_vector512(&mut self, inst: Inst) -> R<()> {
        let f = self.f;
        let rd = self.vreg(f.first_result(inst));
        match *f.inst(inst) {
            InstData::VConcat { args: [lo, hi] } => {
                // A constant tree (`vconcat` of `vconcat`s of constants) is one constant.
                if let (Some(l), Some(h)) = (self.const_words(lo), self.const_words(hi)) {
                    let mut bits = [0u64; 8];
                    bits[..4].copy_from_slice(&l);
                    bits[4..].copy_from_slice(&h);
                    self.consume(lo);
                    self.consume(hi);
                    self.const512_into(rd, bits);
                    return Ok(());
                }
                if self.concat_widen(inst, lo, hi, rd).is_some() {
                    return Ok(());
                }
                let lo = self.reg(lo);
                let hi = self.reg(hi);
                self.join256(rd, lo, hi)?;
            }
            InstData::VHalf { hi, arg } => {
                let rn = self.reg(arg);
                if hi {
                    self.evex(&evex::VEXTRACTI64X4, rd, rn, rn, 1)?;
                } else {
                    self.emit(MInst::VMov { rd, rn });
                }
            }
            InstData::Splat { shape, arg } => {
                if let Some(c) = self.iconst(arg) {
                    self.consume(arg);
                    let w = Self::lane_splat(shape, c)[0];
                    self.const512_into(rd, [w; 8]);
                    return Ok(());
                }
                let rn = self.reg(arg);
                self.splat512(shape, rd, rn)?;
            }
            InstData::ExtractLane { shape, lane, arg } => {
                let rn = self.reg(arg);
                let per = (128 / shape.lane_bits()) as u8;
                let q = self.quarter(rn, lane / per)?;
                self.extract_lane(shape.half(), lane % per, rd, q);
            }
            InstData::InsertLane { shape, lane, args } => {
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                let per = (128 / shape.lane_bits()) as u8;
                let q = self.quarter(rn, lane / per)?;
                let t = self.new_vec();
                self.insert_lane(shape.half(), lane % per, t, q, rm);
                self.evex(&evex::VINSERTI32X4, rd, rn, t, lane / per)?;
            }
            InstData::VUnary { op, shape, arg } => {
                if op == UnaryOp::Bnot && self.fuse_ternlog_dag(inst, 512, rd) {
                    return Ok(());
                }
                let rn = self.reg(arg);
                self.vunary512(op, shape, rd, rn)?;
            }
            InstData::VBinary { op, shape, args } => self.lower_vbinary512(inst, op, shape, args, rd)?,
            InstData::VFma { shape, args } => {
                let op = match shape {
                    VecShape::F32x16 => &evex::VFMADD231PS,
                    VecShape::F64x8 => &evex::VFMADD231PD,
                    _ => return unsupported(format!("vfma.{shape}")),
                };
                self.lower_evex_fma(inst, op, VecLen::L512, rd, args);
            }
            InstData::VIcmp { cc, shape, args } => {
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                let (imm, unsigned) = icmp_predicate(cc);
                let s = lane_index(shape);
                let cmp: &'static EvexOp = if unsigned {
                    [&evex::VPCMPUB, &evex::VPCMPUW, &evex::VPCMPUD, &evex::VPCMPUQ][s]
                } else {
                    [&evex::VPCMPB, &evex::VPCMPW, &evex::VPCMPD, &evex::VPCMPQ][s]
                };
                match self.mask_to_vec(shape) {
                    Some(to_vec) if self.has(cmp) => self.emit(MInst::EvexCmpVec { cmp, to_vec, rd, rn, rm, imm }),
                    // Byte and word lanes without AVX512BW: two 256-bit compares.
                    _ => {
                        let half = shape.narrower().expect("512-bit shape");
                        let (a_hi, b_hi) = (self.hi256(rn)?, self.hi256(rm)?);
                        let (r_lo, r_hi) = (self.new_vec(), self.new_vec());
                        self.vicmp256(cc, half, r_lo, rn, rm);
                        self.vicmp256(cc, half, r_hi, a_hi, b_hi);
                        self.join256(rd, r_lo, r_hi)?;
                    }
                }
            }
            InstData::VFcmp { cc, shape, args } => {
                let (imm, swap) = fcmp_predicate(cc);
                let (a, b) = if swap { (args[1], args[0]) } else { (args[0], args[1]) };
                let rn = self.reg(a);
                let rm = self.reg(b);
                let cmp: &'static EvexOp = if shape == VecShape::F32x16 { &evex::VCMPPS } else { &evex::VCMPPD };
                let to_vec = self.mask_to_vec(shape).expect("32- and 64-bit lanes convert with AVX512F");
                self.emit(MInst::EvexCmpVec { cmp, to_vec, rd, rn, rm, imm });
            }
            InstData::VSelect { args: [m, a, b] } => {
                // Bitwise `m ? a : b`, which is what `vselect` is: one
                // `vpternlogq` with `m` as its destination operand.
                let rm = self.reg(m);
                let ra = self.reg(a);
                let rb = self.reg(b);
                self.ternary(rd, rm, ra, rb, 0xCA)?;
            }
            InstData::VBitmask { shape, arg } => {
                if self.fuse_compare_bitmask(shape, arg, inst, rd) || self.fuse_blend_bitmask(shape, arg, inst, rd) {
                    return Ok(());
                }
                let rn = self.reg(arg);
                self.vbitmask512(shape, rd, rn)?;
            }
            InstData::VReduce { op, shape, arg } => {
                let rn = self.reg(arg);
                if shape == VecShape::I64x8
                    && matches!(op, BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax)
                {
                    // Fold 8 -> 4 -> 2 -> 1 in ZMM registers using AVX512F alone
                    // (no AVX512VL required).
                    let evex_op = match op {
                        BinaryOp::Smin => &evex::VPMINSQ,
                        BinaryOp::Smax => &evex::VPMAXSQ,
                        BinaryOp::Umin => &evex::VPMINUQ,
                        BinaryOp::Umax => &evex::VPMAXUQ,
                        _ => unreachable!(),
                    };
                    let hi4 = self.hi256(rn)?;
                    let r4 = self.new_vec();
                    self.evex(evex_op, r4, rn, hi4, 0)?;
                    let hi2 = self.quarter(r4, 1)?;
                    let r2 = self.new_vec();
                    self.evex(evex_op, r2, r4, hi2, 0)?;
                    let hi1 = self.new_vec();
                    self.evex(&evex::VPSHUFD, hi1, r2, r2, 0xEE)?;
                    let r1 = self.new_vec();
                    self.evex(evex_op, r1, r2, hi1, 0)?;
                    self.extract_lane(VecShape::I64x2, 0, rd, r1);
                    return Ok(());
                }
                if matches!(
                    op,
                    BinaryOp::Iadd
                        | BinaryOp::Band
                        | BinaryOp::Bor
                        | BinaryOp::Bxor
                        | BinaryOp::Imul
                        | BinaryOp::Smin
                        | BinaryOp::Smax
                        | BinaryOp::Umin
                        | BinaryOp::Umax
                        | BinaryOp::FaddFast
                        | BinaryOp::Fmin
                        | BinaryOp::Fmax
                ) {
                    // Fold high 256-bit half onto low 256-bit half, then finish
                    // with `vreduce_tree`. Left-biased `Fmin`/`Fmax` preserves
                    // the leftmost NaN (quieted) when all lanes are NaN, matching
                    // the sequential left fold bit-for-bit.
                    let half = shape.narrower().expect("512-bit shape");
                    let hi = self.hi256(rn)?;
                    let combined = self.new_vec();
                    self.vbinary256(op, half, combined, rn, hi)?;
                    let reduced = self.vreduce_tree(op, half, rd, combined)?;
                    debug_assert!(reduced, "256-bit tree reduction expected for {op:?} on {half}");
                    return Ok(());
                }
                // In lane order for non-associative reductions (`fadd`): each
                // 128-bit quarter is extracted once, its lanes one by one.
                let lt = shape.lane_ty();
                let half = shape.half();
                let per = half.lanes() as u8;
                let mut acc = None;
                for q in 0..4u8 {
                    let part = self.quarter(rn, q)?;
                    for k in 0..per {
                        let x = self.new_vreg(class_of(lt));
                        self.extract_lane(half, k, x, part);
                        acc = Some(match acc {
                            None => x,
                            Some(a) => {
                                let last = q == 3 && k + 1 == per;
                                let r = if last { rd } else { self.new_vreg(class_of(lt)) };
                                self.binary_rrr(op, lt, r, a, x)?;
                                r
                            }
                        });
                    }
                }
            }
            _ => return unsupported("512-bit vector instruction"),
        }
        Ok(())
    }

    /// `VHalf` of a `v256` that is itself a `VHalf` of a `v512`: one
    /// 128-bit quarter, a single `vextracti32x4` (or a move of the low one).
    pub(super) fn fold_quarter(&mut self, inst: Inst, hi: bool, arg: Value, rd: Reg) -> R<bool> {
        let Some(d) = self.fusable(arg, inst) else { return Ok(false) };
        let InstData::VHalf { hi: upper, arg: x } = *self.f.inst(d) else { return Ok(false) };
        if self.ty(x) != Type::V512 {
            return Ok(false);
        }
        self.fuse(d);
        let rn = self.reg(x);
        let q = 2 * u8::from(upper) + u8::from(hi);
        if q == 0 {
            self.emit(MInst::VMov { rd, rn });
        } else {
            self.evex(&evex::VEXTRACTI32X4, rd, rn, rn, q)?;
        }
        Ok(true)
    }

    // ------------------------------------------------------------ helpers

    /// Two identical extensions of adjacent pieces of the same XMM
    /// register can widen all lanes at once. Only the bytes read by the
    /// high extension matter. Both shuffle inputs must be the same source.
    fn concat_widen(&mut self, inst: Inst, lo: Value, hi: Value, rd: Reg) -> Option<()> {
        let f = self.f;
        let call = |v| {
            let d = self.fusable(v, inst)?;
            let InstData::Call { callee, args } = *f.inst(d) else { return None };
            let &[src] = f.list(args) else { return None };
            (self.ty(src) == Type::V128 && f.num_results(d) == 1).then_some((d, callee, src))
        };
        let (a, callee, src) = call(lo)?;
        let (b, other, upper) = call(hi)?;
        if callee != other || !self.c.avx2 {
            return None;
        }
        let (spec, _) = crate::lookup_x86_intrinsic(&self.decls.func(callee).name)?;
        let (op, bytes) = match spec.name {
            "vpmovzxbd_256" => (&evex::VPMOVZXBD, 8),
            "vpmovsxbd_256" => (&evex::VPMOVSXBD, 8),
            "vpmovzxwq_256" => (&evex::VPMOVZXWQ, 8),
            "vpmovsxwq_256" => (&evex::VPMOVSXWQ, 8),
            "vpmovzxbq_256" => (&evex::VPMOVZXBQ, 4),
            "vpmovsxbq_256" => (&evex::VPMOVSXBQ, 4),
            _ => return None,
        };
        let sh = self.fusable(upper, b)?;
        let InstData::Shuffle { args, idx } = *f.inst(sh) else { return None };
        if !self.has(op)
            || args.map(|v| f.resolve(v)) != [f.resolve(src); 2]
            || idx[..bytes].iter().enumerate().any(|(i, &k)| k >= 32 || usize::from(k % 16) != bytes + i)
        {
            return None;
        }
        self.fuse(a);
        self.fuse(b);
        self.fuse(sh);
        self.consume(args[0]);
        self.consume(args[1]);
        let rn = self.reg(src);
        self.emit(MInst::Evex { op, ll: L512, rd, rn, rm: rn, imm: 0 });
        Some(())
    }

    /// Whether the function's features enable `op` at 512 bits.
    fn has(&self, op: &EvexOp) -> bool {
        op.enabled(L512, &self.c.features)
    }

    /// `op` at 512 bits; see `MInst::Evex` for the operand roles. A form
    /// the function's features do not enable is a clean error, never an
    /// instruction (the callers check first; this is the backstop).
    fn evex(&mut self, op: &'static EvexOp, rd: Reg, rn: Reg, rm: Reg, imm: u8) -> R<()> {
        if !self.has(op) {
            return unsupported(format!("`{}` on 512-bit vectors without the target feature it needs", op.name));
        }
        self.emit(MInst::Evex { op, ll: L512, rd, rn, rm, imm });
        Ok(())
    }

    /// `rd = op(ra, rb, rc, imm)` for an instruction that reads its
    /// destination (`vpternlogq`).
    fn ternary(&mut self, rd: Reg, ra: Reg, rb: Reg, rc: Reg, imm: u8) -> R<()> {
        let op = &evex::VPTERNLOGQ;
        if !self.has(op) {
            return unsupported("`vpternlogq` without AVX512F");
        }
        self.emit(MInst::EvexTern { op, ll: L512, rd, ra, rb, rc, imm });
        Ok(())
    }

    /// The instruction that turns the `k1` of a compare on `shape` into a
    /// vector of all-ones and zero lanes, if the function can do it.
    fn mask_to_vec(&self, shape: VecShape) -> Option<&'static EvexOp> {
        let s = lane_index(shape);
        let m2v: &'static EvexOp = [&evex::VPMOVM2B, &evex::VPMOVM2W, &evex::VPMOVM2D, &evex::VPMOVM2Q][s];
        if self.has(m2v) {
            return Some(m2v);
        }
        // AVX512F alone: `vpternlog{d,q} rd{k1}{z}, rd, rd, $0xff`.
        match s {
            2 => Some(&evex::VPTERNLOGD),
            3 => Some(&evex::VPTERNLOGQ),
            _ => None,
        }
    }

    /// Interns the words of a 512-bit constant.
    pub(super) fn const512_idx(&mut self, bits: [u64; 8]) -> u32 {
        let pool = &mut self.c.consts512;
        let idx = pool.iter().position(|c| *c == bits).unwrap_or_else(|| {
            pool.push(bits);
            pool.len() - 1
        });
        idx as u32
    }

    /// Interns the words of a 256-bit literal.
    pub(super) fn const256_idx(&mut self, bits: [u64; 4]) -> u32 {
        let pool = &mut self.c.consts256;
        let idx = pool.iter().position(|c| *c == bits).unwrap_or_else(|| {
            pool.push(bits);
            pool.len() - 1
        });
        idx as u32
    }

    pub(super) fn const512_into(&mut self, rd: Reg, bits: [u64; 8]) {
        let idx = self.const512_idx(bits);
        self.emit(MInst::VConst512 { rd, idx });
    }

    pub(super) fn const512(&mut self, bits: [u64; 8]) -> Reg {
        let c = self.new_vec();
        self.const512_into(c, bits);
        c
    }

    /// A 512-bit constant with `lane` in every lane of `shape`.
    fn splat_const512(&mut self, shape: VecShape, lane: u64) -> Reg {
        let w = Self::lane_splat(shape, lane)[0];
        self.const512([w; 8])
    }

    /// The 64-bit words of `v` if it is a constant vector: a `vconst`, a
    /// `splat` of an integer constant, or a `vconcat` of those, at any width.
    pub(super) fn const_words(&self, v: Value) -> Option<SmallVec<[u64; 8]>> {
        match *self.f.value_inst_data(self.f.resolve(v))? {
            InstData::Vconst { bits } => Some(SmallVec::from_slice(&bits)),
            InstData::Splat { shape, arg } => {
                let w = Self::lane_splat(shape, self.iconst(arg)?)[0];
                Some(SmallVec::from_elem(w, shape.bits() as usize / 64))
            }
            InstData::VConcat { args: [lo, hi] } => {
                let mut w = self.const_words(lo)?;
                w.extend_from_slice(&self.const_words(hi)?);
                Some(w)
            }
            _ => None,
        }
    }

    /// The constant every lane of the `v512` `v` holds when read as
    /// `shape`, if it is a constant splat there.
    pub(super) fn const_splat512(&self, v: Value, shape: VecShape) -> Option<u64> {
        let bits = self.const_words(v)?;
        if bits.len() != 8 {
            return None;
        }
        let lb = shape.lane_bits();
        let mask = shape.lane_ty().mask();
        let lane = |i: u32| (bits[(i * lb / 64) as usize] >> (i * lb % 64)) & mask;
        (1..shape.lanes()).all(|i| lane(i) == lane(0)).then(|| lane(0))
    }

    /// The high 256 bits of the `v512` in `rn`. Its low half is `rn`
    /// itself, read as a `ymm`.
    pub(super) fn hi256(&mut self, rn: Reg) -> R<Reg> {
        let t = self.new_vec();
        self.evex(&evex::VEXTRACTI64X4, t, rn, rn, 1)?;
        Ok(t)
    }

    /// `rd = hi:lo`, two `v256` into a `v512`.
    pub(super) fn join256(&mut self, rd: Reg, lo: Reg, hi: Reg) -> R<()> {
        self.evex(&evex::VINSERTI64X4, rd, lo, hi, 1)
    }

    /// The 128-bit quarter `q` of the `v512` in `rn` (`rn` itself for the
    /// lowest one, read as an `xmm`).
    fn quarter(&mut self, rn: Reg, q: u8) -> R<Reg> {
        if q == 0 {
            return Ok(rn);
        }
        let t = self.new_vec();
        self.evex(&evex::VEXTRACTI32X4, t, rn, rn, q)?;
        Ok(t)
    }

    fn splat512(&mut self, shape: VecShape, rd: Reg, rn: Reg) -> R<()> {
        let op: &'static EvexOp = match shape {
            VecShape::I8x64 => &evex::VPBROADCASTB_R,
            VecShape::I16x32 => &evex::VPBROADCASTW_R,
            VecShape::I32x16 => &evex::VPBROADCASTD_R,
            VecShape::I64x8 => &evex::VPBROADCASTQ_R,
            // The float is in an `xmm`: broadcast its low lane.
            VecShape::F32x16 => &evex::VPBROADCASTD,
            VecShape::F64x8 => &evex::VPBROADCASTQ,
            _ => unreachable!("512-bit shape expected"),
        };
        if self.has(op) {
            return self.evex(op, rd, rn, rn, 0);
        }
        // Bytes and words without AVX512BW: a 128-bit splat, then its
        // lane into all four (`vshufi64x2 $0`).
        let t = self.new_vec();
        self.splat(shape.half(), t, rn);
        self.evex(&evex::VSHUFI64X2, rd, t, t, 0)
    }

    pub(super) fn vunary512(&mut self, op: UnaryOp, shape: VecShape, rd: Reg, rn: Reg) -> R<()> {
        let s = lane_index(shape);
        let f32s = shape == VecShape::F32x16;
        match op {
            // ~x: `vpternlogq` with x in both sources: `$0x33` is `~B`, B
            // being the `vvvv` operand (the old `rd` is ignored).
            UnaryOp::Bnot => return self.evex(&evex::VPTERNLOGQ, rd, rn, rn, 0x33),
            UnaryOp::Ineg if self.has([&evex::VPSUBB, &evex::VPSUBW, &evex::VPSUBD, &evex::VPSUBQ][s]) => {
                let z = self.const512([0; 8]);
                return self.evex([&evex::VPSUBB, &evex::VPSUBW, &evex::VPSUBD, &evex::VPSUBQ][s], rd, z, rn, 0);
            }
            UnaryOp::Fneg | UnaryOp::Fabs => {
                let sign = 1u64 << (shape.lane_bits() - 1);
                let (mask, o): (u64, &'static EvexOp) = match (op == UnaryOp::Fneg, f32s) {
                    (true, true) => (sign, &evex::VPXORD),
                    (true, false) => (sign, &evex::VPXORQ),
                    (false, true) => (!sign & 0xffff_ffff, &evex::VPANDD),
                    (false, false) => (!sign, &evex::VPANDQ),
                };
                self.emit(MInst::EvexPoolBcst { op: o, ll: L512, rd, rn, bits: mask });
                return Ok(());
            }
            UnaryOp::Sqrt => return self.evex(if f32s { &evex::VSQRTPS } else { &evex::VSQRTPD }, rd, rn, rn, 0),
            UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::FTrunc | UnaryOp::Nearest => {
                let imm = match op {
                    UnaryOp::Floor => 9,
                    UnaryOp::Ceil => 10,
                    UnaryOp::FTrunc => 11,
                    _ => 8,
                };
                return self.evex(if f32s { &evex::VRNDSCALEPS } else { &evex::VRNDSCALEPD }, rd, rn, rn, imm);
            }
            UnaryOp::Round => {
                // Packed round-half-away-from-zero: `delta = almost_half | (rn & sign_mask)`
                // (`vpternlogq $0xF8`), then `vrndscale*(rn + delta, trunc)`.
                let sign_mask = self.splat_const512(shape, 1u64 << (shape.lane_bits() - 1));
                let almost_half = self.splat_const512(shape, if f32s { 0x3EFF_FFFF } else { 0x3FDF_FFFF_FFFF_FFFF });
                let (delta, sum) = (self.new_vec(), self.new_vec());
                self.ternary(delta, almost_half, rn, sign_mask, 0xF8)?;
                let (add, rnd) = if f32s {
                    (&evex::VADDPS, &evex::VRNDSCALEPS)
                } else {
                    (&evex::VADDPD, &evex::VRNDSCALEPD)
                };
                self.evex(add, sum, rn, delta, 0)?;
                return self.evex(rnd, rd, sum, sum, 11);
            }
            UnaryOp::SToF | UnaryOp::UToF => {
                let o: &'static EvexOp = match (op, f32s) {
                    (UnaryOp::SToF, true) => &evex::VCVTDQ2PS,
                    (UnaryOp::UToF, true) => &evex::VCVTUDQ2PS,
                    (UnaryOp::SToF, false) => &evex::VCVTQQ2PD,
                    _ => &evex::VCVTUQQ2PD,
                };
                if self.has(o) {
                    return self.evex(o, rd, rn, rn, 0);
                }
            }
            UnaryOp::FToSSat => {
                let is_i32 = shape == VecShape::I32x16;
                let cvt: &'static EvexOp = if is_i32 { &evex::VCVTTPS2DQ } else { &evex::VCVTTPD2QQ };
                if self.has(cvt) {
                    let raw = self.new_vec();
                    self.evex(cvt, raw, rn, rn, 0)?;
                    let lim_bits = if is_i32 {
                        2147483648.0f32.to_bits() as u64
                    } else {
                        9223372036854775808.0f64.to_bits()
                    };
                    let lim = self.splat_const512(shape, lim_bits);
                    let cmp: &'static EvexOp = if is_i32 { &evex::VCMPPS } else { &evex::VCMPPD };
                    let to_vec = self.mask_to_vec(shape).expect("32- and 64-bit lanes convert with AVX512F");
                    let (non_nan, pos_ovf) = (self.new_vec(), self.new_vec());
                    self.emit(MInst::EvexCmpVec { cmp, to_vec, rd: non_nan, rn, rm: rn, imm: 7 });
                    self.emit(MInst::EvexCmpVec { cmp, to_vec, rd: pos_ovf, rn: lim, rm: rn, imm: 2 });
                    // `(raw & non_nan) ^ pos_ovf` = truth table `0x6A`.
                    return self.ternary(rd, raw, non_nan, pos_ovf, 0x6A);
                }
            }
            UnaryOp::FToUSat => {
                let is_i32 = shape == VecShape::I32x16;
                let cvt: &'static EvexOp = if is_i32 { &evex::VCVTTPS2UDQ } else { &evex::VCVTTPD2UQQ };
                if self.has(cvt) {
                    let zero = self.const512([0; 8]);
                    let clamped = self.new_vec();
                    let max_op: &'static EvexOp = if is_i32 { &evex::VMAXPS } else { &evex::VMAXPD };
                    self.evex(max_op, clamped, rn, zero, 0)?;
                    return self.evex(cvt, rd, clamped, clamped, 0);
                }
            }
            UnaryOp::Popcnt if shape == VecShape::I8x64 && self.has(&evex::VPSHUFB) => {
                const LUT_LO: u64 = u64::from_le_bytes([0, 1, 1, 2, 1, 2, 2, 3]);
                const LUT_HI: u64 = u64::from_le_bytes([1, 2, 2, 3, 2, 3, 3, 4]);
                let mask = self.splat_const512(VecShape::I8x64, 0x0f);
                let lut = self.const512([LUT_LO, LUT_HI, LUT_LO, LUT_HI, LUT_LO, LUT_HI, LUT_LO, LUT_HI]);
                let (lo, shr, hi, c_lo, c_hi) =
                    (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
                self.evex(&evex::VPANDQ, lo, rn, mask, 0)?;
                self.evex(&evex::VPSRLW_I, shr, rn, rn, 4)?;
                self.evex(&evex::VPANDQ, hi, shr, mask, 0)?;
                self.evex(&evex::VPSHUFB, c_lo, lut, lo, 0)?;
                self.evex(&evex::VPSHUFB, c_hi, lut, hi, 0)?;
                return self.evex(&evex::VPADDB, rd, c_lo, c_hi, 0);
            }
            UnaryOp::Popcnt if matches!(shape, VecShape::I32x16 | VecShape::I64x8) => {
                let o = if shape == VecShape::I32x16 { &evex::VPOPCNTD } else { &evex::VPOPCNTQ };
                if self.has(o) {
                    return self.evex(o, rd, rn, rn, 0);
                }
            }
            UnaryOp::Clz if matches!(shape, VecShape::I32x16 | VecShape::I64x8) => {
                let o = if shape == VecShape::I32x16 { &evex::VPLZCNTD } else { &evex::VPLZCNTQ };
                if self.has(o) {
                    return self.evex(o, rd, rn, rn, 0);
                }
            }
            _ => {}
        }
        // Anything without its 512-bit feature: the 256-bit lowering on each half.
        let half = shape.narrower().expect("512-bit shape");
        let hi = self.hi256(rn)?;
        let (r_lo, r_hi) = (self.new_vec(), self.new_vec());
        self.vunary(op, half, r_lo, rn)?;
        self.vunary(op, half, r_hi, hi)?;
        self.join256(rd, r_lo, r_hi)
    }

    fn lower_vbinary512(&mut self, inst: Inst, op: BinaryOp, shape: VecShape, args: [Value; 2], rd: Reg) -> R<()> {
        if self.try_lower_qword_minmax(inst, op, shape, args, rd) {
            return Ok(());
        }
        if self.try_lower_const_rotate(inst, op, shape, args, rd)? {
            return Ok(());
        }
        // Bitwise select `a ^ ((a ^ b) & m)` / `(b & m) | (a & ~m)`: `vpternlogq`.
        if matches!(op, BinaryOp::Bxor | BinaryOp::Bor) && self.fuse_bitselect(inst, op, 512, args, rd) {
            return Ok(());
        }
        // Generalized 3-input bitwise DAGs -> single `vpternlogq` (before `fuse_xor3`
        // so e.g. `(a & b) ^ (a & c) ^ (b & c)` fuses all 5 ops into one `vpternlogq $0xe8`).
        if matches!(op, BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor) && self.fuse_ternlog_dag(inst, 512, rd) {
            return Ok(());
        }
        // a ^ b ^ c: `vpternlogq $0x96`.
        if op == BinaryOp::Bxor && self.fuse_xor3(inst, 512, args, rd) {
            return Ok(());
        }
        // (~a) & b, a & (~b): `vpandnq`.
        if op == BinaryOp::Band {
            for (k, other) in [(0, 1), (1, 0)] {
                if let Some(x) = self.fuse_bnot512(args[k], inst) {
                    let rn = self.reg(x);
                    let rm = self.reg(args[other]);
                    return self.evex(&evex::VPANDNQ, rd, rn, rm, 0);
                }
            }
        }
        if matches!(op, BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr | BinaryOp::Rotl | BinaryOp::Rotr)
            && self.try_lower_vshift_rotate_512(inst, op, shape, args, rd)?
        {
            return Ok(());
        }
        if self.try_fuse_evex_bcst_binary(inst, op, shape, args, rd) {
            return Ok(());
        }
        self.vbinary512(inst, op, shape, rd, args)
    }

    fn vshift_const_512(&mut self, op: BinaryOp, shape: VecShape, rd: Reg, rn: Reg, k: u8) -> R<()> {
        if k == 0 {
            self.emit(MInst::VMov { rd, rn });
            return Ok(());
        }
        let s = lane_index(shape);
        let add = [&evex::VPADDB, &evex::VPADDW, &evex::VPADDD, &evex::VPADDQ][s];
        if op == BinaryOp::Ishl && k == 1 && self.has(add) {
            return self.evex(add, rd, rn, rn, 0);
        }
        if shape == VecShape::I8x64 {
            if self.has(&evex::VPSLLW_I) {
                match op {
                    BinaryOp::Ishl | BinaryOp::Ushr => {
                        let (eop, lane_mask) = if op == BinaryOp::Ishl {
                            (&evex::VPSLLW_I, (0xffu8 << k) as u64)
                        } else {
                            (&evex::VPSRLW_I, (0xffu8 >> k) as u64)
                        };
                        let t = self.new_vec();
                        self.evex(eop, t, rn, rn, k)?;
                        let m = self.splat_const512(VecShape::I8x64, lane_mask);
                        return self.evex(&evex::VPANDQ, rd, t, m, 0);
                    }
                    BinaryOp::Sshr if k == 7 => {
                        let z = self.const512([0; 8]);
                        self.emit(MInst::EvexCmpVec {
                            cmp: &evex::VPCMPB,
                            to_vec: &evex::VPMOVM2B,
                            rd,
                            rn,
                            rm: z,
                            imm: 1,
                        });
                        return Ok(());
                    }
                    BinaryOp::Sshr => {
                        // Exact for all i8 and k in 1..7: ((x >>_u k) ^ bias) - bias.
                        // `(t1 & mask) ^ bias` is `vpternlogq $0x6a`.
                        let t1 = self.new_vec();
                        self.evex(&evex::VPSRLW_I, t1, rn, rn, k)?;
                        let m = self.splat_const512(VecShape::I8x64, (0xffu8 >> k) as u64);
                        let bias = self.splat_const512(VecShape::I8x64, (0x80u8 >> k) as u64);
                        let t2 = self.new_vec();
                        self.ternary(t2, t1, m, bias, 0x6A)?;
                        return self.evex(&evex::VPSUBB, rd, t2, bias, 0);
                    }
                    _ => unreachable!(),
                }
            }
            // No AVX512BW (AVX512F implies AVX2): two 256-bit constant shifts.
            let hi = self.hi256(rn)?;
            let (r_lo, r_hi) = (self.new_vec(), self.new_vec());
            self.vshift_const_256(op, VecShape::I8x32, r_lo, rn, k);
            self.vshift_const_256(op, VecShape::I8x32, r_hi, hi, k);
            return self.join256(rd, r_lo, r_hi);
        }
        let which = match op {
            BinaryOp::Ishl => 0,
            BinaryOp::Ushr => 1,
            _ => 2,
        };
        let imm: [[&'static EvexOp; 3]; 3] = [
            [&evex::VPSLLW_I, &evex::VPSRLW_I, &evex::VPSRAW_I],
            [&evex::VPSLLD_I, &evex::VPSRLD_I, &evex::VPSRAD_I],
            [&evex::VPSLLQ_I, &evex::VPSRLQ_I, &evex::VPSRAQ_I],
        ];
        let o = imm[s - 1][which];
        if self.has(o) {
            return self.evex(o, rd, rn, rn, k);
        }
        // `i16x32` without AVX512BW: two 256-bit AVX2 shifts.
        let half = shape.narrower().expect("512-bit shape");
        let hi = self.hi256(rn)?;
        let (r_lo, r_hi) = (self.new_vec(), self.new_vec());
        self.vshift_const_256(op, half, r_lo, rn, k);
        self.vshift_const_256(op, half, r_hi, hi, k);
        self.join256(rd, r_lo, r_hi)
    }

    fn vrotate_const_512(&mut self, op: BinaryOp, shape: VecShape, rd: Reg, rn: Reg, k: u8) -> R<()> {
        if k == 0 {
            self.emit(MInst::VMov { rd, rn });
            return Ok(());
        }
        if matches!(shape, VecShape::I32x16 | VecShape::I64x8) {
            let eop = match (shape, op) {
                (VecShape::I32x16, BinaryOp::Rotl) => &evex::VPROLD_I,
                (VecShape::I32x16, BinaryOp::Rotr) => &evex::VPRORD_I,
                (VecShape::I64x8, BinaryOp::Rotl) => &evex::VPROLQ_I,
                _ => &evex::VPRORQ_I,
            };
            return self.evex(eop, rd, rn, rn, k);
        }
        let w = shape.lane_bits() as u8;
        let left = if op == BinaryOp::Rotl { k } else { w - k };
        let right = w - left;
        if self.has(&evex::VPSLLW_I) {
            if shape == VecShape::I16x32 {
                if left == 8 {
                    let bits = Self::byte_rotate_mask(2, 1);
                    let m = self.const512([bits[0], bits[1], bits[0], bits[1], bits[0], bits[1], bits[0], bits[1]]);
                    return self.evex(&evex::VPSHUFB, rd, rn, m, 0);
                }
                let (hi, lo) = (self.new_vec(), self.new_vec());
                self.evex(&evex::VPSLLW_I, hi, rn, rn, left)?;
                self.evex(&evex::VPSRLW_I, lo, rn, rn, right)?;
                return self.evex(&evex::VPORQ, rd, hi, lo, 0);
            }
            // `i8x64`: `(mask & (rn << left)) | (~mask & (rn >>_u right))` via `vpternlogq $0xca`.
            let (hi, lo) = (self.new_vec(), self.new_vec());
            self.evex(&evex::VPSLLW_I, hi, rn, rn, left)?;
            self.evex(&evex::VPSRLW_I, lo, rn, rn, right)?;
            let mask = self.splat_const512(VecShape::I8x64, (0xffu8 << left) as u64);
            return self.ternary(rd, mask, hi, lo, 0xCA);
        }
        let half = shape.narrower().expect("512-bit shape");
        let hi = self.hi256(rn)?;
        let (r_lo, r_hi) = (self.new_vec(), self.new_vec());
        self.vrotate_const_256(op, half, r_lo, rn, k);
        self.vrotate_const_256(op, half, r_hi, hi, k);
        self.join256(rd, r_lo, r_hi)
    }

    fn vshift_uniform_512_i8(&mut self, op: BinaryOp, rd: Reg, rn: Reg, xcnt: Reg) -> R<()> {
        const LOW_BYTES: u64 = 0x00ff_00ff_00ff_00ff;
        let mask = self.const512([LOW_BYTES; 8]);
        match op {
            BinaryOp::Ishl => {
                let (lo0, lo, hi0, hi) = (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
                self.evex(&evex::VPSLLW, lo0, rn, xcnt, 0)?;
                self.evex(&evex::VPANDQ, lo, lo0, mask, 0)?;
                self.evex(&evex::VPANDNQ, hi0, mask, rn, 0)?;
                self.evex(&evex::VPSLLW, hi, hi0, xcnt, 0)?;
                self.evex(&evex::VPORQ, rd, lo, hi, 0)
            }
            BinaryOp::Ushr => {
                let (lo0, lo, hi0, hi) = (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
                self.evex(&evex::VPANDQ, lo0, rn, mask, 0)?;
                self.evex(&evex::VPSRLW, lo, lo0, xcnt, 0)?;
                self.evex(&evex::VPSRLW, hi0, rn, xcnt, 0)?;
                self.evex(&evex::VPANDNQ, hi, mask, hi0, 0)?;
                self.evex(&evex::VPORQ, rd, lo, hi, 0)
            }
            BinaryOp::Sshr => {
                let (hi0, hi, lo0, lo1, lo) = (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
                self.evex(&evex::VPSRAW, hi0, rn, xcnt, 0)?;
                self.evex(&evex::VPANDNQ, hi, mask, hi0, 0)?;
                self.evex(&evex::VPSLLW_I, lo0, rn, rn, 8)?;
                self.evex(&evex::VPSRAW, lo1, lo0, xcnt, 0)?;
                self.evex(&evex::VPSRLW_I, lo, lo1, lo1, 8)?;
                self.evex(&evex::VPORQ, rd, lo, hi, 0)
            }
            _ => unreachable!(),
        }
    }

    fn vrotate_uniform_512_i8(&mut self, op: BinaryOp, rd: Reg, rn: Reg, xcnt: Reg) -> R<()> {
        const LOW_BYTES: u64 = 0x00ff_00ff_00ff_00ff;
        let mask = self.const512([LOW_BYTES; 8]);
        let (e, e_hi, ee, o, o_lo, oo) =
            (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
        self.evex(&evex::VPANDQ, e, rn, mask, 0)?;
        self.evex(&evex::VPSLLW_I, e_hi, e, e, 8)?;
        self.evex(&evex::VPORQ, ee, e, e_hi, 0)?;
        self.evex(&evex::VPANDNQ, o, mask, rn, 0)?;
        self.evex(&evex::VPSRLW_I, o_lo, o, o, 8)?;
        self.evex(&evex::VPORQ, oo, o, o_lo, 0)?;
        let (lo0, lo, hi0, hi) = (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
        if op == BinaryOp::Rotl {
            self.evex(&evex::VPSLLW, lo0, ee, xcnt, 0)?;
            self.evex(&evex::VPSRLW_I, lo, lo0, lo0, 8)?;
            self.evex(&evex::VPSLLW, hi0, oo, xcnt, 0)?;
            self.evex(&evex::VPANDNQ, hi, mask, hi0, 0)?;
        } else {
            self.evex(&evex::VPSRLW, lo0, ee, xcnt, 0)?;
            self.evex(&evex::VPANDQ, lo, lo0, mask, 0)?;
            self.evex(&evex::VPSRLW, hi0, oo, xcnt, 0)?;
            self.evex(&evex::VPSLLW_I, hi, hi0, hi0, 8)?;
        }
        self.evex(&evex::VPORQ, rd, lo, hi, 0)
    }

    fn try_lower_vshift_rotate_512(
        &mut self,
        inst: Inst,
        op: BinaryOp,
        shape: VecShape,
        args: [Value; 2],
        rd: Reg,
    ) -> R<bool> {
        let is_rot = matches!(op, BinaryOp::Rotl | BinaryOp::Rotr);
        let s = lane_index(shape);
        // 1. Constant splat count.
        if let Some(k) = self.const_splat512(args[1], shape) {
            let k = (k % u64::from(shape.lane_bits())) as u8;
            self.consume(args[1]);
            let rn = self.reg(args[0]);
            if is_rot {
                self.vrotate_const_512(op, shape, rd, rn, k)?;
            } else {
                self.vshift_const_512(op, shape, rd, rn, k)?;
            }
            return Ok(true);
        }
        // 2. Direct 512-bit variable rotates on i32x16 / i64x8 (1 instruction).
        if is_rot && matches!(shape, VecShape::I32x16 | VecShape::I64x8) {
            let eop = match (shape, op) {
                (VecShape::I32x16, BinaryOp::Rotl) => &evex::VPROLVD,
                (VecShape::I32x16, BinaryOp::Rotr) => &evex::VPRORVD,
                (VecShape::I64x8, BinaryOp::Rotl) => &evex::VPROLVQ,
                _ => &evex::VPRORVQ,
            };
            let rn = self.reg(args[0]);
            let rm = self.reg(args[1]);
            self.evex(eop, rd, rn, rm, 0)?;
            return Ok(true);
        }
        // 3. Uniform runtime splat for i8x64, or i16x32 without AVX512BW.
        let has_var = s > 0 && (s >= 2 || self.has(&evex::VPSLLVW));
        let need_opp = is_rot && shape != VecShape::I8x64;
        if !has_var
            && let Some((xcnt, xopp)) = self.uniform_shift_xmm(args[1], shape, inst, need_opp, false)
        {
            let rn = self.reg(args[0]);
            if shape == VecShape::I8x64 && self.has(&evex::VPSLLW) {
                if is_rot {
                    self.vrotate_uniform_512_i8(op, rd, rn, xcnt)?;
                } else {
                    self.vshift_uniform_512_i8(op, rd, rn, xcnt)?;
                }
            } else {
                let half = shape.narrower().expect("512-bit shape");
                let hi = self.hi256(rn)?;
                let (r_lo, r_hi) = (self.new_vec(), self.new_vec());
                if is_rot {
                    self.vrotate_uniform_256(op, half, r_lo, rn, xcnt, xopp);
                    self.vrotate_uniform_256(op, half, r_hi, hi, xcnt, xopp);
                } else {
                    self.vshift_uniform_256(op, half, r_lo, rn, xcnt);
                    self.vshift_uniform_256(op, half, r_hi, hi, xcnt);
                }
                self.join256(rd, r_lo, r_hi)?;
            }
            return Ok(true);
        }
        // 4. Per-lane variable shifts on i16x32 (BW) / i32x16 / i64x8.
        if !is_rot && s > 0 {
            let which = match op {
                BinaryOp::Ishl => 0,
                BinaryOp::Ushr => 1,
                _ => 2,
            };
            let var: [[&'static EvexOp; 3]; 3] = [
                [&evex::VPSLLVW, &evex::VPSRLVW, &evex::VPSRAVW],
                [&evex::VPSLLVD, &evex::VPSRLVD, &evex::VPSRAVD],
                [&evex::VPSLLVQ, &evex::VPSRLVQ, &evex::VPSRAVQ],
            ];
            let o = var[s - 1][which];
            if self.has(o) {
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                let m = self.splat_const512(shape, u64::from(shape.lane_bits() - 1));
                let count = self.new_vec();
                self.evex(&evex::VPANDQ, count, rm, m, 0)?;
                self.evex(o, rd, rn, count, 0)?;
                return Ok(true);
            }
        }
        // 5. Per-lane variable rotates on i16x32 with AVX512BW.
        if is_rot && shape == VecShape::I16x32 && self.has(&evex::VPSLLVW) {
            let rn = self.reg(args[0]);
            let rm = self.reg(args[1]);
            let mconst = self.splat_const512(shape, 15);
            let wconst = self.splat_const512(shape, 16);
            let (amt, opp, hi, lo) = (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
            self.evex(&evex::VPANDQ, amt, rm, mconst, 0)?;
            self.evex(&evex::VPSUBW, opp, wconst, amt, 0)?;
            let (lcnt, rcnt) = if op == BinaryOp::Rotl { (amt, opp) } else { (opp, amt) };
            self.evex(&evex::VPSLLVW, hi, rn, lcnt, 0)?;
            self.evex(&evex::VPSRLVW, lo, rn, rcnt, 0)?;
            self.evex(&evex::VPORQ, rd, hi, lo, 0)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Two independent, single-use loads leave one register free when
    /// the second becomes a memory operand. Keep the original argument
    /// order, including for floating-point operations with NaN inputs.
    fn paired_load512(&mut self, [x, y]: [Value; 2], user: Inst) -> Option<AMode> {
        let left = self.fusable(x, user)?;
        if !matches!(self.f.inst(left), InstData::Load { ty: Type::V512, .. }) {
            return None;
        }
        let d = self.fusable(y, user)?;
        let InstData::Load { ty: Type::V512, addr, offset, .. } = *self.f.inst(d) else { return None };
        // Preserve RIP-relative loads and independently scheduled stack reloads.
        let base = self.f.value_inst_data(self.f.resolve(addr));
        if matches!(base, Some(InstData::SymbolAddr { .. } | InstData::StackAddr { .. })) {
            return None;
        }
        self.fuse(d);
        Some(self.amode(addr, i64::from(offset), d))
    }

    fn vbinary512(&mut self, inst: Inst, op: BinaryOp, shape: VecShape, rd: Reg, args: [Value; 2]) -> R<()> {
        let s = lane_index(shape);
        let f32s = shape == VecShape::F32x16;
        let native: Option<&'static EvexOp> = match op {
            BinaryOp::Iadd => Some([&evex::VPADDB, &evex::VPADDW, &evex::VPADDD, &evex::VPADDQ][s]),
            BinaryOp::Isub => Some([&evex::VPSUBB, &evex::VPSUBW, &evex::VPSUBD, &evex::VPSUBQ][s]),
            BinaryOp::Imul => [None, Some(&evex::VPMULLW), Some(&evex::VPMULLD), Some(&evex::VPMULLQ)][s],
            BinaryOp::Band => Some(&evex::VPANDQ),
            BinaryOp::Bor => Some(&evex::VPORQ),
            BinaryOp::Bxor => Some(&evex::VPXORQ),
            BinaryOp::Smin => Some([&evex::VPMINSB, &evex::VPMINSW, &evex::VPMINSD, &evex::VPMINSQ][s]),
            BinaryOp::Smax => Some([&evex::VPMAXSB, &evex::VPMAXSW, &evex::VPMAXSD, &evex::VPMAXSQ][s]),
            BinaryOp::Umin => Some([&evex::VPMINUB, &evex::VPMINUW, &evex::VPMINUD, &evex::VPMINUQ][s]),
            BinaryOp::Umax => Some([&evex::VPMAXUB, &evex::VPMAXUW, &evex::VPMAXUD, &evex::VPMAXUQ][s]),
            BinaryOp::Fadd | BinaryOp::FaddFast => Some(if f32s { &evex::VADDPS } else { &evex::VADDPD }),
            BinaryOp::Fsub | BinaryOp::FsubFast => Some(if f32s { &evex::VSUBPS } else { &evex::VSUBPD }),
            BinaryOp::Fmul | BinaryOp::FmulFast => Some(if f32s { &evex::VMULPS } else { &evex::VMULPD }),
            BinaryOp::Fdiv => Some(if f32s { &evex::VDIVPS } else { &evex::VDIVPD }),
            _ => None,
        };
        if let Some(o) = native.filter(|o| self.has(o)) {
            // Long-latency divides benefit from scheduling the divisor
            // load independently, especially for unaligned data.
            if op != BinaryOp::Fdiv
                && let Some(mem) = self.paired_load512(args, inst)
            {
                let rn = self.reg(args[0]);
                self.emit(MInst::EvexBinMem { op: o, ll: VecLen::L512, rd, rn, mem });
                return Ok(());
            }
            let rn = self.reg(args[0]);
            let rm = self.reg(args[1]);
            return self.evex(o, rd, rn, rm, 0);
        }
        let rn = self.reg(args[0]);
        let rm = self.reg(args[1]);
        if op == BinaryOp::Imul && shape == VecShape::I64x8 {
            // No `vpmullq` (AVX512DQ): the low 64 bits of the product from
            // three 32x32 multiplies, `lo(a)*lo(b) + (hi(a)*lo(b) + lo(a)*hi(b)) << 32`.
            let (a_hi, b_hi) = (self.new_vec(), self.new_vec());
            self.evex(&evex::VPSRLQ_I, a_hi, rn, rn, 32)?;
            self.evex(&evex::VPSRLQ_I, b_hi, rm, rm, 32)?;
            let (lo, t1, t2) = (self.new_vec(), self.new_vec(), self.new_vec());
            self.evex(&evex::VPMULUDQ, lo, rn, rm, 0)?;
            self.evex(&evex::VPMULUDQ, t1, a_hi, rm, 0)?;
            self.evex(&evex::VPMULUDQ, t2, rn, b_hi, 0)?;
            let (cross, shifted) = (self.new_vec(), self.new_vec());
            self.evex(&evex::VPADDQ, cross, t1, t2, 0)?;
            self.evex(&evex::VPSLLQ_I, shifted, cross, cross, 32)?;
            return self.evex(&evex::VPADDQ, rd, lo, shifted, 0);
        }
        if op == BinaryOp::Fcopysign {
            // The sign of `rm`, the rest of `rn`: `vpternlog{d,q} $0xD8` with `{1toN}` broadcast sign mask.
            let sign = 1u64 << (shape.lane_bits() - 1);
            let o: &'static EvexOp = if f32s { &evex::VPTERNLOGD } else { &evex::VPTERNLOGQ };
            self.emit(MInst::EvexTernPoolBcst { op: o, ll: L512, rd, ra: rn, rb: rm, bits: sign, imm: 0xD8 });
            return Ok(());
        }
        // Rust float min/max (NaN and signed-zero rules), 8-bit shifts and
        // multiplies, and byte/word lanes without AVX512BW: two halves.
        let half = shape.narrower().expect("512-bit shape");
        let (a_hi, b_hi) = (self.hi256(rn)?, self.hi256(rm)?);
        let (r_lo, r_hi) = (self.new_vec(), self.new_vec());
        self.vbinary256(op, half, r_lo, rn, rm)?;
        self.vbinary256(op, half, r_hi, a_hi, b_hi)?;
        self.join256(rd, r_lo, r_hi)
    }

    /// If `v` is a fusable `~x` (`vbnot`, or `vbxor` with all ones), fuses
    /// it and returns `x`.
    fn fuse_bnot512(&mut self, v: Value, user: Inst) -> Option<Value> {
        let d = self.fusable(v, user)?;
        match *self.f.inst(d) {
            InstData::VUnary { op: UnaryOp::Bnot, arg, .. } => {
                self.fuse(d);
                Some(arg)
            }
            InstData::VBinary { op: BinaryOp::Bxor, args: [a, b], .. } => {
                let ones = |me: &Self, x: Value| me.const_words(x).is_some_and(|w| w.len() == 8 && w.iter().all(|&w| w == u64::MAX));
                let (x, c) = if ones(self, b) {
                    (a, b)
                } else if ones(self, a) {
                    (b, a)
                } else {
                    return None;
                };
                self.fuse(d);
                self.consume(c);
                Some(x)
            }
            _ => None,
        }
    }

    /// The bitmask of a compare whose lanes are as wide as the mask's,
    /// used by nothing else: one `vpcmp`/`vcmpp*` into `k1`, and `kmov` to
    /// `rd`, with no mask vector in between (`simd_bitmask(simd_lt(a, b))`,
    /// what the AVX-512 `_mm512_cmp*_mask` intrinsics are).
    fn fuse_compare_bitmask(&mut self, shape: VecShape, arg: Value, user: Inst, rd: Reg) -> bool {
        let Some(d) = self.fusable(arg, user) else { return false };
        let (cmp, imm, a, b): (&'static EvexOp, u8, Value, Value) = match *self.f.inst(d) {
            InstData::VIcmp { cc, shape: cs, args } if cs.lane_bits() == shape.lane_bits() => {
                let (imm, unsigned) = icmp_predicate(cc);
                let s = lane_index(cs);
                let cmp: &'static EvexOp = if unsigned {
                    [&evex::VPCMPUB, &evex::VPCMPUW, &evex::VPCMPUD, &evex::VPCMPUQ][s]
                } else {
                    [&evex::VPCMPB, &evex::VPCMPW, &evex::VPCMPD, &evex::VPCMPQ][s]
                };
                (cmp, imm, args[0], args[1])
            }
            InstData::VFcmp { cc, shape: cs, args } if cs.lane_bits() == shape.lane_bits() => {
                let (imm, swap) = fcmp_predicate(cc);
                let cmp: &'static EvexOp = if cs == VecShape::F32x16 { &evex::VCMPPS } else { &evex::VCMPPD };
                let (a, b) = if swap { (args[1], args[0]) } else { (args[0], args[1]) };
                (cmp, imm, a, b)
            }
            _ => return false,
        };
        // 32 and 64 lanes are bytes and words, whose compares need
        // AVX512BW, which `kmovd`/`kmovq` need too.
        let kw = match shape.lanes() {
            64 => KWidth::Q,
            32 => KWidth::D,
            _ => KWidth::W,
        };
        if !self.has(cmp) {
            return false;
        }
        self.fuse(d);
        // A pool reference can save a broadcast or a rematerialization
        // even when the constant was defined outside this block. Only
        // immutable bits qualify. Keep shared values in registers and
        // keep the shorter splat literals when optimizing for size.
        if matches!(self.f.inst(d), InstData::VIcmp { cc: IntCC::Eq, .. }) && self.can_compare_literal() {
            let op = [&evex::VPCMPEQB, &evex::VPCMPEQW, &evex::VPCMPEQD, &evex::VPCMPEQQ][lane_index(shape)];
            for (input, literal) in [(a, b), (b, a)] {
                if self.c.uses[self.f.resolve(literal).index()] != 1 {
                    continue;
                }
                // A single use in a loop can execute many times. Preserve a
                // one-time load in its preheader, including planned hoists.
                let literal = self.f.resolve(literal);
                let Some(def) = self.f.value_inst(literal) else { continue };
                let owner = |i: Inst| self.c.loop_of.get(self.c.inst_block[i.index()] as usize);
                if self.is_hoisted(literal) || owner(def) != owner(d) {
                    continue;
                }
                let Some(words) = self.const_words(literal) else { continue };
                let Ok(bits) = <[u64; 8]>::try_from(words.as_slice()) else { continue };
                if bits == [0; 8] || bits == [u64::MAX; 8] {
                    continue;
                }
                let rn = self.reg(input);
                let idx = self.const512_idx(bits);
                self.c.pool_compares += 1;
                self.emit(MInst::EvexEqPool { op, kw, rd, rn, idx });
                return true;
            }
        }
        let rn = self.reg(a);
        let rm = self.reg(b);
        self.emit(MInst::EvexToGpr { op: cmp, ll: L512, kw, rd, rn, rm, imm });
        true
    }

    /// `rd` (a general register) = the sign bit of every lane of `rn`.
    fn vbitmask512(&mut self, shape: VecShape, rd: Reg, rn: Reg) -> R<()> {
        let s = lane_index(shape);
        let kw = [KWidth::Q, KWidth::D, KWidth::W, KWidth::W][s];
        let k_ok = match kw {
            KWidth::W => true,
            _ => self.c.features.avx512bw,
        };
        let to_k: &'static EvexOp = [&evex::VPMOVB2M, &evex::VPMOVW2M, &evex::VPMOVD2M, &evex::VPMOVQ2M][s];
        if k_ok && self.has(to_k) {
            self.emit(MInst::EvexToGpr { op: to_k, ll: VecLen::L512, kw, rd, rn, rm: rn, imm: 0 });
            return Ok(());
        }
        if s >= 2 {
            // AVX512F alone: the lanes below zero (`vpcmp{d,q} $1`).
            let z = self.const512([0; 8]);
            let op = if s == 2 { &evex::VPCMPD } else { &evex::VPCMPQ };
            self.emit(MInst::EvexToGpr { op, ll: VecLen::L512, kw, rd, rn, rm: z, imm: 1 });
            return Ok(());
        }
        // Bytes and words without AVX512BW: each 128-bit quarter, shifted
        // into place.
        let half = shape.half();
        let n = half.lanes() as u8;
        let sz = if shape.lanes() == 64 { Sz::Q } else { Sz::L };
        let mut acc = None;
        for q in 0..4u8 {
            let part = self.quarter(rn, q)?;
            let m = self.new_int();
            self.vbitmask128(half, m, part);
            let shifted = if q == 0 {
                m
            } else {
                let t = self.new_int();
                self.emit(MInst::ShiftImm { op: ShOp::Shl, sz, rd: t, rn: m, amt: q * n });
                t
            };
            acc = Some(match acc {
                None => shifted,
                Some(a) => {
                    let r = if q == 3 { rd } else { self.new_int() };
                    self.emit(MInst::Alu { op: AluOp::Or, sz, flags: false, rd: r, rn: a, rm: shifted });
                    r
                }
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adjacent_widenings_require_the_same_source_order_and_extension() {
        for (src, first, signed, shared, expected) in [
            ("x", 8, false, false, true),
            ("x", 24, false, false, true),
            ("y", 24, false, false, false),
            ("x", 7, false, false, false),
            ("x", 8, true, false, false),
            ("x", 8, false, true, false),
        ] {
            let op = if signed { "sx" } else { "zx" };
            let keep = if shared { "store a, p" } else { "" };
            let ir = format!(
                "decl @__forge_x86_vpmovzxbd_256(v128) -> v256 import
decl @__forge_x86_vpmovsxbd_256(v128) -> v256 import
func @w(v128, v128, i64) -> v512 export target_features \"avx512f\" {{
block0(x: v128, y: v128, p: i64):
  h = shuffle x, {src}, [{first}, 9, 10, 11, 12, 13, 14, 15, 2, 1, 0, 3, 5, 6, 8, 9]
  a = call @__forge_x86_vpmovzxbd_256(x)
  b = call @__forge_x86_vpmov{op}bd_256(h)
  {keep}
  r = vconcat a, b
  return r
}}"
            );
            let m = forge_ir::parse::parse_module(&ir).unwrap();
            forge_ir::verify::verify_module(&m).unwrap();
            let (_, f) = m.defined_funcs().next().unwrap();
            let mut c = LowerCtx::default();
            c.set_features(crate::X86Features::of(&m.decls, f), true, true);
            Lower { f, decls: &m.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
            let joined = c.insts.iter().any(|mi| matches!(mi, MInst::Evex { op, ll: L512, .. } if op.name == "vpmovzxbd"));
            assert_eq!(joined, expected, "{ir}\n{:?}", c.insts);
        }
    }
}
