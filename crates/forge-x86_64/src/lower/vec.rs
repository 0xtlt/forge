//! Lowering of 128- and 256-bit vector instructions.
//!
//! Operations without a native lowering on the target (per-lane
//! variable shifts, unsigned conversions, `round`, ...) are done lane by
//! lane (64-bit min/max are `pcmpgtq` and a blend, byte popcount two
//! nibble lookups, 8-bit shifts word shifts and a mask): the operands are
//! stored to scratch stack slots, each lane goes through the scalar
//! lowering, and the result is loaded back.

use crate::encode::VecLen;
use crate::evex::{self, EvexOp};

use super::*;

fn size_of(shape: VecShape) -> u8 {
    shape.lane_bits().trailing_zeros() as u8 - 3
}

type LaneOp<'a, 'op> = dyn FnMut(&mut Lower<'a>, Reg, Reg, Option<Reg>) -> R<()> + 'op;

impl<'a> Lower<'a> {
    /// Building a vector from a scalar and otherwise zero lanes takes
    /// just VMOVD/Q: a VEX write also clears the upper YMM and ZMM bits.
    fn scalar_low_lane(&self, mut v: Value, mut user: Inst) -> Option<(Sz, Value)> {
        loop {
            let d = self.fusable(v, user)?;
            match *self.f.inst(d) {
                InstData::VConcat { args: [lo, hi] } if self.zero_vector(hi).is_some() => v = lo,
                InstData::InsertLane { shape: VecShape::I64x2, lane: 1, args: [lo, hi] } if self.iconst(hi) == Some(0) => v = lo,
                InstData::InsertLane { shape: shape @ (VecShape::I64x2 | VecShape::I32x4), lane: 0, args: [base, x] }
                    if self.zero_vector(base).is_some() => {
                    if let Some(&InstData::Unary { op: UnaryOp::Uext, arg, .. }) = self.f.value_inst_data(self.f.resolve(x))
                        && self.ty(arg) == Type::I32
                    {
                        return Some((Sz::L, self.f.resolve(arg)));
                    }
                    return Some((Sz::from_bits(shape.lane_bits()), self.f.resolve(x)));
                }
                _ => return None,
            }
            user = d;
        }
    }

    pub(super) fn lower_vector(&mut self, inst: Inst) -> R<()> {
        if self.c.avx
            && let InstData::VConcat { args: [lo, hi] } = *self.f.inst(inst)
            && self.zero_vector(hi).is_some()
            && let Some((sz, scalar)) = self.scalar_low_lane(lo, inst)
        {
            self.c.uses[scalar.index()] += 1;
            self.consume(lo);
            self.consume(hi);
            let rn = self.reg(scalar);
            let rd = self.vreg(self.f.first_result(inst));
            self.emit(MInst::GprToXmm { sz, rd, rn });
            return Ok(());
        }
        if self.is_v512_inst(inst) {
            return self.lower_vector512(inst);
        }
        let f = self.f;
        let rd = self.vreg(f.first_result(inst));
        match *f.inst(inst) {
            InstData::Vconst { bits } => self.emit(MInst::VConst { rd, bits }),
            InstData::VConcat { args: [lo, hi] } => {
                let (rlo, rhi) = (f.resolve(lo), f.resolve(hi));
                if let (Some(InstData::Vconst { bits: lo_bits }), Some(InstData::Vconst { bits: hi_bits })) = (
                    f.value_inst_data(rlo),
                    f.value_inst_data(rhi),
                ) {
                    let bits = [lo_bits[0], lo_bits[1], hi_bits[0], hi_bits[1]];
                    self.consume(lo);
                    self.consume(hi);
                    self.emit(MInst::VConst256 { rd, bits });
                } else if self.c.avx
                    && rlo == rhi
                    && let Some(d) = f.value_inst(rlo)
                    && self.c.inst_block[d.index()] == self.c.inst_block[inst.index()]
                    && self.c.uses[rlo.index()] == 2
                    && !self.c.fused[d.index()]
                    && self.c.hoist_to[d.index()] == NONE
                    && let InstData::Load { ty: Type::V128, flags, addr, offset } = *f.inst(d)
                    && !flags.contains(MemFlags::VOLATILE)
                    && self.c.inst_color[d.index()] == self.c.inst_color[inst.index()]
                {
                    // `vconcat(load.v128(p), load.v128(p))` -> one `vbroadcasti128`/`vbroadcastf128`.
                    self.fuse(d);
                    let op = if self.c.avx2 { sse::VBROADCASTI128 } else { sse::BROADCASTF128 };
                    if let Some(&InstData::SymbolAddr { sym, offset: base }) = f.value_inst_data(f.resolve(addr))
                        && let Some(off) = offset.checked_add(base)
                        && let (target, false) = self.symbol_target(sym)?
                    {
                        self.consume(addr);
                        self.emit(MInst::VexBroadcastSym { op, wide: true, rd, target, offset: off });
                    } else {
                        let mem = self.amode(addr, i64::from(offset), d);
                        self.emit(MInst::VexBroadcastMem { op, wide: true, rd, mem });
                    }
                } else if let Some((a, a_hi, b, b_hi)) = self.halves_of_wide(lo, hi) {
                    // `vconcat(vhalf.hi a, vhalf.? b)`: one `vperm2i128`
                    // picks both halves, where extracting a high half takes
                    // a `vextracti128` of its own. It reads `a` and `b`
                    // itself: a half it leaves unused releases its own use.
                    self.c.uses[a.index()] += 1;
                    self.c.uses[b.index()] += 1;
                    self.consume(lo);
                    self.consume(hi);
                    let rn = self.reg(a);
                    let rm = self.reg(b);
                    let op = if self.c.avx2 { sse::VPERM2I128 } else { sse::PERM2F128 };
                    let imm = u8::from(a_hi) | ((2 + u8::from(b_hi)) << 4);
                    self.emit(MInst::VexAluImm256 { op, rd, rn, rm, imm });
                } else if self.c.avx2
                    && let Some((op, src, d_lo, d_hi, z_lo, z_hi, src_dup)) = self.vconcat_pmovzx(lo, hi, inst)
                {
                    self.fuse(d_lo);
                    self.fuse(d_hi);
                    self.consume(z_lo);
                    self.consume(z_hi);
                    self.consume(src_dup);
                    let rn = self.reg(src);
                    self.emit(MInst::VexUn256 { op, rd, rn });
                } else if self.try_vconcat_shuffle(inst, lo, hi, rd) {
                } else if self.c.avx
                    && rlo != rhi
                    && let Some(mem) = self.mem_operand(hi, inst, Type::V128)
                {
                    let lo = self.reg(lo);
                    self.emit(MInst::VConcatMem { rd, lo, mem });
                } else {
                    let lo = self.reg(lo);
                    let hi = self.reg(hi);
                    self.emit(MInst::VConcat { rd, lo, hi });
                }
            }
            InstData::VHalf { hi, arg } => {
                if self.fold_quarter(inst, hi, arg, rd)? {
                    return Ok(());
                }
                let rn = self.reg(arg);
                if hi {
                    self.emit(MInst::VHalfHi { rd, rn });
                } else {
                    self.emit(MInst::VMov { rd, rn });
                }
            }
            InstData::Splat { shape, arg } => {
                // A splat of an integer constant is a constant vector: one
                // load from the literal pool (or a zeroing idiom), which the
                // allocator recomputes where it would spill it.
                if shape.lane_ty().is_int()
                    && let Some(c) = self.iconst(arg)
                {
                    self.consume(arg);
                    let [lo, hi] = Self::lane_splat(shape, c);
                    if shape.bits() == 256 {
                        self.emit(MInst::VConst256 { rd, bits: [lo, hi, lo, hi] });
                    } else {
                        self.emit(MInst::VConst { rd, bits: [lo, hi] });
                    }
                    return Ok(());
                }
                if self.c.avx
                    && matches!(shape, VecShape::F32x4 | VecShape::F32x8 | VecShape::F64x4)
                    && let Some(mem) = self.mem_operand(arg, inst, shape.lane_ty())
                {
                    let (op, wide) = match shape {
                        VecShape::F32x4 => (sse::BROADCASTSS, false),
                        VecShape::F32x8 => (sse::BROADCASTSS, true),
                        VecShape::F64x4 => (sse::BROADCASTSD, true),
                        _ => unreachable!(),
                    };
                    self.emit(MInst::VexBroadcastMem { op, wide, rd, mem });
                    return Ok(());
                }
                let arg_r = self.f.resolve(arg);
                if shape == VecShape::F32x4
                    && let Some(d_ext) = self.fusable(arg, inst)
                    && let InstData::ExtractLane { shape: VecShape::F32x4, lane, arg: src } = *self.f.inst(d_ext)
                {
                    self.fuse(d_ext);
                    let src_r = self.f.resolve(src);
                    let imm = lane * 0x55;
                    let rn = self.reg(src);
                    if self.c.avx || self.c.uses[src_r.index()] == 1 {
                        self.emit(MInst::VAluImm { op: sse::SHUFPS, rd, rn, rm: rn, imm });
                    } else {
                        self.emit(MInst::VUnImm { op: sse::PSHUFD, rd, rn, imm });
                    }
                    return Ok(());
                }
                let single_use = self.c.uses[arg_r.index()] == 1;
                if shape == VecShape::F32x4 && (self.c.avx || single_use) {
                    let rn = self.reg(arg);
                    self.emit(MInst::VAluImm { op: sse::SHUFPS, rd, rn, rm: rn, imm: 0 });
                    return Ok(());
                }
                let rn = self.reg(arg);
                self.splat(shape, rd, rn);
            }
            InstData::ExtractLane { shape, lane, arg } => {
                let rn = self.reg(arg);
                self.extract_lane(shape, lane, rd, rn);
            }
            InstData::InsertLane { shape, lane, args } => {
                // Both lanes of an f64x2 from scalars: lane 0 is its
                // scalar's register (the insert replaces the other lane).
                if shape == VecShape::F64x2
                    && lane == 1
                    && let Some(d) = self.fusable(args[0], inst)
                    && let InstData::Splat { shape: VecShape::F64x2, arg } = *f.inst(d)
                    && self.ty(arg) == Type::F64
                {
                    self.fuse(d);
                    let rn = self.reg(arg);
                    let rm = self.reg(args[1]);
                    self.emit(MInst::VAlu { op: sse::MOVLHPS, comm: false, rd, rn, rm });
                    return Ok(());
                }
                if lane == 0
                    && matches!(shape, VecShape::I32x4 | VecShape::I64x2)
                    && self.zero_vector(args[0]).is_some()
                {
                    self.consume(args[0]);
                    let (lty, lop, sz) = if shape == VecShape::I64x2 {
                        (Type::I64, LoadOp::F64, Sz::Q)
                    } else {
                        (Type::I32, LoadOp::F32, Sz::L)
                    };
                    if let Some(mem) = self.mem_operand(args[1], inst, lty) {
                        self.emit(MInst::Load { op: lop, rd, mem });
                        return Ok(());
                    }
                    let rn = self.reg(args[1]);
                    self.emit(MInst::GprToXmm { sz, rd, rn });
                    return Ok(());
                }
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.insert_lane(shape, lane, rd, rn, rm);
            }
            InstData::VUnary { op, shape, arg } => {
                if op == UnaryOp::Bnot && self.fuse_ternlog_dag(inst, shape.bits(), rd) {
                    return Ok(());
                }
                if op == UnaryOp::SToF && shape == VecShape::F64x2
                    && self.try_signed_dword_to_double(inst, arg, rd)
                {
                    return Ok(());
                }
                if op == UnaryOp::UToF
                    && (shape == VecShape::F32x4 || (shape == VecShape::F32x8 && self.c.avx2))
                    && self.non_negative_i32_lanes(arg, 4)
                {
                    let rn = self.reg(arg);
                    if shape == VecShape::F32x8 {
                        self.emit(MInst::VexUn256 { op: sse::CVTDQ2PS, rd, rn });
                    } else {
                        self.emit(MInst::VUn { op: sse::CVTDQ2PS, rd, rn });
                    }
                    return Ok(());
                }
                let rn = self.reg(arg);
                self.vunary(op, shape, rd, rn)?;
            }
            InstData::VBinary { op, shape, args } => {
                if op == BinaryOp::Isub && shape == VecShape::I64x2 && self.try_widen_dword_mask(inst, rd) {
                    return Ok(());
                }
                if self.try_lower_qword_minmax(inst, op, shape, args, rd) {
                    return Ok(());
                }
                if op == BinaryOp::Iadd && shape == VecShape::I32x4 && self.try_word_dot(inst, args, rd) {
                    return Ok(());
                }
                if op == BinaryOp::Iadd && self.try_rounded_average(inst, shape, args, rd) {
                    return Ok(());
                }
                if self.try_lower_const_rotate(inst, op, shape, args, rd)? {
                    return Ok(());
                }
                if self.try_fuse_disjoint_shuffles(inst, op, shape, args, rd) {
                    return Ok(());
                }
                if let Some(src) = self.widen_u8_sum_psadbw(inst, op, shape, args) {
                    let wide = shape == VecShape::I64x4;
                    let byte_shape = if wide { VecShape::I8x32 } else { VecShape::I8x16 };
                    if let Some([a, b]) = self.fuse_byte_abs_diff(src, byte_shape, inst) {
                        if wide {
                            for (r, m) in [(a, b), (b, a)] {
                                if let Some(mem) = self.mem_operand(m, inst, Type::V256) {
                                    let rn = self.reg(r);
                                    self.emit(MInst::VexAluMem256 { op: sse::PSADBW, rd, rn, mem });
                                    return Ok(());
                                }
                            }
                        }
                        let (rn, rm) = (self.reg(a), self.reg(b));
                        if wide {
                            self.emit(MInst::VexAlu256 { op: sse::PSADBW, rd, rn, rm });
                        } else {
                            self.emit(MInst::VAlu { op: sse::PSADBW, comm: true, rd, rn, rm });
                        }
                        return Ok(());
                    }
                    let rn = self.reg(src);
                    self.sum_bytes(wide, rd, rn);
                    return Ok(());
                }
                // Bitwise select `a ^ ((a ^ b) & m)` / `(b & m) | (a & ~m)` with AVX512VL: `vpternlogq`.
                if matches!(op, BinaryOp::Bxor | BinaryOp::Bor) && self.fuse_bitselect(inst, op, shape.bits(), args, rd) {
                    return Ok(());
                }
                // Generalized 3-input bitwise DAGs with AVX512VL -> single `vpternlogq`
                // (before `fuse_xor3` so `(a & b) ^ (a & c) ^ (b & c)` fuses all 5 ops into `0xe8`).
                if matches!(op, BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor)
                    && self.fuse_ternlog_dag(inst, shape.bits(), rd)
                {
                    return Ok(());
                }
                // a ^ b ^ c (also covers `!avx512vl && zmm` widening fallback): `vpternlogq $0x96`.
                if op == BinaryOp::Bxor && self.fuse_xor3(inst, shape.bits(), args, rd) {
                    return Ok(());
                }
                // Contract algebraic `vfadd_fast`/`vfsub_fast` with a single-use
                // `vfmul_fast` operand into 128- or 256-bit FMA3 (`vfmadd231*` /
                // `vfmsub231*` / `vfnmadd231*`) when `+fma` is enabled.
                if self.try_lower_vec_fma(inst, op, shape, args, rd) {
                    return Ok(());
                }
                // EVEX `{1toN}` broadcast folding for single-use `Splat(Load(scalar32/64))`.
                if self.try_fuse_evex_bcst_binary(inst, op, shape, args, rd) {
                    return Ok(());
                }
                if shape.bits() == 256 {
                    // Fuse `vaddpd/vsubpd(unpcklpd_256(a, b), unpckhpd_256(a, b))` -> `vhaddpd/vhsubpd(a, b)`
                    // (emitted by stdarch `_mm256_hadd_pd` / `_mm256_hsub_pd`).
                    if matches!(op, BinaryOp::Fadd | BinaryOp::FaddFast | BinaryOp::Fsub | BinaryOp::FsubFast)
                        && shape == VecShape::F64x4
                        && let (Some(d1), Some(d2)) = (self.fusable(args[0], inst), self.fusable(args[1], inst))
                        && d1 != d2
                        && let (InstData::Call { callee: c1, args: a1 }, InstData::Call { callee: c2, args: a2 }) = (*f.inst(d1), *f.inst(d2))
                        && self.decls.func(c1).name == "__forge_x86_unpcklpd_256"
                        && self.decls.func(c2).name == "__forge_x86_unpckhpd_256"
                        && let ([x1, y1], [x2, y2]) = (f.list(a1), f.list(a2))
                        && f.resolve(*x1) == f.resolve(*x2)
                        && f.resolve(*y1) == f.resolve(*y2)
                    {
                        let (x1, y1, x2, y2) = (*x1, *y1, *x2, *y2);
                        self.fuse(d1);
                        self.fuse(d2);
                        let rn = self.reg(x1);
                        let rm = self.reg(y1);
                        self.consume(x2);
                        self.consume(y2);
                        let sop = if matches!(op, BinaryOp::Fadd | BinaryOp::FaddFast) { sse::HADDPD } else { sse::HSUBPD };
                        self.emit(MInst::VexAlu256 { op: sop, rd, rn, rm });
                        return Ok(());
                    }
                    self.lower_vbinary256(inst, op, shape, args, rd)?;
                    return Ok(());
                }
                if op == BinaryOp::Swizzle && shape == VecShape::I8x16 {
                    let rn = self.reg(args[0]);
                    let rm = self.reg(args[1]);
                    if self.swizzle_idx_lt16(args[1], shape) {
                        self.emit(MInst::VAlu { op: sse::PSHUFB, comm: false, rd, rn, rm });
                    } else {
                        self.swizzle_bytes(rd, rn, rm, false);
                    }
                    return Ok(());
                }
                if op == BinaryOp::Band && shape == VecShape::I8x16 && self.try_fuse_byte_ushr_band(inst, shape, args, rd, false) {
                    return Ok(());
                }
                if op == BinaryOp::Imul && shape == VecShape::I64x2 && let Some(mul) = self.widening_mul(args) {
                    let rn = self.low_dwords_reg(args[0], inst);
                    let rm = self.low_dwords_reg(args[1], inst);
                    self.emit(MInst::VAlu { op: mul, comm: true, rd, rn, rm });
                    return Ok(());
                }
                if op == BinaryOp::Imul && shape == VecShape::I64x2 {
                    self.lower_mul64(args, rd, false);
                    return Ok(());
                }
                if matches!(op, BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr | BinaryOp::Rotl | BinaryOp::Rotr)
                    && self.try_lower_vshift_rotate_128(inst, op, shape, args, rd)
                {
                    return Ok(());
                }
                // zip1(x, y) + zip2(x, y) = [x0 + x1, y0 + y1]: haddpd.
                if matches!(op, BinaryOp::Fadd | BinaryOp::FaddFast)
                    && shape == VecShape::F64x2
                    && let (Some(d1), Some(d2)) = (self.fusable(args[0], inst), self.fusable(args[1], inst))
                    && d1 != d2
                    && let (InstData::Shuffle { args: [x, y], idx: i1 }, InstData::Shuffle { args: [x2, y2], idx: i2 }) = (*f.inst(d1), *f.inst(d2))
                    && f.resolve(x) == f.resolve(x2)
                    && f.resolve(y) == f.resolve(y2)
                    && f.resolve(x) != f.resolve(y)
                    && i1.iter().enumerate().all(|(k, &i)| i as usize == if k < 8 { k } else { 8 + k })
                    && i2.iter().enumerate().all(|(k, &i)| i as usize == if k < 8 { 8 + k } else { 16 + k })
                {
                    self.fuse(d1);
                    self.fuse(d2);
                    let rn = self.reg(x);
                    let rm = self.reg(y);
                    self.consume(x2);
                    self.consume(y2);
                    self.emit(MInst::VAlu { op: sse::HADDPD, comm: false, rd, rn, rm });
                    return Ok(());
                }
                // Unsigned saturating `i8`/`i16` add and subtract: `paddus*` / `psubus*`.
                if let Some((o, lhs, rhs, dup)) = self.sat_add_sub_u(inst, op, shape, args) {
                    let rn = self.reg(lhs);
                    let rm = self.reg(rhs);
                    self.consume(dup);
                    self.emit(MInst::VAlu { op: o, comm: op == BinaryOp::Iadd, rd, rn, rm });
                    return Ok(());
                }
                let fp_comm = matches!(op, BinaryOp::FaddFast | BinaryOp::FmulFast)
                    || (matches!(op, BinaryOp::Fadd | BinaryOp::Fmul)
                        && (self.decls.commute_float_nans
                            || self.is_known_non_nan_vec(args[0], shape)
                            || self.is_known_non_nan_vec(args[1], shape)));
                if let Some((o, comm)) = self.native_vbinary128(op, shape, fp_comm) {
                    if let Some(mem) = self.v128_mem_operand(args[1], inst) {
                        let rn = self.reg(args[0]);
                        self.emit(MInst::VAluMem { op: o, rd, rn, mem });
                        return Ok(());
                    }
                    if comm && let Some(mem) = self.v128_mem_operand(args[0], inst) {
                        let rn = self.reg(args[1]);
                        self.emit(MInst::VAluMem { op: o, rd, rn, mem });
                        return Ok(());
                    }
                }
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.vbinary(op, shape, fp_comm, rd, rn, rm)?;
            }
            InstData::VFma { shape, args } => {
                let kind = match shape {
                    VecShape::F32x4 => FmaKind::Ps128,
                    VecShape::F64x2 => FmaKind::Pd128,
                    VecShape::F32x8 => FmaKind::Ps256,
                    VecShape::F64x4 => FmaKind::Pd256,
                    _ => return unsupported(format!("vfma.{shape}")),
                };
                self.lower_fma3(inst, FmaOp::Fmadd, kind, rd, args)?;
            }
            InstData::VIcmp { cc, shape, args } => {
                if shape.bits() == 256 {
                    if self.c.avx2 {
                        self.lower_vicmp256(inst, cc, shape, args, rd);
                        return Ok(());
                    }
                    let rn = self.reg(args[0]);
                    let rm = self.reg(args[1]);
                    let (a_hi, b_hi) = (self.new_vec(), self.new_vec());
                    self.emit(MInst::VHalfHi { rd: a_hi, rn });
                    self.emit(MInst::VHalfHi { rd: b_hi, rn: rm });
                    let (r_lo, r_hi) = (self.new_vec(), self.new_vec());
                    self.vicmp(cc, shape.half(), r_lo, rn, rm);
                    self.vicmp(cc, shape.half(), r_hi, a_hi, b_hi);
                    self.emit(MInst::VConcat { rd, lo: r_lo, hi: r_hi });
                    return Ok(());
                }
                let cc = if shape == VecShape::I64x2 && args.iter().all(|&v| self.fits_u32_lanes(v)) {
                    match cc {
                        IntCC::Ult => IntCC::Slt,
                        IntCC::Ule => IntCC::Sle,
                        IntCC::Ugt => IntCC::Sgt,
                        IntCC::Uge => {
                            if let Some(bound) = self.splat_const(args[1], shape).filter(|&n| n != 0) {
                                self.consume(args[1]);
                                let rn = self.reg(args[0]);
                                let rm = self.vconst(Self::lane_splat(shape, bound - 1));
                                self.vicmp(IntCC::Sgt, shape, rd, rn, rm);
                                return Ok(());
                            }
                            IntCC::Sge
                        }
                        _ => cc,
                    }
                } else {
                    cc
                };
                self.lower_vicmp128(inst, cc, shape, args, rd);
            }
            InstData::VFcmp { cc, shape, args } => {
                let ra = self.reg(args[0]);
                let rb = self.reg(args[1]);
                if shape.bits() == 256 {
                    self.vfcmp256(cc, shape, rd, ra, rb);
                    return Ok(());
                }
                self.vfcmp128(cc, shape, rd, ra, rb);
            }
            InstData::VSelect { args } => {
                if !self.try_lower_vselect_float(inst, args, rd) {
                    if self.ty(args[0]) == Type::V256 {
                        self.lower_vselect256(inst, args, rd);
                    } else {
                        let m = self.reg(args[0]);
                        let a = self.reg(args[1]);
                        let b = self.reg(args[2]);
                        self.vselect(rd, m, a, b);
                    }
                }
            }
            InstData::Shuffle { args, idx } => {
                self.lower_shuffle128(inst, args, idx, rd);
            }
            InstData::VBitmask { shape, arg } => {
                if self.fuse_blend_bitmask(shape, arg, inst, rd) {
                    return Ok(());
                }
                if shape.bits() == 256 {
                    match shape {
                        VecShape::I8x32 if self.c.avx2 => {
                            let rn = self.byte_mask_reg_256(arg, inst);
                            self.emit(MInst::VexMovmsk256 { op: sse::PMOVMSKB, rd, rn });
                            return Ok(());
                        }
                        VecShape::I32x8 | VecShape::F32x8 => {
                            let rn = self.reg(arg);
                            self.emit(MInst::VexMovmsk256 { op: sse::MOVMSKPS, rd, rn });
                            return Ok(());
                        }
                        VecShape::I64x4 | VecShape::F64x4 => {
                            let rn = self.reg(arg);
                            self.emit(MInst::VexMovmsk256 { op: sse::MOVMSKPD, rd, rn });
                            return Ok(());
                        }
                        _ => {}
                    }
                    let rn = self.reg(arg);
                    let half = shape.half();
                    let hi = self.new_vec();
                    self.emit(MInst::VHalfHi { rd: hi, rn });
                    let (mlo, mhi, mhi_shifted) = (self.new_int(), self.new_int(), self.new_int());
                    self.vbitmask128(half, mlo, rn);
                    self.vbitmask128(half, mhi, hi);
                    self.emit(MInst::ShiftImm { op: ShOp::Shl, sz: Sz::L, rd: mhi_shifted, rn: mhi, amt: half.lanes() as u8 });
                    self.emit(MInst::Alu { op: AluOp::Or, sz: Sz::L, flags: false, rd, rn: mlo, rm: mhi_shifted });
                    return Ok(());
                }
                let rn = if shape == VecShape::I8x16 { self.byte_mask_reg(arg, inst) } else { self.reg(arg) };
                self.vbitmask128(shape, rd, rn);
            }
            InstData::VReduce { op, shape, arg } => {
                // PHMINPOSUW also computes the index, but only the value in
                // the low word is observable from this reduction.
                if op == BinaryOp::Umin && shape == VecShape::I16x8 && self.c.avx2 {
                    let min = self.new_vec();
                    if let Some(mem) = self.v128_mem_operand(arg, inst) {
                        self.emit(MInst::VUnMem { op: sse::PHMINPOSUW, rd: min, mem });
                    } else {
                        let rn = self.reg(arg);
                        self.emit(MInst::VUn { op: sse::PHMINPOSUW, rd: min, rn });
                    }
                    self.extract_lane(shape, 0, rd, min);
                    return Ok(());
                }
                let rn = self.reg(arg);
                if self.vreduce_tree(op, shape, rd, rn)? {
                    return Ok(());
                }
                // Fold the lanes in order with the scalar operation.
                let lt = shape.lane_ty();
                let mut acc = self.new_vreg(class_of(lt));
                self.extract_lane(shape, 0, acc, rn);
                for lane in 1..shape.lanes() {
                    let x = self.new_vreg(class_of(lt));
                    self.extract_lane(shape, lane as u8, x, rn);
                    let r = if lane + 1 == shape.lanes() { rd } else { self.new_vreg(class_of(lt)) };
                    self.binary_rrr(op, lt, r, acc, x)?;
                    acc = r;
                }
            }
            _ => return unsupported("vector instruction"),
        }
        Ok(())
    }

    /// Contract algebraic `FaddFast`/`FsubFast` with a single-use `FmulFast`
    /// operand into a single FMA3 instruction when `+fma` is enabled.
    /// Contraction is gated on BOTH the multiply and the add/sub being
    /// algebraic/fast (`FmulFast` + `FaddFast`/`FsubFast`), matching Rust's
    /// `fadd_algebraic`/`fmul_algebraic` semantics so strict IEEE `Fmul`
    /// rounding is never silently altered.
    fn try_lower_vec_fma(
        &mut self,
        inst: Inst,
        op: BinaryOp,
        shape: VecShape,
        args: [Value; 2],
        rd: Reg,
    ) -> bool {
        if !self.c.fma {
            return false;
        }
        let kind = match shape {
            VecShape::F32x4 => FmaKind::Ps128,
            VecShape::F64x2 => FmaKind::Pd128,
            VecShape::F32x8 => FmaKind::Ps256,
            VecShape::F64x4 => FmaKind::Pd256,
            _ => return false,
        };
        // Check `args[1]` first so accumulator-first reductions
        // `vfadd_fast(acc, vfmul_fast(x, y))` bind `rc = acc` and reuse its
        // register for `vfmadd231*` with zero copies.
        let cands: [(Value, Value, FmaOp); 2] = match op {
            BinaryOp::FaddFast => [
                (args[1], args[0], FmaOp::Fmadd),
                (args[0], args[1], FmaOp::Fmadd),
            ],
            BinaryOp::FsubFast => [
                (args[1], args[0], FmaOp::Fnmadd),
                (args[0], args[1], FmaOp::Fmsub),
            ],
            _ => return false,
        };
        for (mul_val, other_val, fma_op) in cands {
            let Some(d) = self.fusable(mul_val, inst) else {
                continue;
            };
            let InstData::VBinary {
                op: BinaryOp::FmulFast,
                shape: ms,
                args: [x, y],
            } = *self.f.inst(d)
            else {
                continue;
            };
            if ms != shape {
                continue;
            }
            self.fuse(d);
            let ra = self.reg(x);
            let rb = if self.f.resolve(x) == self.f.resolve(y) {
                self.consume(y);
                ra
            } else {
                self.reg(y)
            };
            let rc = self.reg(other_val);
            self.emit(MInst::Fma {
                op: fma_op,
                kind,
                rd,
                ra,
                rb,
                rc,
            });
            return true;
        }
        false
    }

    /// The reduction of a vector by an associative and commutative operation
    /// the lanes have natively (wrapping add, integer min and max, algebraic
    /// `fadd_fast`, and float min/max), folded in halves: the high 128 bits
    /// onto the low ones, the high qword (`pshufd`), the high dword, then
    /// shifts within the low dword, and lane 0 read once. A byte sum ends in
    /// `psadbw`, which adds the eight low bytes exactly: its low byte is their
    /// wrapping sum. `log2(lanes)` vector operations instead of an extract and
    /// a scalar operation per lane, in one dependency chain. Float min/max use
    /// the left-biased vector op: a numeric lane always wins, and if every
    /// lane is NaN the leftmost one (quieted) is returned, matching the ordered
    /// scalar fold. Returns `false` (and emits nothing) for the other
    /// reductions.
    pub(super) fn vreduce_tree(&mut self, op: BinaryOp, shape: VecShape, rd: Reg, rn: Reg) -> R<bool> {
        // Lean Wave 31 `band_reduce_*`/`bor_reduce_*`/`bxor_reduce_*`/`imul_reduce_*`:
        // any grouping and order of an associative, commutative operation
        // agrees with the left fold. 64-bit min/max fold with `minmax64`;
        // `i64` multiplies have no lane instruction before AVX-512DQ.
        let native = match op {
            BinaryOp::Iadd | BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor => !shape.is_float(),
            BinaryOp::Imul => !shape.is_float() && (shape.lane_bits() < 64 || self.c.avx2),
            BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax => !shape.is_float(),
            BinaryOp::FaddFast | BinaryOp::Fmin | BinaryOp::Fmax => shape.is_float(),
            _ => false,
        };
        if !native || !(shape.bits() == 128 || (shape.bits() == 256 && self.c.avx)) {
            return Ok(false);
        }
        let (shape, mut acc) = if shape.bits() == 256 {
            let half = shape.half();
            let (hi, sum) = (self.new_vec(), self.new_vec());
            self.emit(MInst::VHalfHi { rd: hi, rn });
            self.vbinary(op, half, false, sum, rn, hi)?;
            (half, sum)
        } else {
            (shape, rn)
        };
        if op == BinaryOp::Umin && shape == VecShape::I16x8 && self.c.avx2 {
            let min = self.new_vec();
            self.emit(MInst::VUn { op: sse::PHMINPOSUW, rd: min, rn: acc });
            self.extract_lane(shape, 0, rd, min);
            return Ok(true);
        }
        let lane_bits = shape.lane_bits();
        let fold = |me: &mut Self, acc: Reg, other: Reg| -> R<Reg> {
            let r = me.new_vec();
            me.vbinary(op, shape, false, r, acc, other)?;
            Ok(r)
        };
        let hi = self.new_vec();
        self.emit(MInst::VUnImm { op: sse::PSHUFD, rd: hi, rn: acc, imm: 0xEE });
        acc = fold(self, acc, hi)?;
        if op == BinaryOp::Iadd && lane_bits == 8 {
            let sum = self.new_vec();
            self.sum_bytes(false, sum, acc);
            acc = sum;
        } else {
            if lane_bits <= 32 {
                let t = self.new_vec();
                self.emit(MInst::VUnImm { op: sse::PSHUFD, rd: t, rn: acc, imm: 0x55 });
                acc = fold(self, acc, t)?;
            }
            if lane_bits <= 16 {
                let t = self.new_vec();
                self.emit(MInst::VShiftImm { op: sse::PSHIFTD, ext: 2, rd: t, rn: acc, amt: 16 });
                acc = fold(self, acc, t)?;
            }
            if lane_bits == 8 {
                let t = self.new_vec();
                self.emit(MInst::VShiftImm { op: sse::PSHIFTW, ext: 2, rd: t, rn: acc, amt: 8 });
                acc = fold(self, acc, t)?;
            }
        }
        self.extract_lane(shape, 0, rd, acc);
        Ok(true)
    }

    /// Unsigned saturating add and subtract of `i8`/`i16` lanes (`i8x16`,
    /// `i16x8`, and with AVX2 `i8x32`, `i16x16`) in the exact forms the
    /// vectorizer emits, fusing the inner `umin`/`umax` (and `bnot`):
    /// * `a + umin(b, !a)` (either operand order) -> `paddus(a, b)`
    ///   (Lean Wave 31 `uadd_sat_via_umin_not`: `a + min(b, !a) = min(a + b, MAX)`,
    ///   since `!a = MAX - a` is the headroom of `a`),
    /// * `umax(a, b) - b` -> `psubus(a, b)`,
    /// * `a - umin(a, b)` -> `psubus(a, b)`.
    ///
    /// Returns `(op, lhs, rhs, dup)`: the caller reads `lhs` and `rhs`, then
    /// releases `dup`, the fused instructions' other read of an operand.
    fn sat_add_sub_u(&mut self, inst: Inst, op: BinaryOp, shape: VecShape, args: [Value; 2]) -> Option<(SseOp, Value, Value, Value)> {
        let byte = match shape {
            VecShape::I8x16 => true,
            VecShape::I16x8 => false,
            VecShape::I8x32 if self.c.avx2 => true,
            VecShape::I16x16 if self.c.avx2 => false,
            _ => return None,
        };
        let f = self.f;
        let bin = |me: &Self, v: Value, want: BinaryOp| -> Option<(Inst, Value, Value)> {
            let d = me.fusable(v, inst)?;
            match *f.inst(d) {
                InstData::VBinary { op: o, shape: s, args: [x, y] } if o == want && s == shape => Some((d, x, y)),
                _ => None,
            }
        };
        match op {
            BinaryOp::Iadd => {
                for (a, s) in [(args[0], args[1]), (args[1], args[0])] {
                    let Some((d, x, y)) = bin(self, s, BinaryOp::Umin) else { continue };
                    let a_r = f.resolve(a);
                    let not_a = |v: Value| {
                        matches!(f.value_inst_data(f.resolve(v)),
                            Some(&InstData::VUnary { op: UnaryOp::Bnot, arg, .. }) if f.resolve(arg) == a_r)
                    };
                    let (n, b) = if not_a(y) {
                        (y, x)
                    } else if not_a(x) {
                        (x, y)
                    } else {
                        continue;
                    };
                    let dn = self.fusable(n, d);
                    self.fuse(d);
                    let dup = match dn {
                        Some(dn) => {
                            self.fuse(dn);
                            let InstData::VUnary { arg, .. } = *f.inst(dn) else { unreachable!("bnot") };
                            arg
                        }
                        None => n,
                    };
                    return Some((if byte { sse::PADDUSB } else { sse::PADDUSW }, a, b, dup));
                }
                None
            }
            BinaryOp::Isub => {
                let sub = if byte { sse::PSUBUSB } else { sse::PSUBUSW };
                if let Some((d, x, y)) = bin(self, args[0], BinaryOp::Umax) {
                    let b_r = f.resolve(args[1]);
                    let lhs_dup = if f.resolve(y) == b_r {
                        Some((x, y))
                    } else if f.resolve(x) == b_r {
                        Some((y, x))
                    } else {
                        None
                    };
                    if let Some((lhs, dup)) = lhs_dup {
                        self.fuse(d);
                        return Some((sub, lhs, args[1], dup));
                    }
                }
                if let Some((d, x, y)) = bin(self, args[1], BinaryOp::Umin) {
                    let a_r = f.resolve(args[0]);
                    let rhs_dup = if f.resolve(x) == a_r {
                        Some((y, x))
                    } else if f.resolve(y) == a_r {
                        Some((x, y))
                    } else {
                        None
                    };
                    if let Some((rhs, dup)) = rhs_dup {
                        self.fuse(d);
                        return Some((sub, args[0], rhs, dup));
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// `rd` = the sums of each eight bytes of `rn`.
    fn sum_bytes(&mut self, wide256: bool, rd: Reg, rn: Reg) {
        if !self.c.embedded {
            self.emit(MInst::VPsadbwZero { wide256, rd, rn });
            return;
        }
        // (That one may zero xmm15.)
        let zero = self.new_vec();
        if wide256 {
            self.emit(MInst::VConst256 { rd: zero, bits: [0; 4] });
            self.emit(MInst::VexAlu256 { op: sse::PSADBW, rd, rn, rm: zero });
        } else {
            self.emit(MInst::VConst { rd: zero, bits: [0, 0] });
            self.emit(MInst::VAlu { op: sse::PSADBW, comm: true, rd, rn, rm: zero });
        }
    }

    /// Matches a 3-step unsigned byte pairwise widening sum into 64-bit lanes:
    /// `w16 = (v & 0x00ff) + (v >> 8)` (`i16x8`),
    /// `w32 = (w16 & 0x0000ffff) + (w16 >> 16)` (`i32x4`),
    /// `w64 = (w32 & 0x00000000ffffffff) + (w32 >> 32)` (`i64x2`),
    /// which is bit-for-bit identical to `psadbw(v, 0)`.
    fn widen_u8_sum_psadbw(&mut self, inst: Inst, op: BinaryOp, shape: VecShape, args: [Value; 2]) -> Option<Value> {
        let f = self.f;
        let wide = match shape {
            VecShape::I64x2 => false,
            VecShape::I64x4 if self.c.avx2 => true,
            _ => return None,
        };
        if op != BinaryOp::Iadd {
            return None;
        }
        let (s64_shape, s32_shape, s16_shape) = if wide {
            (VecShape::I64x4, VecShape::I32x8, VecShape::I16x16)
        } else {
            (VecShape::I64x2, VecShape::I32x4, VecShape::I16x8)
        };
        let blk = self.c.inst_block[inst.index()];
        let match_step = |user: Inst, pair: [Value; 2], s: VecShape, mask: u64, shift: u64|
            -> Option<(Value, Inst, Inst, Value, Value, Value)>
        {
            let (d0, d1) = (self.fusable(pair[0], user)?, self.fusable(pair[1], user)?);
            if d0 == d1 {
                return None;
            }
            let (InstData::VBinary { op: o0, shape: s0, args: a0 }, InstData::VBinary { op: o1, shape: s1, args: a1 }) =
                (*f.inst(d0), *f.inst(d1))
            else {
                return None;
            };
            if s0 != s || s1 != s {
                return None;
            }
            let (ba, sa) = match (o0, o1) {
                (BinaryOp::Band, BinaryOp::Ushr) => (a0, a1),
                (BinaryOp::Ushr, BinaryOp::Band) => (a1, a0),
                _ => return None,
            };
            if self.splat_const_of(sa[1], s) != Some(shift) {
                return None;
            }
            let (x_band, m_const) = if self.splat_const_of(ba[1], s) == Some(mask) {
                (ba[0], ba[1])
            } else if self.splat_const_of(ba[0], s) == Some(mask) {
                (ba[1], ba[0])
            } else {
                return None;
            };
            if f.resolve(x_band) != f.resolve(sa[0]) {
                return None;
            }
            Some((sa[0], d0, d1, x_band, m_const, sa[1]))
        };
        let fusable_pair_add = |v: Value, s: VecShape| -> Option<(Inst, [Value; 2])> {
            let rv = f.resolve(v);
            let d = f.value_inst(rv)?;
            if self.c.inst_block[d.index()] != blk
                || self.c.uses[rv.index()] != 2
                || self.c.fused[d.index()]
                || self.c.hoist_to[d.index()] != NONE
            {
                return None;
            }
            let InstData::VBinary { op: BinaryOp::Iadd, shape: ds, args: da } = *f.inst(d) else {
                return None;
            };
            (ds == s).then_some((d, da))
        };
        let (w32, b64, s64, xb64, m64, sh64) = match_step(inst, args, s64_shape, 0xffff_ffff, 32)?;
        let (d_w32, a32) = fusable_pair_add(w32, s32_shape)?;
        let (w16, b32, s32, xb32, m32, sh32) = match_step(d_w32, a32, s32_shape, 0xffff, 16)?;
        let (d_w16, a16) = fusable_pair_add(w16, s16_shape)?;
        let (src, b16, s16, xb16, m16, sh16) = match_step(d_w16, a16, s16_shape, 0xff, 8)?;
        for d in [b64, s64, d_w32, b32, s32, d_w16, b16, s16] {
            self.fuse(d);
        }
        for v in [xb64, m64, sh64, xb32, m32, sh32, xb16, m16, sh16] {
            self.consume(v);
        }
        Some(src)
    }

    /// After matching the exact unsigned-byte widening tree, look through
    /// a single-use `umax(a,b)-umin(a,b)` to select true two-input SAD.
    /// Other byte sums still use `psadbw(src, 0)`.
    fn fuse_byte_abs_diff(&mut self, v: Value, shape: VecShape, user: Inst) -> Option<[Value; 2]> {
        let f = self.f;
        let diff = self.fusable(v, user)?;
        let &InstData::VBinary { op: BinaryOp::Isub, shape: sh, args: [hi, lo] } = f.inst(diff) else { return None };
        if sh != shape {
            return None;
        }
        let max = self.fusable(hi, diff)?;
        let min = self.fusable(lo, diff)?;
        let &InstData::VBinary { op: BinaryOp::Umax, shape: hs, args } = f.inst(max) else { return None };
        let &InstData::VBinary { op: BinaryOp::Umin, shape: ls, args: other } = f.inst(min) else { return None };
        let [a, b] = args.map(|v| f.resolve(v));
        let [c, d] = other.map(|v| f.resolve(v));
        if hs != shape || ls != shape || (a, b) != (c, d) && (a, b) != (d, c) {
            return None;
        }
        for i in [diff, max, min] {
            self.fuse(i);
        }
        // Both extrema used each input; the SAD instruction uses it once.
        self.consume(a);
        self.consume(b);
        Some([a, b])
    }

    /// Fold the overflow-free rounding average of two unsigned packed byte
    /// or word vectors: `(a & b) + ((a ^ b) >> 1) + ((a ^ b) & 1)`.
    /// Their conceptual widened sum is `2*(a & b) + (a ^ b)`; shifting the
    /// xor leaves just the low-bit remainder used to round up.
    fn try_rounded_average(&mut self, inst: Inst, shape: VecShape, args: [Value; 2], rd: Reg) -> bool {
        let op = match shape {
            VecShape::I8x16 => sse::PAVGB,
            VecShape::I16x8 => sse::PAVGW,
            VecShape::I8x32 if self.c.avx2 => sse::PAVGB,
            VecShape::I16x16 if self.c.avx2 => sse::PAVGW,
            _ => return false,
        };
        let f = self.f;
        let is_one = |v| self.splat_const_of(v, shape) == Some(1);
        // Portable SIMD bounds its shift counts with a lane-width mask.
        // The 256-bit fold may still see the AND of two constant splats.
        let shift_one = |v| {
            is_one(v)
                || if let Some(InstData::VBinary { op: BinaryOp::Band, shape: s, args: [a, b] }) = f.value_inst_data(f.resolve(v))
                    && s.bits() == shape.bits()
                    && let (Some(a), Some(b)) = (self.splat_const_of(*a, shape), self.splat_const_of(*b, shape))
                {
                    a & b == 1
                } else {
                    false
                }
        };
        // Addition is associative modulo the lane width. Match any placement
        // of the single-use inner add and of the carry, halves, and remainder.
        let candidate = |inner, other| {
            let add = self.fusable(inner, inst)?;
            let InstData::VBinary { op: BinaryOp::Iadd, shape: s, args: [x, y] } = *f.inst(add) else { return None };
            if s != shape {
                return None;
            }
            let leaves = [(x, add), (y, add), (other, inst)];
            for (j, &(v, user)) in leaves.iter().enumerate() {
                let Some(half) = self.fusable(v, user) else { continue };
                let InstData::VBinary { op: BinaryOp::Ushr, shape: s, args: [xor, shift] } = *f.inst(half) else { continue };
                if s != shape || !shift_one(shift) {
                    continue;
                }
                let xor = f.resolve(xor);
                let Some(InstData::VBinary { op: BinaryOp::Bxor, shape: s, args: [a, b] }) = f.value_inst_data(xor) else {
                    continue;
                };
                if s.bits() != shape.bits() {
                    continue;
                }
                let (a, b) = (f.resolve(*a), f.resolve(*b));
                for (k, l) in [((j + 1) % 3, (j + 2) % 3), ((j + 2) % 3, (j + 1) % 3)] {
                    let Some(parity) = self.fusable(leaves[k].0, leaves[k].1) else { continue };
                    let Some(carry) = self.fusable(leaves[l].0, leaves[l].1) else { continue };
                    let (
                        InstData::VBinary { op: BinaryOp::Band, shape: ps, args: pa },
                        InstData::VBinary { op: BinaryOp::Band, shape: cs, args: ca },
                    ) = (*f.inst(parity), *f.inst(carry)) else { continue };
                    let [ca, cb] = ca.map(|v| f.resolve(v));
                    if ps.bits() != shape.bits() || cs.bits() != shape.bits() || !((a == ca && b == cb) || (a == cb && b == ca)) {
                        continue;
                    }
                    let mask = if f.resolve(pa[0]) == xor { pa[1] } else if f.resolve(pa[1]) == xor { pa[0] } else { continue };
                    if is_one(mask) {
                        return Some(([add, half, parity, carry], xor, shift, mask, a, b));
                    }
                }
            }
            None
        };
        let Some((dead, xor, shift, mask, a, b)) = candidate(args[0], args[1]).or_else(|| candidate(args[1], args[0])) else {
            return false;
        };
        for d in dead {
            self.fuse(d);
        }
        self.consume(shift);
        self.consume(mask);
        self.consume(xor);
        // If the XOR has no other users, fuse it before testing for a memory
        // operand, so a former second use doesn't block folding either load.
        if let Some(d) = self.fusable(xor, inst) {
            self.fuse(d);
            self.consume(a);
            self.consume(b);
        } else {
            self.consume(xor);
        }

        let wide = shape.bits() == 256;
        for (r, m) in [(a, b), (b, a)] {
            let mem = if wide { self.mem_operand(m, inst, Type::V256) } else { self.v128_mem_operand(m, inst) };
            if let Some(mem) = mem {
                let rn = self.reg(r);
                if wide {
                    self.emit(MInst::VexAluMem256 { op, rd, rn, mem });
                } else {
                    self.emit(MInst::VAluMem { op, rd, rn, mem });
                }
                return true;
            }
        }
        let (rn, rm) = (self.reg(a), self.reg(b));
        if wide {
            self.emit(MInst::VexAlu256 { op, rd, rn, rm });
        } else {
            self.emit(MInst::VAlu { op, comm: true, rd, rn, rm });
        }
        true
    }

    /// 16-byte `pshufb` control that rotates every `lane`-byte lane left by
    /// `by` bytes.
    pub(super) fn byte_rotate_mask(lane: usize, by: usize) -> [u64; 2] {
        // Byte `i` of a lane comes from byte `i - by` of it.
        let mut m = [0u8; 16];
        for (i, b) in m.iter_mut().enumerate() {
            *b = (i - i % lane + (i % lane + lane - by) % lane) as u8;
        }
        [u64::from_le_bytes(m[..8].try_into().unwrap()), u64::from_le_bytes(m[8..].try_into().unwrap())]
    }

    /// Matches `(x << k) | (x >> (bits - k))` (also joined by `^` or `+`,
    /// whose bits are disjoint) at 128, 256 or 512 bits:
    /// * on 32- and 64-bit lanes with AVX-512F (+ AVX-512VL below 512 bits),
    ///   one `vprold`/`vprolq` for any bit count `0 < k < bits`;
    /// * otherwise, for whole-byte rotations (`k % 8 == 0`), one `pshufb` /
    ///   `vpshufb` (BLAKE3's `rot16` and `rot8`).
    pub(super) fn try_lower_const_rotate(
        &mut self,
        inst: Inst,
        op: BinaryOp,
        shape: VecShape,
        args: [Value; 2],
        rd: Reg,
    ) -> R<bool> {
        let f = self.f;
        if !matches!(op, BinaryOp::Bor | BinaryOp::Bxor | BinaryOp::Iadd) {
            return Ok(false);
        }
        let (Some(d0), Some(d1)) = (self.fusable(args[0], inst), self.fusable(args[1], inst)) else {
            return Ok(false);
        };
        let (InstData::VBinary { op: o0, shape: lanes, args: a0 }, InstData::VBinary { op: o1, shape: s1, args: a1 }) =
            (*f.inst(d0), *f.inst(d1))
        else {
            return Ok(false);
        };
        let (shl, shr) = match (o0, o1) {
            (BinaryOp::Ishl, BinaryOp::Ushr) => (a0, a1),
            (BinaryOp::Ushr, BinaryOp::Ishl) => (a1, a0),
            _ => return Ok(false),
        };
        if d0 == d1 || lanes != s1 || lanes.bits() != shape.bits() || lanes.is_float() || f.resolve(shl[0]) != f.resolve(shr[0]) {
            return Ok(false);
        }
        let count = |v: Value| match lanes.bits() {
            128 => self.splat_const(v, lanes),
            256 => self.splat_const_256(v, lanes),
            _ => self.const_splat512(v, lanes),
        };
        let w = u64::from(lanes.lane_bits());
        let (Some(kl), Some(kr)) = (count(shl[1]), count(shr[1])) else {
            return Ok(false);
        };
        let (left, right) = (kl % w, kr % w);
        if left == 0 || right == 0 || left + right != w {
            return Ok(false);
        }
        let fuse_pair = |me: &mut Self| {
            me.fuse(d0);
            me.fuse(d1);
            me.consume(shl[1]);
            me.consume(shr[0]);
            me.consume(shr[1]);
            me.reg(shl[0])
        };
        if matches!(lanes.lane_bits(), 32 | 64) {
            let ll = match lanes.bits() {
                128 => VecLen::L128,
                256 => VecLen::L256,
                _ => VecLen::L512,
            };
            let evex_op = if lanes.lane_bits() == 32 { &evex::VPROLD_I } else { &evex::VPROLQ_I };
            if evex_op.enabled(ll, &self.c.features) && (ll == VecLen::L512 || !crate::no_v512()) {
                let rn = fuse_pair(self);
                self.emit(MInst::Evex { op: evex_op, ll, rd, rn, rm: rn, imm: left as u8 });
                return Ok(true);
            }
        }
        if left % 8 == 0 {
            let bits = Self::byte_rotate_mask((lanes.lane_bits() / 8) as usize, (left / 8) as usize);
            match lanes.bits() {
                128 => {
                    let rn = fuse_pair(self);
                    self.emit(MInst::VAluPoolV { op: sse::PSHUFB, rd, rn, bits, wide: false });
                    return Ok(true);
                }
                256 if self.c.avx2 => {
                    let rn = fuse_pair(self);
                    self.emit(MInst::VAluPoolV { op: sse::PSHUFB, rd, rn, bits, wide: true });
                    return Ok(true);
                }
                512 => {
                    let rn = fuse_pair(self);
                    if evex::VPSHUFB.enabled(VecLen::L512, &self.c.features) {
                        let m = self.const512([bits[0], bits[1], bits[0], bits[1], bits[0], bits[1], bits[0], bits[1]]);
                        self.emit(MInst::Evex { op: &evex::VPSHUFB, ll: VecLen::L512, rd, rn, rm: m, imm: 0 });
                    } else {
                        let hi = self.hi256(rn)?;
                        let (r_lo, r_hi) = (self.new_vec(), self.new_vec());
                        self.emit(MInst::VAluPoolV { op: sse::PSHUFB, rd: r_lo, rn, bits, wide: true });
                        self.emit(MInst::VAluPoolV { op: sse::PSHUFB, rd: r_hi, rn: hi, bits, wide: true });
                        self.join256(rd, r_lo, r_hi)?;
                    }
                    return Ok(true);
                }
                _ => {}
            }
        }
        Ok(false)
    }

    /// Lowers a runtime uniform shift/rotate count from a `Splat` (or
    /// `vconcat` of two identical 128-bit splats) into `(xcnt, xopp)`, where
    /// `xcnt` holds `cnt & (w - 1)` in its low 64 bits (zero above) and, when
    /// `need_opp` is set, `xopp` holds `w - (cnt & (w - 1))` in its low 64
    /// bits (zero above; `w` saturates x86 shifts to 0 when `cnt % w == 0`).
    ///
    /// With `fusable_only`, matches only a single-use `Splat` whose broadcast
    /// can be eliminated; callers with a native per-lane variable instruction
    /// prefer that for hoisted/shared splats to avoid lane extraction inside
    /// loops.
    pub(super) fn uniform_shift_xmm(
        &mut self,
        v: Value,
        shape: VecShape,
        user: Inst,
        need_opp: bool,
        fusable_only: bool,
    ) -> Option<(Reg, Option<Reg>)> {
        let rv = self.f.resolve(v);
        let w = shape.lane_bits();
        let mask_imm = (w - 1) as i32;
        if let Some(&InstData::Splat { shape: sp_shape, arg: cnt_val }) = self.f.value_inst_data(rv)
            && sp_shape == shape
            && let Some(d) = self.fusable(v, user)
        {
            self.fuse(d);
            let rcnt = self.reg(cnt_val);
            let masked = self.new_int();
            self.emit(MInst::AluImm { op: AluOp::And, sz: Sz::L, flags: false, rd: masked, rn: rcnt, imm: mask_imm });
            let xcnt = self.new_vec();
            self.emit(MInst::GprToXmm { sz: Sz::L, rd: xcnt, rn: masked });
            let xopp = need_opp.then(|| {
                let wreg = self.new_int();
                self.emit(MInst::MovImm { sz: Sz::L, rd: wreg, value: u64::from(w) });
                let opp = self.new_int();
                self.emit(MInst::Alu { op: AluOp::Sub, sz: Sz::L, flags: false, rd: opp, rn: wreg, rm: masked });
                let x = self.new_vec();
                self.emit(MInst::GprToXmm { sz: Sz::L, rd: x, rn: opp });
                x
            });
            return Some((xcnt, xopp));
        }
        if fusable_only {
            return None;
        }
        let is_uniform = match *self.f.value_inst_data(rv)? {
            InstData::Splat { shape: sp_shape, .. } => sp_shape == shape,
            InstData::VConcat { args: [lo, hi] } if shape.bits() == 256 => {
                self.f.resolve(lo) == self.f.resolve(hi)
                    && matches!(
                        self.f.value_inst_data(self.f.resolve(lo)),
                        Some(&InstData::Splat { shape: sp_shape, .. }) if sp_shape == shape.half()
                    )
            }
            _ => false,
        };
        if !is_uniform {
            return None;
        }
        let vcnt = self.reg(v);
        let m = self.vconst([u64::from(w - 1), 0]);
        let xcnt = self.new_vec();
        self.emit(MInst::VAlu { op: sse::PAND, comm: true, rd: xcnt, rn: vcnt, rm: m });
        let xopp = need_opp.then(|| {
            let wv = self.vconst([u64::from(w), 0]);
            let x = self.new_vec();
            self.emit(MInst::VAlu { op: sse::PSUBQ, comm: false, rd: x, rn: wv, rm: xcnt });
            x
        });
        Some((xcnt, xopp))
    }

    /// 128-bit constant shift (`k` already reduced mod lane width).
    fn vshift_const_128(&mut self, op: BinaryOp, shape: VecShape, rd: Reg, rn: Reg, k: u8) {
        if k == 0 {
            self.emit(MInst::VMov { rd, rn });
            return;
        }
        // `x << 1` is `x + x`, which more ports execute.
        if op == BinaryOp::Ishl
            && k == 1
            && let Some(add) = Self::lane_add(shape)
        {
            self.emit(MInst::VAlu { op: add, comm: true, rd, rn, rm: rn });
            return;
        }
        if shape == VecShape::I8x16 {
            match op {
                BinaryOp::Ishl | BinaryOp::Ushr => {
                    let (ext, lane_mask) = if op == BinaryOp::Ishl {
                        (6, (0xffu8 << k) as u64)
                    } else {
                        (2, (0xffu8 >> k) as u64)
                    };
                    let t = self.new_vec();
                    self.emit(MInst::VShiftImm { op: sse::PSHIFTW, ext, rd: t, rn, amt: k });
                    let m = self.vconst(Self::lane_splat(VecShape::I8x16, lane_mask));
                    self.emit(MInst::VAlu { op: sse::PAND, comm: true, rd, rn: t, rm: m });
                }
                BinaryOp::Sshr if k == 7 => {
                    let z = self.vconst([0, 0]);
                    self.emit(MInst::VAlu { op: sse::PCMPGTB, comm: false, rd, rn: z, rm: rn });
                }
                BinaryOp::Sshr => {
                    // Exact for all i8 and k in 1..7: ((x >>_u k) ^ (0x80 >> k)) - (0x80 >> k).
                    let t1 = self.new_vec();
                    self.emit(MInst::VShiftImm { op: sse::PSHIFTW, ext: 2, rd: t1, rn, amt: k });
                    let m = self.vconst(Self::lane_splat(VecShape::I8x16, (0xffu8 >> k) as u64));
                    let t2 = self.new_vec();
                    self.emit(MInst::VAlu { op: sse::PAND, comm: true, rd: t2, rn: t1, rm: m });
                    let bias = self.vconst(Self::lane_splat(VecShape::I8x16, (0x80u8 >> k) as u64));
                    let t3 = self.new_vec();
                    self.emit(MInst::VAlu { op: sse::PXOR, comm: true, rd: t3, rn: t2, rm: bias });
                    self.emit(MInst::VAlu { op: sse::PSUBB, comm: false, rd, rn: t3, rm: bias });
                }
                _ => unreachable!(),
            }
            return;
        }
        if shape == VecShape::I64x2 && op == BinaryOp::Sshr {
            if evex::VPSRAQ_I.enabled(VecLen::L128, &self.c.features) && !crate::no_v512() {
                self.emit(MInst::Evex { op: &evex::VPSRAQ_I, ll: VecLen::L128, rd, rn, rm: rn, imm: k });
            } else if k == 63 {
                let t = self.new_vec();
                self.emit(MInst::VShiftImm { op: sse::PSHIFTD, ext: 4, rd: t, rn, amt: 31 });
                self.emit(MInst::VUnImm { op: sse::PSHUFD, rd, rn: t, imm: 0xF5 });
            } else {
                // Exact for all i64 and k in 1..63: ((x >>_u k) ^ bias) - bias.
                let t1 = self.new_vec();
                self.emit(MInst::VShiftImm { op: sse::PSHIFTQ, ext: 2, rd: t1, rn, amt: k });
                let bias = self.vconst([1u64 << (63 - k); 2]);
                let t2 = self.new_vec();
                self.emit(MInst::VAlu { op: sse::PXOR, comm: true, rd: t2, rn: t1, rm: bias });
                self.emit(MInst::VAlu { op: sse::PSUBQ, comm: false, rd, rn: t2, rm: bias });
            }
            return;
        }
        let grp = match shape {
            VecShape::I16x8 => sse::PSHIFTW,
            VecShape::I32x4 => sse::PSHIFTD,
            VecShape::I64x2 => sse::PSHIFTQ,
            _ => unreachable!("128-bit integer shift shape"),
        };
        let ext = match op {
            BinaryOp::Ishl => 6,
            BinaryOp::Ushr => 2,
            _ => 4,
        };
        self.emit(MInst::VShiftImm { op: grp, ext, rd, rn, amt: k });
    }

    /// 128-bit constant rotate (`k` already reduced mod lane width).
    fn vrotate_const_128(&mut self, op: BinaryOp, shape: VecShape, rd: Reg, rn: Reg, k: u8) {
        if k == 0 {
            self.emit(MInst::VMov { rd, rn });
            return;
        }
        if matches!(shape, VecShape::I32x4 | VecShape::I64x2) {
            let evex_op = match (shape, op) {
                (VecShape::I32x4, BinaryOp::Rotl) => &evex::VPROLD_I,
                (VecShape::I32x4, BinaryOp::Rotr) => &evex::VPRORD_I,
                (VecShape::I64x2, BinaryOp::Rotl) => &evex::VPROLQ_I,
                _ => &evex::VPRORQ_I,
            };
            if evex_op.enabled(VecLen::L128, &self.c.features) && !crate::no_v512() {
                self.emit(MInst::Evex { op: evex_op, ll: VecLen::L128, rd, rn, rm: rn, imm: k });
                return;
            }
        }
        let w = shape.lane_bits() as u8;
        let left = if op == BinaryOp::Rotl { k } else { w - k };
        let right = w - left;
        if left % 8 == 0 {
            let bits = Self::byte_rotate_mask((w / 8) as usize, (left / 8) as usize);
            self.emit(MInst::VAluPoolV { op: sse::PSHUFB, rd, rn, bits, wide: false });
            return;
        }
        if shape == VecShape::I8x16 {
            let (hi0, lo0, hi, lo) = (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
            self.emit(MInst::VShiftImm { op: sse::PSHIFTW, ext: 6, rd: hi0, rn, amt: left });
            self.emit(MInst::VShiftImm { op: sse::PSHIFTW, ext: 2, rd: lo0, rn, amt: right });
            let mask = self.vconst(Self::lane_splat(VecShape::I8x16, (0xffu8 << left) as u64));
            self.emit(MInst::VAlu { op: sse::PAND, comm: true, rd: hi, rn: hi0, rm: mask });
            self.emit(MInst::VAlu { op: sse::PANDN, comm: false, rd: lo, rn: mask, rm: lo0 });
            self.emit(MInst::VAlu { op: sse::POR, comm: true, rd, rn: hi, rm: lo });
            return;
        }
        let grp = match shape {
            VecShape::I16x8 => sse::PSHIFTW,
            VecShape::I32x4 => sse::PSHIFTD,
            VecShape::I64x2 => sse::PSHIFTQ,
            _ => unreachable!("128-bit integer rotate shape"),
        };
        let (hi, lo) = (self.new_vec(), self.new_vec());
        self.emit(MInst::VShiftImm { op: grp, ext: 6, rd: hi, rn, amt: left });
        self.emit(MInst::VShiftImm { op: grp, ext: 2, rd: lo, rn, amt: right });
        self.emit(MInst::VAlu { op: sse::POR, comm: true, rd, rn: hi, rm: lo });
    }

    /// 128-bit uniform-count shift (`xcnt` has `cnt & (w - 1)` in low 64 bits).
    fn vshift_uniform_128(&mut self, op: BinaryOp, shape: VecShape, rd: Reg, rn: Reg, xcnt: Reg) {
        if shape == VecShape::I8x16 {
            const LOW_BYTES: u64 = 0x00ff_00ff_00ff_00ff;
            let mask = self.vconst([LOW_BYTES; 2]);
            match op {
                BinaryOp::Ishl => {
                    let (lo0, lo, hi0, hi) = (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
                    self.emit(MInst::VAlu { op: sse::PSLLW, comm: false, rd: lo0, rn, rm: xcnt });
                    self.emit(MInst::VAlu { op: sse::PAND, comm: true, rd: lo, rn: lo0, rm: mask });
                    self.emit(MInst::VAlu { op: sse::PANDN, comm: false, rd: hi0, rn: mask, rm: rn });
                    self.emit(MInst::VAlu { op: sse::PSLLW, comm: false, rd: hi, rn: hi0, rm: xcnt });
                    self.emit(MInst::VAlu { op: sse::POR, comm: true, rd, rn: lo, rm: hi });
                }
                BinaryOp::Ushr => {
                    let (lo0, lo, hi0, hi) = (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
                    self.emit(MInst::VAlu { op: sse::PAND, comm: true, rd: lo0, rn, rm: mask });
                    self.emit(MInst::VAlu { op: sse::PSRLW, comm: false, rd: lo, rn: lo0, rm: xcnt });
                    self.emit(MInst::VAlu { op: sse::PSRLW, comm: false, rd: hi0, rn, rm: xcnt });
                    self.emit(MInst::VAlu { op: sse::PANDN, comm: false, rd: hi, rn: mask, rm: hi0 });
                    self.emit(MInst::VAlu { op: sse::POR, comm: true, rd, rn: lo, rm: hi });
                }
                BinaryOp::Sshr => {
                    let (hi0, hi, lo0, lo1, lo) = (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
                    self.emit(MInst::VAlu { op: sse::PSRAW, comm: false, rd: hi0, rn, rm: xcnt });
                    self.emit(MInst::VAlu { op: sse::PANDN, comm: false, rd: hi, rn: mask, rm: hi0 });
                    self.emit(MInst::VShiftImm { op: sse::PSHIFTW, ext: 6, rd: lo0, rn, amt: 8 });
                    self.emit(MInst::VAlu { op: sse::PSRAW, comm: false, rd: lo1, rn: lo0, rm: xcnt });
                    self.emit(MInst::VShiftImm { op: sse::PSHIFTW, ext: 2, rd: lo, rn: lo1, amt: 8 });
                    self.emit(MInst::VAlu { op: sse::POR, comm: true, rd, rn: lo, rm: hi });
                }
                _ => unreachable!(),
            }
            return;
        }
        if shape == VecShape::I64x2 && op == BinaryOp::Sshr {
            if evex::VPSRAQ.enabled(VecLen::L128, &self.c.features) && !crate::no_v512() {
                self.emit(MInst::Evex { op: &evex::VPSRAQ, ll: VecLen::L128, rd, rn, rm: xcnt, imm: 0 });
            } else {
                // Exact for all i64 and k in 0..=63: ((x >>_u k) ^ (SIGN >>_u k)) - (SIGN >>_u k).
                let sign = self.vconst([1u64 << 63; 2]);
                let (shifted, bias, flipped) = (self.new_vec(), self.new_vec(), self.new_vec());
                self.emit(MInst::VAlu { op: sse::PSRLQ, comm: false, rd: shifted, rn, rm: xcnt });
                self.emit(MInst::VAlu { op: sse::PSRLQ, comm: false, rd: bias, rn: sign, rm: xcnt });
                self.emit(MInst::VAlu { op: sse::PXOR, comm: true, rd: flipped, rn: shifted, rm: bias });
                self.emit(MInst::VAlu { op: sse::PSUBQ, comm: false, rd, rn: flipped, rm: bias });
            }
            return;
        }
        let sop = match (shape, op) {
            (VecShape::I16x8, BinaryOp::Ishl) => sse::PSLLW,
            (VecShape::I16x8, BinaryOp::Ushr) => sse::PSRLW,
            (VecShape::I16x8, BinaryOp::Sshr) => sse::PSRAW,
            (VecShape::I32x4, BinaryOp::Ishl) => sse::PSLLD,
            (VecShape::I32x4, BinaryOp::Ushr) => sse::PSRLD,
            (VecShape::I32x4, BinaryOp::Sshr) => sse::PSRAD,
            (VecShape::I64x2, BinaryOp::Ishl) => sse::PSLLQ,
            (VecShape::I64x2, BinaryOp::Ushr) => sse::PSRLQ,
            _ => unreachable!("128-bit uniform shift shape"),
        };
        self.emit(MInst::VAlu { op: sop, comm: false, rd, rn, rm: xcnt });
    }

    /// 128-bit uniform-count rotate (`xcnt` = `cnt & (w - 1)`, `xopp` = `w - xcnt`).
    fn vrotate_uniform_128(&mut self, op: BinaryOp, shape: VecShape, rd: Reg, rn: Reg, xcnt: Reg, xopp: Option<Reg>) {
        if shape == VecShape::I8x16 {
            // Duplicate each byte into a 16-bit lane `[b, b]`, shift by `xcnt` (0..=7),
            // and extract the rotated byte. Exact for all 0..=7 including 0.
            const LOW_BYTES: u64 = 0x00ff_00ff_00ff_00ff;
            let mask = self.vconst([LOW_BYTES; 2]);
            let (e, e_hi, ee, o, o_lo, oo) =
                (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
            self.emit(MInst::VAlu { op: sse::PAND, comm: true, rd: e, rn, rm: mask });
            self.emit(MInst::VShiftImm { op: sse::PSHIFTW, ext: 6, rd: e_hi, rn: e, amt: 8 });
            self.emit(MInst::VAlu { op: sse::POR, comm: true, rd: ee, rn: e, rm: e_hi });
            self.emit(MInst::VAlu { op: sse::PANDN, comm: false, rd: o, rn: mask, rm: rn });
            self.emit(MInst::VShiftImm { op: sse::PSHIFTW, ext: 2, rd: o_lo, rn: o, amt: 8 });
            self.emit(MInst::VAlu { op: sse::POR, comm: true, rd: oo, rn: o, rm: o_lo });
            let (lo0, lo, hi0, hi) = (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
            if op == BinaryOp::Rotl {
                self.emit(MInst::VAlu { op: sse::PSLLW, comm: false, rd: lo0, rn: ee, rm: xcnt });
                self.emit(MInst::VShiftImm { op: sse::PSHIFTW, ext: 2, rd: lo, rn: lo0, amt: 8 });
                self.emit(MInst::VAlu { op: sse::PSLLW, comm: false, rd: hi0, rn: oo, rm: xcnt });
                self.emit(MInst::VAlu { op: sse::PANDN, comm: false, rd: hi, rn: mask, rm: hi0 });
            } else {
                self.emit(MInst::VAlu { op: sse::PSRLW, comm: false, rd: lo0, rn: ee, rm: xcnt });
                self.emit(MInst::VAlu { op: sse::PAND, comm: true, rd: lo, rn: lo0, rm: mask });
                self.emit(MInst::VAlu { op: sse::PSRLW, comm: false, rd: hi0, rn: oo, rm: xcnt });
                self.emit(MInst::VShiftImm { op: sse::PSHIFTW, ext: 6, rd: hi, rn: hi0, amt: 8 });
            }
            self.emit(MInst::VAlu { op: sse::POR, comm: true, rd, rn: lo, rm: hi });
            return;
        }
        let xopp = xopp.expect("opposite shift count for 16/32/64-bit uniform rotate");
        let (shl_op, shr_op) = match shape {
            VecShape::I16x8 => (sse::PSLLW, sse::PSRLW),
            VecShape::I32x4 => (sse::PSLLD, sse::PSRLD),
            VecShape::I64x2 => (sse::PSLLQ, sse::PSRLQ),
            _ => unreachable!("128-bit uniform rotate shape"),
        };
        let (lcnt, rcnt) = if op == BinaryOp::Rotl { (xcnt, xopp) } else { (xopp, xcnt) };
        let (hi, lo) = (self.new_vec(), self.new_vec());
        self.emit(MInst::VAlu { op: shl_op, comm: false, rd: hi, rn, rm: lcnt });
        self.emit(MInst::VAlu { op: shr_op, comm: false, rd: lo, rn, rm: rcnt });
        self.emit(MInst::VAlu { op: sse::POR, comm: true, rd, rn: hi, rm: lo });
    }

    /// Lowers 128-bit integer shifts and rotates natively whenever possible.
    fn try_lower_vshift_rotate_128(
        &mut self,
        inst: Inst,
        op: BinaryOp,
        shape: VecShape,
        args: [Value; 2],
        rd: Reg,
    ) -> bool {
        let is_rot = matches!(op, BinaryOp::Rotl | BinaryOp::Rotr);
        // 1. Constant splat count.
        if let Some(k) = self.splat_const(args[1], shape) {
            let k = (k % u64::from(shape.lane_bits())) as u8;
            self.consume(args[1]);
            let rn = self.reg(args[0]);
            if is_rot {
                self.vrotate_const_128(op, shape, rd, rn, k);
            } else {
                self.vshift_const_128(op, shape, rd, rn, k);
            }
            return true;
        }
        let vl_ok = !crate::no_v512();
        // 2. AVX-512VL direct per-lane variable rotate (1 instruction; wraps mod width in hardware).
        if is_rot && matches!(shape, VecShape::I32x4 | VecShape::I64x2) && vl_ok {
            let evex_op = match (shape, op) {
                (VecShape::I32x4, BinaryOp::Rotl) => &evex::VPROLVD,
                (VecShape::I32x4, BinaryOp::Rotr) => &evex::VPRORVD,
                (VecShape::I64x2, BinaryOp::Rotl) => &evex::VPROLVQ,
                _ => &evex::VPRORVQ,
            };
            if evex_op.enabled(VecLen::L128, &self.c.features) {
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.emit(MInst::Evex { op: evex_op, ll: VecLen::L128, rd, rn, rm, imm: 0 });
                return true;
            }
        }
        // 3. Uniform runtime splat: prefer when no native per-lane variable op exists,
        //    or when the splat is single-use and can be fused (eliminating broadcast + mask).
        let has_var = match shape {
            VecShape::I32x4 | VecShape::I64x2 => self.c.avx2,
            VecShape::I16x8 => vl_ok && evex::VPSLLVW.enabled(VecLen::L128, &self.c.features),
            _ => false,
        };
        let need_opp = is_rot && shape != VecShape::I8x16;
        if let Some((xcnt, xopp)) = self.uniform_shift_xmm(args[1], shape, inst, need_opp, has_var) {
            let rn = self.reg(args[0]);
            if is_rot {
                self.vrotate_uniform_128(op, shape, rd, rn, xcnt, xopp);
            } else {
                self.vshift_uniform_128(op, shape, rd, rn, xcnt);
            }
            return true;
        }
        // 4. Per-lane variable shifts and rotates.
        if !is_rot {
            // AVX-512VL per-lane i64x2 Sshr (`vpsravq`) and i16x8 (`vpsllvw`/`vpsrlvw`/`vpsravw`).
            if vl_ok {
                let evex_var = match (shape, op) {
                    (VecShape::I64x2, BinaryOp::Sshr) => Some((&evex::VPSRAVQ, 63u64)),
                    (VecShape::I16x8, BinaryOp::Ishl) => Some((&evex::VPSLLVW, 15u64)),
                    (VecShape::I16x8, BinaryOp::Ushr) => Some((&evex::VPSRLVW, 15u64)),
                    (VecShape::I16x8, BinaryOp::Sshr) => Some((&evex::VPSRAVW, 15u64)),
                    _ => None,
                };
                if let Some((eop, mask_val)) = evex_var
                    && eop.enabled(VecLen::L128, &self.c.features)
                {
                    let rn = self.reg(args[0]);
                    let rm = self.reg(args[1]);
                    let mconst = self.vconst(Self::lane_splat(shape, mask_val));
                    let masked = self.new_vec();
                    self.emit(MInst::Evex { op: &evex::VPANDQ, ll: VecLen::L128, rd: masked, rn: rm, rm: mconst, imm: 0 });
                    self.emit(MInst::Evex { op: eop, ll: VecLen::L128, rd, rn, rm: masked, imm: 0 });
                    return true;
                }
            }
            if self.c.avx2 {
                if shape == VecShape::I64x2 && op == BinaryOp::Sshr {
                    let rn = self.reg(args[0]);
                    let rm = self.reg(args[1]);
                    let mconst = self.vconst([63; 2]);
                    let masked = self.new_vec();
                    self.emit(MInst::VAlu { op: sse::PAND, comm: true, rd: masked, rn: rm, rm: mconst });
                    let sign = self.vconst([1u64 << 63; 2]);
                    let (shifted, bias, flipped) = (self.new_vec(), self.new_vec(), self.new_vec());
                    self.emit(MInst::VAlu { op: sse::VPSRLVQ, comm: false, rd: shifted, rn, rm: masked });
                    self.emit(MInst::VAlu { op: sse::VPSRLVQ, comm: false, rd: bias, rn: sign, rm: masked });
                    self.emit(MInst::VAlu { op: sse::PXOR, comm: true, rd: flipped, rn: shifted, rm: bias });
                    self.emit(MInst::VAlu { op: sse::PSUBQ, comm: false, rd, rn: flipped, rm: bias });
                    return true;
                }
                let var_op = match (shape, op) {
                    (VecShape::I32x4, BinaryOp::Ishl) => Some((sse::VPSLLVD, 31u64)),
                    (VecShape::I32x4, BinaryOp::Ushr) => Some((sse::VPSRLVD, 31u64)),
                    (VecShape::I32x4, BinaryOp::Sshr) => Some((sse::VPSRAVD, 31u64)),
                    (VecShape::I64x2, BinaryOp::Ishl) => Some((sse::VPSLLVQ, 63u64)),
                    (VecShape::I64x2, BinaryOp::Ushr) => Some((sse::VPSRLVQ, 63u64)),
                    _ => None,
                };
                if let Some((vop, mask_val)) = var_op {
                    let rn = self.reg(args[0]);
                    let rm = self.reg(args[1]);
                    let mconst = self.vconst(Self::lane_splat(shape, mask_val));
                    let masked = self.new_vec();
                    self.emit(MInst::VAlu { op: sse::PAND, comm: true, rd: masked, rn: rm, rm: mconst });
                    self.emit(MInst::VAlu { op: vop, comm: false, rd, rn, rm: masked });
                    return true;
                }
            }
        } else {
            if vl_ok
                && shape == VecShape::I16x8
                && evex::VPSLLVW.enabled(VecLen::L128, &self.c.features)
            {
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                let mconst = self.vconst(Self::lane_splat(shape, 15));
                let wconst = self.vconst(Self::lane_splat(shape, 16));
                let (amt, opp, hi, lo) = (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
                self.emit(MInst::Evex { op: &evex::VPANDQ, ll: VecLen::L128, rd: amt, rn: rm, rm: mconst, imm: 0 });
                self.emit(MInst::Evex { op: &evex::VPSUBW, ll: VecLen::L128, rd: opp, rn: wconst, rm: amt, imm: 0 });
                let (lcnt, rcnt) = if op == BinaryOp::Rotl { (amt, opp) } else { (opp, amt) };
                self.emit(MInst::Evex { op: &evex::VPSLLVW, ll: VecLen::L128, rd: hi, rn, rm: lcnt, imm: 0 });
                self.emit(MInst::Evex { op: &evex::VPSRLVW, ll: VecLen::L128, rd: lo, rn, rm: rcnt, imm: 0 });
                self.emit(MInst::Evex { op: &evex::VPORQ, ll: VecLen::L128, rd, rn: hi, rm: lo, imm: 0 });
                return true;
            }
            if self.c.avx2 && matches!(shape, VecShape::I32x4 | VecShape::I64x2) {
                let (shl_op, shr_op, sub_op, w) = if shape == VecShape::I32x4 {
                    (sse::VPSLLVD, sse::VPSRLVD, sse::PSUBD, 32u64)
                } else {
                    (sse::VPSLLVQ, sse::VPSRLVQ, sse::PSUBQ, 64u64)
                };
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                let mconst = self.vconst(Self::lane_splat(shape, w - 1));
                let wconst = self.vconst(Self::lane_splat(shape, w));
                let (amt, opp, hi, lo) = (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
                self.emit(MInst::VAlu { op: sse::PAND, comm: true, rd: amt, rn: rm, rm: mconst });
                self.emit(MInst::VAlu { op: sub_op, comm: false, rd: opp, rn: wconst, rm: amt });
                let (lcnt, rcnt) = if op == BinaryOp::Rotl { (amt, opp) } else { (opp, amt) };
                self.emit(MInst::VAlu { op: shl_op, comm: false, rd: hi, rn, rm: lcnt });
                self.emit(MInst::VAlu { op: shr_op, comm: false, rd: lo, rn, rm: rcnt });
                self.emit(MInst::VAlu { op: sse::POR, comm: true, rd, rn: hi, rm: lo });
                return true;
            }
        }
        false
    }

    /// 256-bit constant shift (`k` already reduced mod lane width).
    pub(super) fn vshift_const_256(&mut self, op: BinaryOp, shape: VecShape, rd: Reg, rn: Reg, k: u8) {
        if k == 0 {
            self.emit(MInst::VMov { rd, rn });
            return;
        }
        if !self.c.avx2 {
            let hi = self.new_vec();
            self.emit(MInst::VHalfHi { rd: hi, rn });
            let (r_lo, r_hi) = (self.new_vec(), self.new_vec());
            self.vshift_const_128(op, shape.half(), r_lo, rn, k);
            self.vshift_const_128(op, shape.half(), r_hi, hi, k);
            self.emit(MInst::VConcat { rd, lo: r_lo, hi: r_hi });
            return;
        }
        if op == BinaryOp::Ishl
            && k == 1
            && let Some(add) = Self::lane_add(shape)
        {
            self.emit(MInst::VexAlu256 { op: add, rd, rn, rm: rn });
            return;
        }
        if shape == VecShape::I8x32 {
            match op {
                BinaryOp::Ishl | BinaryOp::Ushr => {
                    let (ext, lane_mask) = if op == BinaryOp::Ishl {
                        (6, (0xffu8 << k) as u64)
                    } else {
                        (2, (0xffu8 >> k) as u64)
                    };
                    let t = self.new_vec();
                    self.emit(MInst::VexShiftImm256 { op: sse::PSHIFTW, ext, rd: t, rn, amt: k });
                    let m = self.vconst256(Self::lane_splat256(VecShape::I8x32, lane_mask));
                    self.emit(MInst::VexAlu256 { op: sse::PAND, rd, rn: t, rm: m });
                }
                BinaryOp::Sshr if k == 7 => {
                    let z = self.vconst256([0; 4]);
                    self.emit(MInst::VexAlu256 { op: sse::PCMPGTB, rd, rn: z, rm: rn });
                }
                BinaryOp::Sshr => {
                    let t1 = self.new_vec();
                    self.emit(MInst::VexShiftImm256 { op: sse::PSHIFTW, ext: 2, rd: t1, rn, amt: k });
                    let m = self.vconst256(Self::lane_splat256(VecShape::I8x32, (0xffu8 >> k) as u64));
                    let t2 = self.new_vec();
                    self.emit(MInst::VexAlu256 { op: sse::PAND, rd: t2, rn: t1, rm: m });
                    let bias = self.vconst256(Self::lane_splat256(VecShape::I8x32, (0x80u8 >> k) as u64));
                    let t3 = self.new_vec();
                    self.emit(MInst::VexAlu256 { op: sse::PXOR, rd: t3, rn: t2, rm: bias });
                    self.emit(MInst::VexAlu256 { op: sse::PSUBB, rd, rn: t3, rm: bias });
                }
                _ => unreachable!(),
            }
            return;
        }
        if shape == VecShape::I64x4 && op == BinaryOp::Sshr {
            if evex::VPSRAQ_I.enabled(VecLen::L256, &self.c.features) && !crate::no_v512() {
                self.emit(MInst::Evex { op: &evex::VPSRAQ_I, ll: VecLen::L256, rd, rn, rm: rn, imm: k });
            } else if k == 63 {
                let t = self.new_vec();
                self.emit(MInst::VexShiftImm256 { op: sse::PSHIFTD, ext: 4, rd: t, rn, amt: 31 });
                self.emit(MInst::VexUnImm256 { op: sse::PSHUFD, rd, rn: t, imm: 0xF5 });
            } else {
                let t1 = self.new_vec();
                self.emit(MInst::VexShiftImm256 { op: sse::PSHIFTQ, ext: 2, rd: t1, rn, amt: k });
                let bias = self.vconst256([1u64 << (63 - k); 4]);
                let t2 = self.new_vec();
                self.emit(MInst::VexAlu256 { op: sse::PXOR, rd: t2, rn: t1, rm: bias });
                self.emit(MInst::VexAlu256 { op: sse::PSUBQ, rd, rn: t2, rm: bias });
            }
            return;
        }
        let grp = match shape {
            VecShape::I16x16 => sse::PSHIFTW,
            VecShape::I32x8 => sse::PSHIFTD,
            VecShape::I64x4 => sse::PSHIFTQ,
            _ => unreachable!("256-bit integer shift shape"),
        };
        let ext = match op {
            BinaryOp::Ishl => 6,
            BinaryOp::Ushr => 2,
            _ => 4,
        };
        self.emit(MInst::VexShiftImm256 { op: grp, ext, rd, rn, amt: k });
    }

    /// 256-bit constant rotate (`k` already reduced mod lane width).
    pub(super) fn vrotate_const_256(&mut self, op: BinaryOp, shape: VecShape, rd: Reg, rn: Reg, k: u8) {
        if k == 0 {
            self.emit(MInst::VMov { rd, rn });
            return;
        }
        if matches!(shape, VecShape::I32x8 | VecShape::I64x4) {
            let evex_op = match (shape, op) {
                (VecShape::I32x8, BinaryOp::Rotl) => &evex::VPROLD_I,
                (VecShape::I32x8, BinaryOp::Rotr) => &evex::VPRORD_I,
                (VecShape::I64x4, BinaryOp::Rotl) => &evex::VPROLQ_I,
                _ => &evex::VPRORQ_I,
            };
            if evex_op.enabled(VecLen::L256, &self.c.features) && !crate::no_v512() {
                self.emit(MInst::Evex { op: evex_op, ll: VecLen::L256, rd, rn, rm: rn, imm: k });
                return;
            }
        }
        if !self.c.avx2 {
            let hi = self.new_vec();
            self.emit(MInst::VHalfHi { rd: hi, rn });
            let (r_lo, r_hi) = (self.new_vec(), self.new_vec());
            self.vrotate_const_128(op, shape.half(), r_lo, rn, k);
            self.vrotate_const_128(op, shape.half(), r_hi, hi, k);
            self.emit(MInst::VConcat { rd, lo: r_lo, hi: r_hi });
            return;
        }
        let w = shape.lane_bits() as u8;
        let left = if op == BinaryOp::Rotl { k } else { w - k };
        let right = w - left;
        if left % 8 == 0 {
            let bits = Self::byte_rotate_mask((w / 8) as usize, (left / 8) as usize);
            self.emit(MInst::VAluPoolV { op: sse::PSHUFB, rd, rn, bits, wide: true });
            return;
        }
        if shape == VecShape::I8x32 {
            let (hi0, lo0, hi, lo) = (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
            self.emit(MInst::VexShiftImm256 { op: sse::PSHIFTW, ext: 6, rd: hi0, rn, amt: left });
            self.emit(MInst::VexShiftImm256 { op: sse::PSHIFTW, ext: 2, rd: lo0, rn, amt: right });
            let mask = self.vconst256(Self::lane_splat256(VecShape::I8x32, (0xffu8 << left) as u64));
            self.emit(MInst::VexAlu256 { op: sse::PAND, rd: hi, rn: hi0, rm: mask });
            self.emit(MInst::VexAlu256 { op: sse::PANDN, rd: lo, rn: mask, rm: lo0 });
            self.emit(MInst::VexAlu256 { op: sse::POR, rd, rn: hi, rm: lo });
            return;
        }
        let grp = match shape {
            VecShape::I16x16 => sse::PSHIFTW,
            VecShape::I32x8 => sse::PSHIFTD,
            VecShape::I64x4 => sse::PSHIFTQ,
            _ => unreachable!("256-bit integer rotate shape"),
        };
        let (hi, lo) = (self.new_vec(), self.new_vec());
        self.emit(MInst::VexShiftImm256 { op: grp, ext: 6, rd: hi, rn, amt: left });
        self.emit(MInst::VexShiftImm256 { op: grp, ext: 2, rd: lo, rn, amt: right });
        self.emit(MInst::VexAlu256 { op: sse::POR, rd, rn: hi, rm: lo });
    }

    /// 256-bit uniform-count shift (`xcnt` has `cnt & (w - 1)` in low 64 bits).
    pub(super) fn vshift_uniform_256(&mut self, op: BinaryOp, shape: VecShape, rd: Reg, rn: Reg, xcnt: Reg) {
        if !self.c.avx2 {
            let hi = self.new_vec();
            self.emit(MInst::VHalfHi { rd: hi, rn });
            let (r_lo, r_hi) = (self.new_vec(), self.new_vec());
            self.vshift_uniform_128(op, shape.half(), r_lo, rn, xcnt);
            self.vshift_uniform_128(op, shape.half(), r_hi, hi, xcnt);
            self.emit(MInst::VConcat { rd, lo: r_lo, hi: r_hi });
            return;
        }
        if shape == VecShape::I8x32 {
            const LOW_BYTES: u64 = 0x00ff_00ff_00ff_00ff;
            let mask = self.vconst256([LOW_BYTES; 4]);
            match op {
                BinaryOp::Ishl => {
                    let (lo0, lo, hi0, hi) = (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
                    self.emit(MInst::VexAlu256 { op: sse::PSLLW, rd: lo0, rn, rm: xcnt });
                    self.emit(MInst::VexAlu256 { op: sse::PAND, rd: lo, rn: lo0, rm: mask });
                    self.emit(MInst::VexAlu256 { op: sse::PANDN, rd: hi0, rn: mask, rm: rn });
                    self.emit(MInst::VexAlu256 { op: sse::PSLLW, rd: hi, rn: hi0, rm: xcnt });
                    self.emit(MInst::VexAlu256 { op: sse::POR, rd, rn: lo, rm: hi });
                }
                BinaryOp::Ushr => {
                    let (lo0, lo, hi0, hi) = (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
                    self.emit(MInst::VexAlu256 { op: sse::PAND, rd: lo0, rn, rm: mask });
                    self.emit(MInst::VexAlu256 { op: sse::PSRLW, rd: lo, rn: lo0, rm: xcnt });
                    self.emit(MInst::VexAlu256 { op: sse::PSRLW, rd: hi0, rn, rm: xcnt });
                    self.emit(MInst::VexAlu256 { op: sse::PANDN, rd: hi, rn: mask, rm: hi0 });
                    self.emit(MInst::VexAlu256 { op: sse::POR, rd, rn: lo, rm: hi });
                }
                BinaryOp::Sshr => {
                    let (hi0, hi, lo0, lo1, lo) = (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
                    self.emit(MInst::VexAlu256 { op: sse::PSRAW, rd: hi0, rn, rm: xcnt });
                    self.emit(MInst::VexAlu256 { op: sse::PANDN, rd: hi, rn: mask, rm: hi0 });
                    self.emit(MInst::VexShiftImm256 { op: sse::PSHIFTW, ext: 6, rd: lo0, rn, amt: 8 });
                    self.emit(MInst::VexAlu256 { op: sse::PSRAW, rd: lo1, rn: lo0, rm: xcnt });
                    self.emit(MInst::VexShiftImm256 { op: sse::PSHIFTW, ext: 2, rd: lo, rn: lo1, amt: 8 });
                    self.emit(MInst::VexAlu256 { op: sse::POR, rd, rn: lo, rm: hi });
                }
                _ => unreachable!(),
            }
            return;
        }
        if shape == VecShape::I64x4 && op == BinaryOp::Sshr {
            if evex::VPSRAQ.enabled(VecLen::L256, &self.c.features) && !crate::no_v512() {
                self.emit(MInst::Evex { op: &evex::VPSRAQ, ll: VecLen::L256, rd, rn, rm: xcnt, imm: 0 });
            } else {
                let sign = self.vconst256([1u64 << 63; 4]);
                let (shifted, bias, flipped) = (self.new_vec(), self.new_vec(), self.new_vec());
                self.emit(MInst::VexAlu256 { op: sse::PSRLQ, rd: shifted, rn, rm: xcnt });
                self.emit(MInst::VexAlu256 { op: sse::PSRLQ, rd: bias, rn: sign, rm: xcnt });
                self.emit(MInst::VexAlu256 { op: sse::PXOR, rd: flipped, rn: shifted, rm: bias });
                self.emit(MInst::VexAlu256 { op: sse::PSUBQ, rd, rn: flipped, rm: bias });
            }
            return;
        }
        let sop = match (shape, op) {
            (VecShape::I16x16, BinaryOp::Ishl) => sse::PSLLW,
            (VecShape::I16x16, BinaryOp::Ushr) => sse::PSRLW,
            (VecShape::I16x16, BinaryOp::Sshr) => sse::PSRAW,
            (VecShape::I32x8, BinaryOp::Ishl) => sse::PSLLD,
            (VecShape::I32x8, BinaryOp::Ushr) => sse::PSRLD,
            (VecShape::I32x8, BinaryOp::Sshr) => sse::PSRAD,
            (VecShape::I64x4, BinaryOp::Ishl) => sse::PSLLQ,
            (VecShape::I64x4, BinaryOp::Ushr) => sse::PSRLQ,
            _ => unreachable!("256-bit uniform shift shape"),
        };
        self.emit(MInst::VexAlu256 { op: sop, rd, rn, rm: xcnt });
    }

    /// 256-bit uniform-count rotate (`xcnt` = `cnt & (w - 1)`, `xopp` = `w - xcnt`).
    pub(super) fn vrotate_uniform_256(
        &mut self,
        op: BinaryOp,
        shape: VecShape,
        rd: Reg,
        rn: Reg,
        xcnt: Reg,
        xopp: Option<Reg>,
    ) {
        if !self.c.avx2 {
            let hi = self.new_vec();
            self.emit(MInst::VHalfHi { rd: hi, rn });
            let (r_lo, r_hi) = (self.new_vec(), self.new_vec());
            self.vrotate_uniform_128(op, shape.half(), r_lo, rn, xcnt, xopp);
            self.vrotate_uniform_128(op, shape.half(), r_hi, hi, xcnt, xopp);
            self.emit(MInst::VConcat { rd, lo: r_lo, hi: r_hi });
            return;
        }
        if shape == VecShape::I8x32 {
            const LOW_BYTES: u64 = 0x00ff_00ff_00ff_00ff;
            let mask = self.vconst256([LOW_BYTES; 4]);
            let (e, e_hi, ee, o, o_lo, oo) =
                (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
            self.emit(MInst::VexAlu256 { op: sse::PAND, rd: e, rn, rm: mask });
            self.emit(MInst::VexShiftImm256 { op: sse::PSHIFTW, ext: 6, rd: e_hi, rn: e, amt: 8 });
            self.emit(MInst::VexAlu256 { op: sse::POR, rd: ee, rn: e, rm: e_hi });
            self.emit(MInst::VexAlu256 { op: sse::PANDN, rd: o, rn: mask, rm: rn });
            self.emit(MInst::VexShiftImm256 { op: sse::PSHIFTW, ext: 2, rd: o_lo, rn: o, amt: 8 });
            self.emit(MInst::VexAlu256 { op: sse::POR, rd: oo, rn: o, rm: o_lo });
            let (lo0, lo, hi0, hi) = (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
            if op == BinaryOp::Rotl {
                self.emit(MInst::VexAlu256 { op: sse::PSLLW, rd: lo0, rn: ee, rm: xcnt });
                self.emit(MInst::VexShiftImm256 { op: sse::PSHIFTW, ext: 2, rd: lo, rn: lo0, amt: 8 });
                self.emit(MInst::VexAlu256 { op: sse::PSLLW, rd: hi0, rn: oo, rm: xcnt });
                self.emit(MInst::VexAlu256 { op: sse::PANDN, rd: hi, rn: mask, rm: hi0 });
            } else {
                self.emit(MInst::VexAlu256 { op: sse::PSRLW, rd: lo0, rn: ee, rm: xcnt });
                self.emit(MInst::VexAlu256 { op: sse::PAND, rd: lo, rn: lo0, rm: mask });
                self.emit(MInst::VexAlu256 { op: sse::PSRLW, rd: hi0, rn: oo, rm: xcnt });
                self.emit(MInst::VexShiftImm256 { op: sse::PSHIFTW, ext: 6, rd: hi, rn: hi0, amt: 8 });
            }
            self.emit(MInst::VexAlu256 { op: sse::POR, rd, rn: lo, rm: hi });
            return;
        }
        let xopp = xopp.expect("opposite shift count for 16/32/64-bit uniform rotate");
        let (shl_op, shr_op) = match shape {
            VecShape::I16x16 => (sse::PSLLW, sse::PSRLW),
            VecShape::I32x8 => (sse::PSLLD, sse::PSRLD),
            VecShape::I64x4 => (sse::PSLLQ, sse::PSRLQ),
            _ => unreachable!("256-bit uniform rotate shape"),
        };
        let (lcnt, rcnt) = if op == BinaryOp::Rotl { (xcnt, xopp) } else { (xopp, xcnt) };
        let (hi, lo) = (self.new_vec(), self.new_vec());
        self.emit(MInst::VexAlu256 { op: shl_op, rd: hi, rn, rm: lcnt });
        self.emit(MInst::VexAlu256 { op: shr_op, rd: lo, rn, rm: rcnt });
        self.emit(MInst::VexAlu256 { op: sse::POR, rd, rn: hi, rm: lo });
    }

    /// Lowers 256-bit integer shifts and rotates natively whenever possible.
    fn try_lower_vshift_rotate_256(
        &mut self,
        inst: Inst,
        op: BinaryOp,
        shape: VecShape,
        args: [Value; 2],
        rd: Reg,
    ) -> bool {
        let is_rot = matches!(op, BinaryOp::Rotl | BinaryOp::Rotr);
        // 1. Constant splat count.
        if let Some(k) = self.splat_const_256(args[1], shape) {
            let k = (k % u64::from(shape.lane_bits())) as u8;
            self.consume(args[1]);
            let rn = self.reg(args[0]);
            if is_rot {
                self.vrotate_const_256(op, shape, rd, rn, k);
            } else {
                self.vshift_const_256(op, shape, rd, rn, k);
            }
            return true;
        }
        let vl_ok = !crate::no_v512();
        // 2. AVX-512VL direct per-lane variable rotate (1 instruction; wraps mod width in hardware).
        if is_rot && matches!(shape, VecShape::I32x8 | VecShape::I64x4) && vl_ok {
            let evex_op = match (shape, op) {
                (VecShape::I32x8, BinaryOp::Rotl) => &evex::VPROLVD,
                (VecShape::I32x8, BinaryOp::Rotr) => &evex::VPRORVD,
                (VecShape::I64x4, BinaryOp::Rotl) => &evex::VPROLVQ,
                _ => &evex::VPRORVQ,
            };
            if evex_op.enabled(VecLen::L256, &self.c.features) {
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.emit(MInst::Evex { op: evex_op, ll: VecLen::L256, rd, rn, rm, imm: 0 });
                return true;
            }
        }
        // 3. Uniform runtime splat.
        let has_var = match shape {
            VecShape::I32x8 | VecShape::I64x4 => self.c.avx2,
            VecShape::I16x16 => vl_ok && evex::VPSLLVW.enabled(VecLen::L256, &self.c.features),
            _ => false,
        };
        let need_opp = is_rot && shape != VecShape::I8x32;
        if let Some((xcnt, xopp)) = self.uniform_shift_xmm(args[1], shape, inst, need_opp, has_var) {
            let rn = self.reg(args[0]);
            if is_rot {
                self.vrotate_uniform_256(op, shape, rd, rn, xcnt, xopp);
            } else {
                self.vshift_uniform_256(op, shape, rd, rn, xcnt);
            }
            return true;
        }
        // 4. Per-lane variable shifts and rotates.
        if !is_rot {
            if vl_ok {
                let evex_var = match (shape, op) {
                    (VecShape::I64x4, BinaryOp::Sshr) => Some((&evex::VPSRAVQ, 63u64)),
                    (VecShape::I16x16, BinaryOp::Ishl) => Some((&evex::VPSLLVW, 15u64)),
                    (VecShape::I16x16, BinaryOp::Ushr) => Some((&evex::VPSRLVW, 15u64)),
                    (VecShape::I16x16, BinaryOp::Sshr) => Some((&evex::VPSRAVW, 15u64)),
                    _ => None,
                };
                if let Some((eop, mask_val)) = evex_var
                    && eop.enabled(VecLen::L256, &self.c.features)
                {
                    let rn = self.reg(args[0]);
                    let rm = self.reg(args[1]);
                    let mconst = self.vconst256(Self::lane_splat256(shape, mask_val));
                    let masked = self.new_vec();
                    self.emit(MInst::Evex { op: &evex::VPANDQ, ll: VecLen::L256, rd: masked, rn: rm, rm: mconst, imm: 0 });
                    self.emit(MInst::Evex { op: eop, ll: VecLen::L256, rd, rn, rm: masked, imm: 0 });
                    return true;
                }
            }
            if self.c.avx2 {
                if shape == VecShape::I64x4 && op == BinaryOp::Sshr {
                    let rn = self.reg(args[0]);
                    let rm = self.reg(args[1]);
                    let mconst = self.vconst256([63; 4]);
                    let masked = self.new_vec();
                    self.emit(MInst::VexAlu256 { op: sse::PAND, rd: masked, rn: rm, rm: mconst });
                    let sign = self.vconst256([1u64 << 63; 4]);
                    let (shifted, bias, flipped) = (self.new_vec(), self.new_vec(), self.new_vec());
                    self.emit(MInst::VexAlu256 { op: sse::VPSRLVQ, rd: shifted, rn, rm: masked });
                    self.emit(MInst::VexAlu256 { op: sse::VPSRLVQ, rd: bias, rn: sign, rm: masked });
                    self.emit(MInst::VexAlu256 { op: sse::PXOR, rd: flipped, rn: shifted, rm: bias });
                    self.emit(MInst::VexAlu256 { op: sse::PSUBQ, rd, rn: flipped, rm: bias });
                    return true;
                }
                let var_op = match (shape, op) {
                    (VecShape::I32x8, BinaryOp::Ishl) => Some((sse::VPSLLVD, 31u64)),
                    (VecShape::I32x8, BinaryOp::Ushr) => Some((sse::VPSRLVD, 31u64)),
                    (VecShape::I32x8, BinaryOp::Sshr) => Some((sse::VPSRAVD, 31u64)),
                    (VecShape::I64x4, BinaryOp::Ishl) => Some((sse::VPSLLVQ, 63u64)),
                    (VecShape::I64x4, BinaryOp::Ushr) => Some((sse::VPSRLVQ, 63u64)),
                    _ => None,
                };
                if let Some((vop, mask_val)) = var_op {
                    let rn = self.reg(args[0]);
                    let rm = self.reg(args[1]);
                    let mconst = self.vconst256(Self::lane_splat256(shape, mask_val));
                    let masked = self.new_vec();
                    self.emit(MInst::VexAlu256 { op: sse::PAND, rd: masked, rn: rm, rm: mconst });
                    self.emit(MInst::VexAlu256 { op: vop, rd, rn, rm: masked });
                    return true;
                }
            }
        } else {
            if vl_ok
                && shape == VecShape::I16x16
                && evex::VPSLLVW.enabled(VecLen::L256, &self.c.features)
            {
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                let mconst = self.vconst256(Self::lane_splat256(shape, 15));
                let wconst = self.vconst256(Self::lane_splat256(shape, 16));
                let (amt, opp, hi, lo) = (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
                self.emit(MInst::Evex { op: &evex::VPANDQ, ll: VecLen::L256, rd: amt, rn: rm, rm: mconst, imm: 0 });
                self.emit(MInst::Evex { op: &evex::VPSUBW, ll: VecLen::L256, rd: opp, rn: wconst, rm: amt, imm: 0 });
                let (lcnt, rcnt) = if op == BinaryOp::Rotl { (amt, opp) } else { (opp, amt) };
                self.emit(MInst::Evex { op: &evex::VPSLLVW, ll: VecLen::L256, rd: hi, rn, rm: lcnt, imm: 0 });
                self.emit(MInst::Evex { op: &evex::VPSRLVW, ll: VecLen::L256, rd: lo, rn, rm: rcnt, imm: 0 });
                self.emit(MInst::Evex { op: &evex::VPORQ, ll: VecLen::L256, rd, rn: hi, rm: lo, imm: 0 });
                return true;
            }
            if self.c.avx2 && matches!(shape, VecShape::I32x8 | VecShape::I64x4) {
                let (shl_op, shr_op, sub_op, w) = if shape == VecShape::I32x8 {
                    (sse::VPSLLVD, sse::VPSRLVD, sse::PSUBD, 32u64)
                } else {
                    (sse::VPSLLVQ, sse::VPSRLVQ, sse::PSUBQ, 64u64)
                };
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                let mconst = self.vconst256(Self::lane_splat256(shape, w - 1));
                let wconst = self.vconst256(Self::lane_splat256(shape, w));
                let (amt, opp, hi, lo) = (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
                self.emit(MInst::VexAlu256 { op: sse::PAND, rd: amt, rn: rm, rm: mconst });
                self.emit(MInst::VexAlu256 { op: sub_op, rd: opp, rn: wconst, rm: amt });
                let (lcnt, rcnt) = if op == BinaryOp::Rotl { (amt, opp) } else { (opp, amt) };
                self.emit(MInst::VexAlu256 { op: shl_op, rd: hi, rn, rm: lcnt });
                self.emit(MInst::VexAlu256 { op: shr_op, rd: lo, rn, rm: rcnt });
                self.emit(MInst::VexAlu256 { op: sse::POR, rd, rn: hi, rm: lo });
                return true;
            }
        }
        false
    }

    pub(super) fn widens_low_dwords(&self, args: [Value; 2], idx: [u8; 16]) -> bool {
        idx == VecShape::WIDEN_LOW_U32 && self.splat_const(args[1], VecShape::I64x2) == Some(0)
    }

    /// Matches a zero-extending shuffle `Shuffle([src, zero], idx)` from `from_b`
    /// to `to_b` starting at byte offset `base_byte` in `src`.
    fn zext_shuffle_kind(idx: [u8; 16], base_byte: usize) -> Option<(usize, usize)> {
        for (from_b, to_b) in [(1, 2), (1, 4), (1, 8), (2, 4), (2, 8), (4, 8)] {
            let lanes = 16 / to_b;
            let ok = (0..lanes).all(|k| {
                let src_start = base_byte + k * from_b;
                (0..from_b).all(|b| idx[k * to_b + b] as usize == src_start + b && src_start + b < 16)
                    && (from_b..to_b).all(|b| idx[k * to_b + b] >= 16)
            });
            if ok {
                return Some((from_b, to_b));
            }
        }
        None
    }

    fn pmovzx_op(from_b: usize, to_b: usize) -> Option<SseOp> {
        match (from_b, to_b) {
            (1, 2) => Some(sse::PMOVZXBW),
            (1, 4) => Some(sse::PMOVZXBD),
            (1, 8) => Some(sse::PMOVZXBQ),
            (2, 4) => Some(sse::PMOVZXWD),
            (2, 8) => Some(sse::PMOVZXWQ),
            (4, 8) => Some(sse::PMOVZXDQ),
            _ => None,
        }
    }

    /// Bytes a 256-bit `vpmovzx* ymm, xmm/m*` reads from its 128-bit source:
    /// the memory operand must cover exactly those bytes so a folded load
    /// neither faults past the source nor misses bytes the instruction reads.
    pub(super) fn pmovzx_read_bytes_256(op: SseOp) -> Option<usize> {
        match op {
            sse::PMOVZXBW | sse::PMOVZXWD | sse::PMOVZXDQ => Some(16),
            sse::PMOVZXBD | sse::PMOVZXWQ => Some(8),
            sse::PMOVZXBQ => Some(4),
            _ => None,
        }
    }

    /// Bytes a 128-bit `vpmovzx* xmm, xmm/m*` reads from its source.
    pub(super) fn pmovzx_read_bytes_128(op: SseOp) -> Option<usize> {
        match op {
            sse::PMOVZXBW | sse::PMOVZXWD | sse::PMOVZXDQ => Some(8),
            sse::PMOVZXBD | sse::PMOVZXWQ => Some(4),
            sse::PMOVZXBQ => Some(2),
            _ => None,
        }
    }

    /// A memory operand for a widening `pmovzx` that reads `read_bytes` from
    /// `src`. Folds a single-use 64-bit load under a single-use `splat.f64x2`
    /// (the widening only reads the low bytes of the splat, which are the
    /// scalar's), removing the `vmovddup` of the splat and the separate load;
    /// or a single-use `load.v128` when all 16 bytes are read.
    /// A single-use 128-bit vector load that can be folded into a 128-bit
    /// vector ALU instruction: AVX allows unaligned memory operands; legacy
    /// SSE2 requires guaranteed 16-byte alignment (`MemFlags::ALIGN16`).
    fn v128_mem_operand(&mut self, v: Value, user: Inst) -> Option<AMode> {
        let d = self.fusable(v, user)?;
        let InstData::Load { ty: Type::V128, flags, addr, offset } = *self.f.inst(d) else { return None };
        if !self.c.avx && !flags.contains(MemFlags::ALIGN16) {
            return None;
        }
        self.fuse(d);
        Some(self.amode(addr, i64::from(offset), d))
    }

    fn native_vbinary128(
        &self,
        op: BinaryOp,
        shape: VecShape,
        fp_comm: bool,
    ) -> Option<(SseOp, bool)> {
        let s = size_of(shape) as usize;
        let f32s = shape == VecShape::F32x4;
        match op {
            BinaryOp::Iadd => Some(([sse::PADDB, sse::PADDW, sse::PADDD, sse::PADDQ][s], true)),
            BinaryOp::Isub => Some(([sse::PSUBB, sse::PSUBW, sse::PSUBD, sse::PSUBQ][s], false)),
            BinaryOp::Imul => match shape {
                VecShape::I16x8 => Some((sse::PMULLW, true)),
                VecShape::I32x4 => Some((sse::PMULLD, true)),
                _ => None,
            },
            BinaryOp::Band => Some((sse::PAND, true)),
            BinaryOp::Bor => Some((sse::POR, true)),
            BinaryOp::Bxor => Some((sse::PXOR, true)),
            BinaryOp::Smin if s < 3 => Some(([sse::PMINSB, sse::PMINSW, sse::PMINSD][s], true)),
            BinaryOp::Smax if s < 3 => Some(([sse::PMAXSB, sse::PMAXSW, sse::PMAXSD][s], true)),
            BinaryOp::Umin if s < 3 => Some(([sse::PMINUB, sse::PMINUW, sse::PMINUD][s], true)),
            BinaryOp::Umax if s < 3 => Some(([sse::PMAXUB, sse::PMAXUW, sse::PMAXUD][s], true)),
            BinaryOp::Fadd | BinaryOp::FaddFast => Some((if f32s { sse::ADDPS } else { sse::ADDPD }, fp_comm)),
            BinaryOp::Fsub | BinaryOp::FsubFast => Some((if f32s { sse::SUBPS } else { sse::SUBPD }, false)),
            BinaryOp::Fmul | BinaryOp::FmulFast => Some((if f32s { sse::MULPS } else { sse::MULPD }, fp_comm)),
            BinaryOp::Fdiv => Some((if f32s { sse::DIVPS } else { sse::DIVPD }, false)),
            _ => None,
        }
    }

    /// Unwraps a fusable `splat.64(extractlane.64(x, 0))` feeding an op that
    /// reads only the low `<= 8` bytes of its 128-bit input, returning `x` and
    /// fusing the dead splat/extract.
    pub(super) fn pmovzx_unwrap_low64(&mut self, src: Value, user: Inst, read_bytes: usize) -> Value {
        let src = self.f.resolve(src);
        if read_bytes <= 8
            && let Some(d_splat) = self.fusable(src, user)
            && let InstData::Splat { shape: sp, arg: ext_v } = *self.f.inst(d_splat)
            && matches!(sp, VecShape::I64x2 | VecShape::F64x2)
            && let Some(d_ext) = self.fusable(ext_v, d_splat)
            && let InstData::ExtractLane { shape: es, lane: 0, arg: inner } = *self.f.inst(d_ext)
            && matches!(es, VecShape::I64x2 | VecShape::F64x2)
        {
            self.fuse(d_splat);
            self.fuse(d_ext);
            return self.f.resolve(inner);
        }
        src
    }

    /// A register whose low 64 bits are those of the `v128` `src`, for an op
    /// that reads nothing above them: the scalar of a single-use 64-bit
    /// splat needs no `movddup` first.
    pub(super) fn low_qword_reg(&mut self, src: Value, user: Inst) -> Reg {
        let Some(d_splat) = self.fusable(src, user) else { return self.reg(src) };
        let InstData::Splat { shape, arg } = *self.f.inst(d_splat) else { return self.reg(src) };
        match shape {
            VecShape::F64x2 => {
                self.fuse(d_splat);
                self.reg(arg)
            }
            VecShape::I64x2 => {
                self.fuse(d_splat);
                let rn = self.reg(arg);
                let rd = self.new_vec();
                self.emit(MInst::GprToXmm { sz: Sz::Q, rd, rn });
                rd
            }
            _ => self.reg(src),
        }
    }

    /// For a 256-bit zero-extending widening `vpmovzx* ymm, src` reading
    /// `read_bytes` (`8` or `16`), if `src` is a fusable zero-extended
    /// half-width load `insertlane(0, load_{read_bytes/2}, 0)` (optionally
    /// wrapped in `splat.64(extractlane.64(..., 0))`), a 128-bit VEX
    /// `vpmovzx* xmm, m_{read_bytes/2}` produces the exact same 256-bit result
    /// because VEX zeroes bits 128..255.
    pub(super) fn pmovzx_half_mem_operand(&mut self, src: Value, user: Inst, read_bytes: usize) -> Option<AMode> {
        let (want_shape, want_ty) = match read_bytes {
            8 => (VecShape::I32x4, Type::I32),
            16 => (VecShape::I64x2, Type::I64),
            _ => return None,
        };
        let mut cur = self.f.resolve(src);
        let mut fused_chain: SmallVec<[Inst; 2]> = SmallVec::new();
        let mut anchor = user;
        if read_bytes <= 8
            && let Some(d_splat) = self.fusable(cur, anchor)
            && let InstData::Splat { shape: sp, arg: ext_v } = *self.f.inst(d_splat)
            && matches!(sp, VecShape::I64x2 | VecShape::F64x2)
            && let Some(d_ext) = self.fusable(ext_v, d_splat)
            && let InstData::ExtractLane { shape: es, lane: 0, arg: inner } = *self.f.inst(d_ext)
            && matches!(es, VecShape::I64x2 | VecShape::F64x2)
        {
            fused_chain.push(d_splat);
            fused_chain.push(d_ext);
            anchor = d_ext;
            cur = self.f.resolve(inner);
        }
        let d_ins = self.fusable(cur, anchor)?;
        let InstData::InsertLane { shape, lane: 0, args: [base, val] } = *self.f.inst(d_ins) else {
            return None;
        };
        if shape != want_shape || self.zero_vector(base).is_none() {
            return None;
        }
        let d_load = self.fusable(val, d_ins)?;
        if self.c.inst_color[d_load.index()] != self.c.inst_color[user.index()] {
            return None;
        }
        let InstData::Load { ty, flags, addr, offset } = *self.f.inst(d_load) else { return None };
        if ty != want_ty || flags.contains(MemFlags::VOLATILE) {
            return None;
        }
        for d in fused_chain {
            self.fuse(d);
        }
        self.consume(base);
        self.fuse(d_ins);
        self.fuse(d_load);
        Some(self.amode(addr, i64::from(offset), d_load))
    }

    /// If `idx` is a constant 8x32 permute mask whose pairs `(2k, 2k+1)` select
    /// contiguous 64-bit qwords `(2*q, 2*q+1)`, returns the `vpermq` immediate.
    pub(super) fn vpermd_to_vpermq_imm(&self, idx: Value) -> Option<u8> {
        let q = self.const_qwords(idx)?;
        if q.len() != 4 {
            return None;
        }
        let lanes = [
            (q[0] as u32) & 7,
            ((q[0] >> 32) as u32) & 7,
            (q[1] as u32) & 7,
            ((q[1] >> 32) as u32) & 7,
            (q[2] as u32) & 7,
            ((q[2] >> 32) as u32) & 7,
            (q[3] as u32) & 7,
            ((q[3] >> 32) as u32) & 7,
        ];
        let mut imm = 0u8;
        for k in 0..4 {
            let lo = lanes[2 * k];
            let hi = lanes[2 * k + 1];
            if (lo & 1) != 0 || hi != lo + 1 {
                return None;
            }
            imm |= ((lo >> 1) as u8) << (2 * k);
        }
        Some(imm)
    }

    pub(super) fn pmovzx_mem_operand(&mut self, src: Value, user: Inst, read_bytes: usize) -> Option<AMode> {
        let src = self.f.resolve(src);
        if read_bytes <= 8
            && let Some(d_splat) = self.fusable(src, user)
            && let InstData::Splat { shape, arg } = *self.f.inst(d_splat)
            && matches!(shape, VecShape::I64x2 | VecShape::F64x2)
        {
            let arg = self.f.resolve(arg);
            let d_load = self.fusable(arg, d_splat)?;
            // The folded load executes at the widening, not at the pure splat.
            if self.c.inst_color[d_load.index()] != self.c.inst_color[user.index()] {
                return None;
            }
            let InstData::Load { ty, flags, addr, offset } = *self.f.inst(d_load) else { return None };
            if !matches!(ty, Type::I64 | Type::F64) || flags.contains(MemFlags::VOLATILE) {
                return None;
            }
            self.fuse(d_splat);
            self.fuse(d_load);
            return Some(self.amode(addr, i64::from(offset), d_load));
        }
        if read_bytes == 16
            && let Some(d_load) = self.fusable(src, user)
            && let InstData::Load { ty, flags, addr, offset } = *self.f.inst(d_load)
            && ty == Type::V128
            && !flags.contains(MemFlags::VOLATILE)
        {
            self.fuse(d_load);
            return Some(self.amode(addr, i64::from(offset), d_load));
        }
        None
    }

    /// The 128-bit source of `vpermd(vconcat(x, x), idx)` when every index is
    /// in the low half (`< 4`): `vpermd` then reads only `x`'s register, so
    /// the `vinserti128` concatenating the two identical halves is not needed.
    pub(super) fn vpermd_low_half_source(&mut self, src: Value, idx: Value, user: Inst) -> Option<Reg> {
        let q = self.const_qwords(idx)?;
        if q.len() != 4 {
            return None;
        }
        let lanes = [
            q[0] as u32,
            (q[0] >> 32) as u32,
            q[1] as u32,
            (q[1] >> 32) as u32,
            q[2] as u32,
            (q[2] >> 32) as u32,
            q[3] as u32,
            (q[3] >> 32) as u32,
        ];
        if lanes.iter().any(|&k| k >= 4) {
            return None;
        }
        let d = self.fusable(src, user)?;
        let InstData::VConcat { args: [lo, hi] } = *self.f.inst(d) else { return None };
        if self.f.resolve(lo) != self.f.resolve(hi) {
            return None;
        }
        self.fuse(d);
        Some(self.reg(lo))
    }

    /// Each dword holds two signed words. Adding the products of the
    /// low and high words in wrapping i32 arithmetic is exactly pmaddwd,
    /// including the pair of products of two -32768 values.
    fn try_word_dot(&mut self, inst: Inst, args: [Value; 2], rd: Reg) -> bool {
        let shape = VecShape::I32x4;
        let binary = |v, user, want| {
            let d = self.fusable(v, user)?;
            let InstData::VBinary { op, shape: s, args } = *self.f.inst(d) else { return None };
            (op == want && s == shape).then_some((d, args))
        };
        let shift = |v, user, want| {
            let (d, [x, n]) = binary(v, user, want)?;
            (self.splat_const_of(n, shape) == Some(16)).then_some((d, self.f.resolve(x), n))
        };
        let product = |v| {
            let (p, [a, b]) = binary(v, inst, BinaryOp::Imul)?;
            let (sa, x, na) = shift(a, p, BinaryOp::Sshr)?;
            let (sb, y, nb) = shift(b, p, BinaryOp::Sshr)?;
            Some(([p, sa, sb], [x, y], [na, nb]))
        };
        let Some(left) = product(args[0]) else { return false };
        let Some(right) = product(args[1]) else { return false };
        for (([p, a, b], [x, y], n), (high, [u, v], m)) in [(left, right), (right, left)] {
            let Some((sx, rx, nx)) = shift(x, a, BinaryOp::Ishl) else { continue };
            let Some((sy, ry, ny)) = shift(y, b, BinaryOp::Ishl) else { continue };
            if (rx, ry) != (u, v) && (rx, ry) != (v, u) {
                continue;
            }
            for d in [p, a, b, sx, sy].into_iter().chain(high) {
                self.fuse(d);
            }
            for value in [u, v, nx, ny].into_iter().chain(n).chain(m) {
                self.consume(value);
            }
            let rn = self.reg(rx);
            let rm = self.reg(ry);
            self.emit(MInst::VAlu { op: sse::PMADDWD, comm: true, rd, rn, rm });
            return true;
        }
        false
    }

    /// An arithmetic shift after a shuffle into the high byte of every
    /// lane sign-extends the selected bytes. Both halves must widen one
    /// contiguous prefix of the same source, in order.
    fn signed_byte_input(&self, v: Value, user: Inst) -> Option<(SseOp, Value, [Inst; 5], [Value; 5])> {
        let inst = self.fusable(v, user)?;
        let InstData::VConcat { args: [lo, hi] } = *self.f.inst(inst) else { return None };
        let half = |v, high| {
            let shift = self.fusable(v, inst)?;
            let InstData::VBinary { op: BinaryOp::Sshr, shape, args: [a, amount] } = *self.f.inst(shift) else {
                return None;
            };
            let (op, to) = match (shape, self.splat_const(amount, shape)?) {
                (VecShape::I16x8, 8) => (sse::PMOVSXBW, 2),
                (VecShape::I32x4, 24) => (sse::PMOVSXBD, 4),
                _ => return None,
            };
            let shuffle = self.fusable(a, shift)?;
            let InstData::Shuffle { args: [src, zero], idx } = *self.f.inst(shuffle) else { return None };
            if self.splat_const(zero, VecShape::I64x2) != Some(0) {
                return None;
            }
            // The shift discards the low bytes of each shuffled lane.
            let first = if high { 16 / to } else { 0 };
            for (lane, bytes) in idx.chunks_exact(to).enumerate() {
                if bytes[to - 1] as usize != first + lane {
                    return None;
                }
            }
            Some((op, self.f.resolve(src), shift, shuffle, zero, amount))
        };
        let (op, src, sl, pl, zl, al) = half(lo, false)?;
        let (other, dup, sh, ph, zh, ah) = half(hi, true)?;
        if op != other || src != dup || sl == sh || pl == ph {
            return None;
        }
        Some((op, src, [inst, sl, sh, pl, ph], [zl, zh, al, ah, dup]))
    }

    /// Keep a signed byte product in three AVX2 instructions when
    /// both inputs can be read directly by the widening operations.
    fn try_signed_byte_product(&mut self, inst: Inst, args: [Value; 2], mul: SseOp, rd: Reg) -> bool {
        let Some(a) = self.signed_byte_input(args[0], inst) else { return false };
        let Some(b) = self.signed_byte_input(args[1], inst) else { return false };
        let [rn, rm] = [a, b].map(|(op, src, defs, dead)| {
            for d in defs {
                self.fuse(d);
            }
            for v in dead {
                self.consume(v);
            }
            let rd = self.new_vec();
            let read_bytes = if op == sse::PMOVSXBD { 8 } else { 16 };
            if let Some(mem) = self.pmovzx_mem_operand(src, inst, read_bytes) {
                self.emit(MInst::VexUnMem256 { op, rd, mem });
            } else {
                let rn = self.reg(src);
                self.emit(MInst::VexUn256 { op, rd, rn });
            }
            rd
        });
        self.emit(MInst::VexAlu256 { op: mul, rd, rn, rm });
        true
    }

    /// Matches `VConcat(Shuffle([src, 0], lo), Shuffle([src, 0], hi))` into one AVX2 `vpmovzx* ymm, xmm`.
    #[allow(clippy::type_complexity)]
    fn vconcat_pmovzx(&self, lo: Value, hi: Value, inst: Inst) -> Option<(SseOp, Value, Inst, Inst, Value, Value, Value)> {
        let (d_lo, d_hi) = (self.fusable(lo, inst)?, self.fusable(hi, inst)?);
        if d_lo == d_hi {
            return None;
        }
        let (InstData::Shuffle { args: a_lo, idx: i_lo }, InstData::Shuffle { args: a_hi, idx: i_hi }) =
            (*self.f.inst(d_lo), *self.f.inst(d_hi))
        else {
            return None;
        };
        if self.f.resolve(a_lo[0]) != self.f.resolve(a_hi[0])
            || self.splat_const(a_lo[1], VecShape::I64x2) != Some(0)
            || self.splat_const(a_hi[1], VecShape::I64x2) != Some(0)
        {
            return None;
        }
        let (from_b, to_b) = Self::zext_shuffle_kind(i_lo, 0)?;
        let hi_base = (16 / to_b) * from_b;
        if Self::zext_shuffle_kind(i_hi, hi_base) != Some((from_b, to_b)) {
            return None;
        }
        let op = Self::pmovzx_op(from_b, to_b)?;
        Some((op, a_lo[0], d_lo, d_hi, a_lo[1], a_hi[1], a_hi[0]))
    }

    /// Whether every 32-bit lane of `v` (`v128` or `v256`) is known to have bit 31 clear (`<= i32::MAX`),
    /// so signed `cvtdq2ps`/`vcvtdq2ps` gives the exact unsigned `u32 -> f32` result.
    fn non_negative_i32_lanes(&self, v: Value, depth: u8) -> bool {
        if let Some(qwords) = self.const_qwords(v) {
            return qwords.iter().all(|&q| ((q as u32) >> 31) == 0 && (((q >> 32) as u32) >> 31) == 0);
        }
        let Some(depth) = depth.checked_sub(1) else { return false };
        let Some(&d) = self.f.value_inst_data(self.f.resolve(v)) else { return false };
        match d {
            InstData::VBinary { op: BinaryOp::Band, args: [a, b], .. } => {
                self.non_negative_i32_lanes(a, depth) || self.non_negative_i32_lanes(b, depth)
            }
            InstData::VBinary { op: BinaryOp::Ushr, shape: shape @ (VecShape::I32x4 | VecShape::I32x8), args: [_, n] } => {
                self.splat_const_of(n, shape).is_some_and(|k| k % 32 >= 1)
            }
            InstData::Shuffle { args, idx } => {
                self.splat_const(args[1], VecShape::I64x2) == Some(0)
                    && (0..4).all(|k| idx[4 * k + 3] >= 16)
            }
            InstData::VConcat { args: [lo, hi] } => {
                self.non_negative_i32_lanes(lo, depth) && self.non_negative_i32_lanes(hi, depth)
            }
            InstData::Splat { shape: VecShape::I32x4 | VecShape::I32x8, arg } => {
                matches!(self.f.value_inst_data(self.f.resolve(arg)), Some(InstData::Unary { op: UnaryOp::Uext, arg, .. }) if self.ty(*arg).bits() <= 16)
            }
            _ => false,
        }
    }

    /// Whether every 64-bit lane of `v` (a `v128` or a `v256`) is known to
    /// be in `0..=u32::MAX`.
    fn fits_u32_lanes(&self, v: Value) -> bool {
        self.lanes_fit(v, false, 4)
    }

    /// Whether every 64-bit lane of `v` (a `v128` or a `v256`) is known to
    /// be a sign-extended `i32`.
    fn fits_i32_lanes(&self, v: Value) -> bool {
        self.lanes_fit(v, true, 4)
    }

    fn lanes_fit(&self, v: Value, signed: bool, depth: u8) -> bool {
        let fits = |q: u64| if signed { i32::try_from(q as i64).is_ok() } else { q <= u64::from(u32::MAX) };
        if self.const_qwords(v).is_some_and(|q| q.iter().all(|&q| fits(q))) {
            return true;
        }
        let Some(depth) = depth.checked_sub(1) else { return false };
        let Some(&d) = self.f.value_inst_data(self.f.resolve(v)) else { return false };
        match d {
            // The high dword of both lanes comes from a zero.
            InstData::Shuffle { args, idx } => {
                !signed && self.splat_const(args[1], VecShape::I64x2) == Some(0) && idx.chunks(8).all(|lane| lane[4..].iter().all(|&b| b >= 16))
            }
            InstData::Splat { shape: VecShape::I64x2 | VecShape::I64x4, arg } => {
                let ext = if signed { UnaryOp::Sext } else { UnaryOp::Uext };
                matches!(self.f.value_inst_data(self.f.resolve(arg)), Some(InstData::Unary { op, arg, .. }) if *op == ext && self.ty(*arg).bits() <= 32)
            }
            // A bit clear in either operand is clear in the result.
            InstData::VBinary { op: BinaryOp::Band, args: [a, b], .. } => {
                !signed && (self.lanes_fit(a, false, depth) || self.lanes_fit(b, false, depth))
            }
            InstData::VBinary { op: op @ (BinaryOp::Ushr | BinaryOp::Sshr), shape: shape @ (VecShape::I64x2 | VecShape::I64x4), args: [_, n] } => {
                // A logical shift by 32 leaves 32 bits, which are a
                // non-negative `i32` only from 33 on.
                let least = match (op, signed) {
                    (BinaryOp::Ushr, false) | (BinaryOp::Sshr, true) => 32,
                    (BinaryOp::Ushr, true) => 33,
                    _ => return false,
                };
                self.splat_const_of(n, shape).is_some_and(|n| n % 64 >= least)
            }
            InstData::VBinary { op: BinaryOp::Isub, .. } if signed => self.sign_extended_lanes(v).is_some_and(|x| self.lanes_fit(x, false, depth)),
            InstData::VConcat { args: [lo, hi] } => self.lanes_fit(lo, signed, depth) && self.lanes_fit(hi, signed, depth),
            InstData::Call { callee, .. } => {
                self.decls.func(callee).name == if signed { "__forge_x86_vpmovsxdq_256" } else { "__forge_x86_vpmovzxdq_256" }
            }
            _ => false,
        }
    }

    /// `x` when `v` is `(x ^ 0x8000_0000) - 0x8000_0000` in 64-bit lanes: the
    /// low 32 bits of `x`, sign-extended, if `x` has no others. Either way
    /// the low 32 bits of `v` are those of `x`.
    fn sign_extended_lanes(&self, v: Value) -> Option<Value> {
        let bias = |m: Value| self.const_qwords(m).is_some_and(|q| q.iter().all(|&q| q == 1 << 31));
        let InstData::VBinary { op: BinaryOp::Isub, shape: VecShape::I64x2 | VecShape::I64x4, args: [flipped, m] } = *self.f.value_inst_data(self.f.resolve(v))? else {
            return None;
        };
        let InstData::VBinary { op: BinaryOp::Bxor, args: [x, y], .. } = *self.f.value_inst_data(self.f.resolve(flipped))? else { return None };
        if !bias(m) {
            return None;
        }
        if bias(y) { Some(x) } else { bias(x).then_some(y) }
    }

    /// The 64-bit words of a constant vector: two of a `v128`, four of a `v256`.
    pub(super) fn const_qwords(&self, v: Value) -> Option<SmallVec<[u64; 4]>> {
        let half = |h: Value| match *self.f.value_inst_data(self.f.resolve(h))? {
            InstData::Vconst { bits } => Some(bits),
            InstData::Splat { shape, arg } if shape.bits() == 128 => Some(Self::lane_splat(shape, self.iconst(arg)?)),
            _ => None,
        };
        match *self.f.value_inst_data(self.f.resolve(v))? {
            InstData::Splat { shape, arg } if shape.bits() == 256 => Some(SmallVec::from_elem(Self::lane_splat(shape, self.iconst(arg)?)[0], 4)),
            InstData::VConcat { args: [lo, hi] } => {
                let (lo, hi) = (half(lo)?, half(hi)?);
                Some(SmallVec::from_slice(&[lo[0], lo[1], hi[0], hi[1]]))
            }
            InstData::VHalf { hi, arg } if self.ty(arg) == Type::V256 => {
                let q = self.const_qwords(arg)?;
                if q.len() == 4 {
                    Some(SmallVec::from_slice(if hi { &q[2..4] } else { &q[0..2] }))
                } else {
                    None
                }
            }
            _ => half(v).map(|bits| SmallVec::from_slice(&bits)),
        }
    }

    fn splat_const_of(&self, v: Value, shape: VecShape) -> Option<u64> {
        if shape.bits() == 256 { self.splat_const_256(v, shape) } else { self.splat_const(v, shape) }
    }

    /// True when every byte lane of `v` (of shape `I8x16` or `I8x32`) is statically
    /// known to be `< 16`, so x86 `pshufb`/`vpshufb` matches Forge IR `Swizzle`
    /// semantics directly in 1 instruction without clamping `16..=127` to zero.
    fn swizzle_idx_lt16(&self, v: Value, shape: VecShape) -> bool {
        let v = self.f.resolve(v);
        if let Some(qwords) = self.const_qwords(v) {
            return qwords.iter().all(|&q| q.to_le_bytes().iter().all(|&b| b < 16));
        }
        let Some(&InstData::VBinary { op, shape: s, args: [a, b] }) = self.f.value_inst_data(v) else {
            return false;
        };
        if s.bits() != shape.bits() {
            return false;
        }
        match op {
            BinaryOp::Band => {
                (s == shape
                    && (self.splat_const_of(a, shape).is_some_and(|k| k <= 15)
                        || self.splat_const_of(b, shape).is_some_and(|k| k <= 15)))
                    || self.const_qwords(a).is_some_and(|qw| qw.iter().all(|&q| q.to_le_bytes().iter().all(|&x| x <= 15)))
                    || self.const_qwords(b).is_some_and(|qw| qw.iter().all(|&q| q.to_le_bytes().iter().all(|&x| x <= 15)))
            }
            BinaryOp::Ushr if s == shape => self.splat_const_of(b, shape).is_some_and(|k| (k % 8) >= 4),
            _ => false,
        }
    }

    /// Fuses `Band(Ushr(x, k), splat(mask))` on `I8x16`/`I8x32` into a single
    /// `psrlw/vpsrlw k` + `pand/vpand (mask & (0xff >> k))` (avoiding a double mask
    /// when `Ushr(x, 4)` is followed by `Band(_, 0x0f)`).
    fn try_fuse_byte_ushr_band(&mut self, inst: Inst, shape: VecShape, args: [Value; 2], rd: Reg, wide: bool) -> bool {
        debug_assert!(!wide || self.c.avx2);
        for (u_val, m_val) in [(args[0], args[1]), (args[1], args[0])] {
            let Some(m) = self.splat_const_of(m_val, shape) else { continue };
            let Some(u_inst) = self.fusable(u_val, inst) else { continue };
            let InstData::VBinary { op: BinaryOp::Ushr, shape: us, args: [src, sh] } = *self.f.inst(u_inst) else {
                continue;
            };
            if us != shape {
                continue;
            }
            let Some(k_raw) = self.splat_const_of(sh, shape) else { continue };
            let k = (k_raw % 8) as u8;
            if k == 0 {
                continue;
            }
            self.fuse(u_inst);
            self.consume(sh);
            self.consume(m_val);
            let rn = self.reg(src);
            let eff_mask = ((m as u8) & (0xffu8 >> k)) as u64;
            let t = self.new_vec();
            if wide {
                self.emit(MInst::VexShiftImm256 { op: sse::PSHIFTW, ext: 2, rd: t, rn, amt: k });
                let mv = self.vconst256(Self::lane_splat256(VecShape::I8x32, eff_mask));
                self.emit(MInst::VexAlu256 { op: sse::PAND, rd, rn: t, rm: mv });
            } else {
                self.emit(MInst::VShiftImm { op: sse::PSHIFTW, ext: 2, rd: t, rn, amt: k });
                let mv = self.vconst(Self::lane_splat(VecShape::I8x16, eff_mask));
                self.emit(MInst::VAlu { op: sse::PAND, comm: true, rd, rn: t, rm: mv });
            }
            return true;
        }
        false
    }

    /// General byte `Swizzle` (`i8x16`, or 2x16-byte in-lane `i8x32` with `wide` + AVX2):
    /// `paddusb(idx, 0x70)` maps `0..=15` to `0x70..=0x7F` (bit 7 clear, low nibble preserved)
    /// and every `16..=255` to `0x80..=0xFF` (bit 7 set), so `pshufb`/`vpshufb` outputs
    /// `table[idx]` for `idx < 16` and `0` for `idx >= 16`.
    fn swizzle_bytes(&mut self, rd: Reg, rn: Reg, rm: Reg, wide: bool) {
        const CLAMP_ADD: u64 = 0x7070_7070_7070_7070;
        let clamped = self.new_vec();
        if wide {
            debug_assert!(self.c.avx2);
            let bias = self.vconst256([CLAMP_ADD; 4]);
            self.emit(MInst::VexAlu256 { op: sse::PADDUSB, rd: clamped, rn: rm, rm: bias });
            self.emit(MInst::VexAlu256 { op: sse::PSHUFB, rd, rn, rm: clamped });
        } else {
            let bias = self.vconst([CLAMP_ADD; 2]);
            self.emit(MInst::VAlu { op: sse::PADDUSB, comm: true, rd: clamped, rn: rm, rm: bias });
            self.emit(MInst::VAlu { op: sse::PSHUFB, comm: false, rd, rn, rm: clamped });
        }
    }

    /// The 64-bit lane product of `args` into `rd` (`wide`: `v256`, AVX2),
    /// without the lane-by-lane fallback: x86 has no 64-bit lane multiply
    /// below AVX-512DQ, but `pmuludq` (SSE2, AVX2) multiplies the low 32
    /// bits of each lane into 64. With `a = ah 2^32 + al` and
    /// `b = bh 2^32 + bl`, `a b mod 2^64 = al bl + ((ah bl + al bh) << 32)`
    /// ([`Mul64::General`]); a constant splat `b` takes fewer instructions
    /// ([`mul64_plan`]). Lean: `wave29_collect_mul64.lean`
    /// (`Wave29Mul64.lower_correct`).
    fn lower_mul64(&mut self, args: [Value; 2], rd: Reg, wide: bool) {
        let shape = if wide { VecShape::I64x4 } else { VecShape::I64x2 };
        let (x, y, c) = match (self.splat_const_of(args[0], shape), self.splat_const_of(args[1], shape)) {
            (_, Some(c)) => (args[0], args[1], Some(c)),
            (Some(c), None) => (args[1], args[0], Some(c)),
            (None, None) => (args[0], args[1], None),
        };
        let plan = mul64_plan(c);
        let shift = |me: &mut Self, ext: u8, rd: Reg, rn: Reg, amt: u8| {
            if wide {
                me.emit(MInst::VexShiftImm256 { op: sse::PSHIFTQ, ext, rd, rn, amt });
            } else {
                me.emit(MInst::VShiftImm { op: sse::PSHIFTQ, ext, rd, rn, amt });
            }
        };
        let alu = |me: &mut Self, op: SseOp, comm: bool, rd: Reg, rn: Reg, rm: Reg| {
            if wide {
                me.emit(MInst::VexAlu256 { op, rd, rn, rm });
            } else {
                me.emit(MInst::VAlu { op, comm, rd, rn, rm });
            }
        };
        // `vpmullq` (AVX-512DQ and VL) where a product takes more than shifts and an addition.
        let ll = if wide { VecLen::L256 } else { VecLen::L128 };
        if matches!(plan, Mul64::Lo32 | Mul64::General) && evex::VPMULLQ.enabled(ll, &self.c.features) && !crate::no_v512() {
            let rn = self.reg(x);
            let rm = self.reg(y);
            self.emit(MInst::Evex { op: &evex::VPMULLQ, ll, rd, rn, rm, imm: 0 });
            return;
        }
        // ext 6: shift left, ext 2: logical shift right.
        match plan {
            Mul64::Shl(0) => {
                self.consume(y);
                let rn = self.reg(x);
                self.emit(MInst::VMov { rd, rn });
            }
            Mul64::Shl(1) => {
                self.consume(y);
                let rn = self.reg(x);
                alu(self, sse::PADDQ, true, rd, rn, rn);
            }
            Mul64::Shl(k) => {
                self.consume(y);
                let rn = self.reg(x);
                shift(self, 6, rd, rn, k);
            }
            Mul64::ShlAdd(k) | Mul64::ShlSub(k) => {
                self.consume(y);
                let rn = self.reg(x);
                let t = self.new_vec();
                shift(self, 6, t, rn, k);
                if matches!(plan, Mul64::ShlAdd(_)) {
                    alu(self, sse::PADDQ, true, rd, t, rn);
                } else {
                    alu(self, sse::PSUBQ, false, rd, t, rn);
                }
            }
            Mul64::Neg => {
                self.consume(y);
                let rn = self.reg(x);
                let z = if wide { self.vconst256([0; 4]) } else { self.vconst([0; 2]) };
                alu(self, sse::PSUBQ, false, rd, z, rn);
            }
            Mul64::Lo32 => {
                // `al c + ((ah c) << 32)`: `pmuludq` reads `c` from the low dword of each lane.
                let rn = self.reg(x);
                let rm = self.reg(y);
                let (hi, hc, lo) = (self.new_vec(), self.new_vec(), self.new_vec());
                shift(self, 2, hi, rn, 32);
                alu(self, sse::PMULUDQ, true, hc, hi, rm);
                let hs = self.new_vec();
                shift(self, 6, hs, hc, 32);
                alu(self, sse::PMULUDQ, true, lo, rn, rm);
                alu(self, sse::PADDQ, true, rd, hs, lo);
            }
            Mul64::General => {
                let rn = self.reg(x);
                let rm = self.reg(y);
                self.mul_qwords(rd, rn, rm, wide);
            }
        }
    }

    /// `pmuludq` or `pmuldq` when it computes the 64-bit lane product of
    /// `args`: each multiplies the low 32 bits of every lane, zero- or
    /// sign-extended, to 64 bits, which is the whole product of lanes that
    /// already are such an extension.
    fn widening_mul(&self, args: [Value; 2]) -> Option<SseOp> {
        if args.iter().all(|&v| self.fits_u32_lanes(v)) {
            Some(sse::PMULUDQ)
        } else if args.iter().all(|&v| self.fits_i32_lanes(v)) {
            Some(sse::PMULDQ)
        } else {
            None
        }
    }

    /// The values and dwords that dword `k` of `v` is a copy of, from `v`
    /// itself on, looking through the instructions of `block` that only
    /// move or keep it.
    fn dword_sources(&self, mut v: Value, mut k: u8, block: u32) -> SmallVec<[(Value, u8); 8]> {
        let mut sources = SmallVec::new();
        for _ in 0..8 {
            v = self.f.resolve(v);
            sources.push((v, k));
            let Some(d) = self.f.value_inst(v) else { break };
            if self.c.inst_block[d.index()] != block {
                break;
            }
            match *self.f.inst(d) {
                InstData::Shuffle { args, idx } => {
                    let from = &idx[4 * k as usize..][..4];
                    if from[0] % 4 != 0 || from[0] >= 32 || !(1..4).all(|n| from[n] == from[0] + n as u8) {
                        break;
                    }
                    (v, k) = (args[usize::from(from[0] / 16)], from[0] % 16 / 4);
                }
                InstData::VHalf { hi, arg } => (v, k) = (arg, k + 4 * u8::from(hi)),
                InstData::VConcat { args: [lo, hi] } => (v, k) = if k < 4 { (lo, k) } else { (hi, k - 4) },
                InstData::VBinary { op: BinaryOp::Band, args: [a, b], .. } => {
                    let keeps = |m: Value| self.const_qwords(m).is_some_and(|q| (q[usize::from(k / 2)] >> (32 * (k % 2))) as u32 == u32::MAX);
                    v = if keeps(b) {
                        a
                    } else if keeps(a) {
                        b
                    } else {
                        break;
                    };
                }
                InstData::VBinary { op: BinaryOp::Isub, .. } if k % 2 == 0 && let Some(x) = self.sign_extended_lanes(v) => v = x,
                // The low half of a lane shifted right by 32 is its high half.
                InstData::VBinary { op: BinaryOp::Ushr | BinaryOp::Sshr, shape: shape @ (VecShape::I64x2 | VecShape::I64x4), args: [x, n] }
                    if k % 2 == 0 && self.splat_const_of(n, shape).is_some_and(|n| n % 64 == 32) =>
                {
                    (v, k) = (x, k + 1);
                }
                InstData::Call { callee, args }
                    if k % 2 == 0 && matches!(&*self.decls.func(callee).name, "__forge_x86_vpmovsxdq_256" | "__forge_x86_vpmovzxdq_256") =>
                {
                    (v, k) = (self.f.list(args)[0], k / 2);
                }
                _ => break,
            }
        }
        sources
    }

    /// A register with the low 32 bits of every 64-bit lane of `v`, which
    /// is all `pmuludq` and `pmuldq` read of an operand: the masks, shifts
    /// and extensions that only clear or sign-fill the high halves are
    /// skipped (`_mm_mul_epu32` masks both operands with `0xffff_ffff`).
    fn low_dwords_reg(&mut self, v: Value, user: Inst) -> Reg {
        let v = self.f.resolve(v);
        let block = self.c.inst_block[user.index()];
        let lanes = if self.ty(v) == Type::V256 { 4 } else { 2 };
        let sources: SmallVec<[_; 4]> = (0..lanes).map(|i| self.dword_sources(v, 2 * i, block)).collect();
        // The furthest value with every one of them in the same lane.
        let src = sources[0].iter().rev().map(|&(src, _)| src).find(|&src| {
            src != v && self.ty(src) == self.ty(v) && (0..lanes).all(|i| sources[usize::from(i)].contains(&(src, 2 * i)))
        });
        if let Some(src) = src {
            self.c.uses[src.index()] += 1;
            self.drop_use(v, user);
            return self.reg(src);
        }
        // The high halves, when no value has them as low halves: a logical
        // shift moves them there (64-bit arithmetic shifts go lane by lane).
        if let Some(d) = self.fusable(v, user)
            && let InstData::VBinary { op: BinaryOp::Sshr, shape: shape @ (VecShape::I64x2 | VecShape::I64x4), args: [x, n] } = *self.f.inst(d)
            && self.splat_const_of(n, shape).is_some_and(|n| n % 64 == 32)
        {
            self.fuse(d);
            self.consume(n);
            let rn = self.reg(x);
            let rd = self.new_vec();
            if shape.bits() == 256 {
                self.emit(MInst::VexShiftImm256 { op: sse::PSHIFTQ, ext: 2, rd, rn, amt: 32 });
            } else {
                self.emit(MInst::VShiftImm { op: sse::PSHIFTQ, ext: 2, rd, rn, amt: 32 });
            }
            return rd;
        }
        self.reg(v)
    }

    /// Removes the use `user` has of `v`, for an operand lowered another way.
    fn drop_use(&mut self, v: Value, user: Inst) {
        let Some(d) = self.fusable(v, user) else { return self.consume(v) };
        self.fuse(d);
        let mut ops: SmallVec<[Value; 4]> = SmallVec::new();
        self.f.for_each_arg(d, |v| ops.push(v));
        for v in ops {
            self.consume(v);
        }
    }

    pub(super) fn widen_low_dwords(&mut self, rd: Reg, src: Value, inst: Inst) {
        if let Some(splat) = self.fusable(src, inst)
            && let InstData::Splat { shape: VecShape::I64x2, arg } = *self.f.inst(splat)
        {
            let load = self.fusable(arg, inst);
            let preceding = &self.f.block_insts(Block(self.cur_block))[..self.cur_pos];
            if let Some(load) = load
                && preceding.iter().rev().take_while(|&&i| i != load).all(|&i| {
                    let d = self.f.inst(i);
                    d.is_pure() || matches!(d, InstData::Load { flags, .. } if !flags.contains(MemFlags::VOLATILE))
                })
                && let Some(mem) = self.mem_operand(arg, inst, Type::I64)
            {
                self.fuse(splat);
                self.emit(MInst::Load { op: LoadOp::Z32x2, rd, mem });
                return;
            }
            self.fuse(splat);
            let scalar = self.reg(arg);
            let packed = self.new_vec();
            self.emit(MInst::GprToXmm { sz: Sz::Q, rd: packed, rn: scalar });
            self.emit(MInst::VUn { op: sse::PMOVZXDQ, rd, rn: packed });
            return;
        }
        let rn = self.reg(src);
        self.emit(MInst::VUn { op: sse::PMOVZXDQ, rd, rn });
    }

    /// The byte sign mask of a comparison against zero is already in the input.
    pub(super) fn byte_mask_reg(&mut self, arg: Value, user: Inst) -> Reg {
        if let Some(i) = self.fusable(arg, user)
            && let InstData::VIcmp { cc, shape: VecShape::I8x16, args: [a, b] } = *self.f.inst(i)
        {
            let pair = match cc {
                IntCC::Slt => Some((a, b)),
                IntCC::Sgt => Some((b, a)),
                _ => None,
            };
            if let Some((v, z)) = pair && self.splat_const(z, VecShape::I8x16) == Some(0) {
                self.fuse(i);
                self.consume(z);
                return self.reg(v);
            }
        }
        self.reg(arg)
    }

    /// The constant every lane of `v` holds when read as `shape`, if it is
    /// a constant splat there. A `splat` of another shape is one only if
    /// its lanes repeat at the width of `shape` too (`splat.i32x4
    /// 0x80003` is not a splat of i16 lanes).
    fn splat_const(&self, v: Value, shape: VecShape) -> Option<u64> {
        let bits = match *self.f.value_inst_data(self.f.resolve(v))? {
            InstData::Splat { shape: s, arg } => Self::lane_splat(s, self.iconst(arg)?),
            InstData::Vconst { bits } => bits,
            _ => return None,
        };
        let lb = shape.lane_bits();
        let mask = shape.lane_ty().mask();
        let lane = |i: u32| (bits[(i * lb / 64) as usize] >> (i * lb % 64)) & mask;
        (1..shape.lanes()).all(|i| lane(i) == lane(0)).then(|| lane(0))
    }

    /// The byte sign mask of a 256-bit comparison against zero is already in the input.
    fn byte_mask_reg_256(&mut self, arg: Value, user: Inst) -> Reg {
        if let Some(i) = self.fusable(arg, user)
            && let InstData::VIcmp { cc, shape: VecShape::I8x32, args: [a, b] } = *self.f.inst(i)
        {
            let pair = match cc {
                IntCC::Slt => Some((a, b)),
                IntCC::Sgt => Some((b, a)),
                _ => None,
            };
            if let Some((v, z)) = pair && self.splat_const_256(z, VecShape::I8x32) == Some(0) {
                self.fuse(i);
                self.consume(z);
                return self.reg(v);
            }
        }
        self.reg(arg)
    }

    /// The constant every lane of `v` (a `v256`) holds when read as `shape`,
    /// if it is a constant splat across all 256 bits.
    fn splat_const_256(&self, v: Value, shape: VecShape) -> Option<u64> {
        let bits: [u64; 4] = match *self.f.value_inst_data(self.f.resolve(v))? {
            InstData::Splat { shape: s, arg } => {
                let half = Self::lane_splat(s, self.iconst(arg)?);
                [half[0], half[1], half[0], half[1]]
            }
            InstData::VConcat { args: [lo, hi] } => {
                let lb = match *self.f.value_inst_data(self.f.resolve(lo))? {
                    InstData::Vconst { bits } => bits,
                    InstData::Splat { shape: s, arg } => Self::lane_splat(s, self.iconst(arg)?),
                    _ => return None,
                };
                let hb = match *self.f.value_inst_data(self.f.resolve(hi))? {
                    InstData::Vconst { bits } => bits,
                    InstData::Splat { shape: s, arg } => Self::lane_splat(s, self.iconst(arg)?),
                    _ => return None,
                };
                [lb[0], lb[1], hb[0], hb[1]]
            }
            _ => return None,
        };
        let lb = shape.lane_bits();
        let mask = shape.lane_ty().mask();
        let lane = |i: u32| (bits[(i * lb / 64) as usize] >> (i * lb % 64)) & mask;
        (1..shape.lanes()).all(|i| lane(i) == lane(0)).then(|| lane(0))
    }

    /// If `v` is a fusable `~x` (`VUnary(Bnot, x)` or `VBinary(Bxor, x, all_ones)`),
    /// fuses it and returns `Some(x)`.
    fn fuse_bnot_256(&mut self, v: Value, shape: VecShape, user: Inst) -> Option<Value> {
        let d = self.fusable(v, user)?;
        match *self.f.inst(d) {
            InstData::VUnary { op: UnaryOp::Bnot, arg, .. } => {
                self.fuse(d);
                Some(arg)
            }
            InstData::VBinary { op: BinaryOp::Bxor, args: [a, b], .. } => {
                let all = shape.lane_ty().mask();
                if self.splat_const_256(b, shape) == Some(all) {
                    self.fuse(d);
                    self.consume(b);
                    Some(a)
                } else if self.splat_const_256(a, shape) == Some(all) {
                    self.fuse(d);
                    self.consume(a);
                    Some(b)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    pub(super) fn splat(&mut self, shape: VecShape, rd: Reg, rn: Reg) {
        if shape.bits() == 256 {
            if self.c.avx2 {
                match shape {
                    VecShape::I8x32 | VecShape::I16x16 | VecShape::I32x8 | VecShape::I64x4 => {
                        let (sz, op) = match shape {
                            VecShape::I8x32 => (Sz::L, sse::VPBROADCASTB),
                            VecShape::I16x16 => (Sz::L, sse::VPBROADCASTW),
                            VecShape::I32x8 => (Sz::L, sse::VPBROADCASTD),
                            VecShape::I64x4 => (Sz::Q, sse::VPBROADCASTQ),
                            _ => unreachable!(),
                        };
                        let t = self.new_vec();
                        self.emit(MInst::GprToXmm { sz, rd: t, rn });
                        self.emit(MInst::VexUn256 { op, rd, rn: t });
                        return;
                    }
                    VecShape::F32x8 => {
                        self.emit(MInst::VexUn256 { op: sse::BROADCASTSS, rd, rn });
                        return;
                    }
                    VecShape::F64x4 => {
                        self.emit(MInst::VexUn256 { op: sse::BROADCASTSD, rd, rn });
                        return;
                    }
                    _ => {}
                }
            }
            let half = self.new_vec();
            self.splat(shape.half(), half, rn);
            self.emit(MInst::VConcat { rd, lo: half, hi: half });
            return;
        }
        match shape {
            VecShape::I8x16 => {
                let t = self.new_vec();
                self.emit(MInst::GprToXmm { sz: Sz::L, rd: t, rn });
                if self.c.avx2 {
                    self.emit(MInst::VUn { op: sse::VPBROADCASTB, rd, rn: t });
                } else {
                    let z = self.new_vec();
                    self.emit(MInst::VConst { rd: z, bits: [0, 0] });
                    self.emit(MInst::VAlu { op: sse::PSHUFB, comm: false, rd, rn: t, rm: z });
                }
            }
            VecShape::I16x8 => {
                let t = self.new_vec();
                self.emit(MInst::GprToXmm { sz: Sz::L, rd: t, rn });
                if self.c.avx2 {
                    self.emit(MInst::VUn { op: sse::VPBROADCASTW, rd, rn: t });
                } else {
                    let u = self.new_vec();
                    self.emit(MInst::VUnImm { op: sse::PSHUFLW, rd: u, rn: t, imm: 0 });
                    self.emit(MInst::VUnImm { op: sse::PSHUFD, rd, rn: u, imm: 0 });
                }
            }
            VecShape::I32x4 => {
                let t = self.new_vec();
                self.emit(MInst::GprToXmm { sz: Sz::L, rd: t, rn });
                self.emit(MInst::VUnImm { op: sse::PSHUFD, rd, rn: t, imm: 0 });
            }
            VecShape::I64x2 => {
                let t = self.new_vec();
                self.emit(MInst::GprToXmm { sz: Sz::Q, rd: t, rn });
                self.emit(MInst::VUnImm { op: sse::PSHUFD, rd, rn: t, imm: 0x44 });
            }
            VecShape::F32x4 => self.emit(MInst::VUnImm { op: sse::PSHUFD, rd, rn, imm: 0 }),
            VecShape::F64x2 => self.emit(MInst::VUn { op: sse::MOVDDUP, rd, rn }),
            _ => unreachable!("handled above"),
        }
    }

    /// `rd` (scalar of the lane type) = lane `lane` of the vector `rn`.
    pub(super) fn extract_lane(&mut self, shape: VecShape, lane: u8, rd: Reg, rn: Reg) {
        if shape.bits() == 256 {
            let half = shape.half();
            let half_lanes = half.lanes() as u8;
            if lane < half_lanes {
                self.extract_lane(half, lane, rd, rn);
            } else {
                let hi = self.new_vec();
                self.emit(MInst::VHalfHi { rd: hi, rn });
                self.extract_lane(half, lane - half_lanes, rd, hi);
            }
            return;
        }
        match shape {
            VecShape::F32x4 => {
                if lane == 0 {
                    self.emit(MInst::FMov { rd, rn });
                } else {
                    self.emit(MInst::VUnImm { op: sse::PSHUFD, rd, rn, imm: lane });
                }
            }
            VecShape::F64x2 => {
                if lane == 0 {
                    self.emit(MInst::FMov { rd, rn });
                } else {
                    self.emit(MInst::VExtrHiF64 { rd, rn });
                }
            }
            _ => self.emit(MInst::VExtr { size: size_of(shape), rd, rn, lane }),
        }
    }

    pub(super) fn insert_lane(&mut self, shape: VecShape, lane: u8, rd: Reg, rn: Reg, rm: Reg) {
        if shape.bits() == 256 {
            let half = shape.half();
            let half_lanes = half.lanes() as u8;
            let hi = self.new_vec();
            self.emit(MInst::VHalfHi { rd: hi, rn });
            if lane < half_lanes {
                let new_lo = self.new_vec();
                self.insert_lane(half, lane, new_lo, rn, rm);
                self.emit(MInst::VConcat { rd, lo: new_lo, hi });
            } else {
                let new_hi = self.new_vec();
                self.insert_lane(half, lane - half_lanes, new_hi, hi, rm);
                self.emit(MInst::VConcat { rd, lo: rn, hi: new_hi });
            }
            return;
        }
        match shape {
            VecShape::F32x4 => self.emit(MInst::VAluImm { op: sse::INSERTPS, rd, rn, rm, imm: lane << 4 }),
            VecShape::F64x2 => {
                let op = if lane == 0 { sse::MOVSD } else { sse::MOVLHPS };
                self.emit(MInst::VAlu { op, comm: false, rd, rn, rm });
            }
            _ => self.emit(MInst::VInsr { size: size_of(shape), rd, rn, rm, lane }),
        }
    }

    fn vfcmp128(&mut self, cc: FloatCC, shape: VecShape, rd: Reg, ra: Reg, rb: Reg) {
        let op = if shape == VecShape::F32x4 { sse::CMPPS } else { sse::CMPPD };
        let (rn, rm, imm) = match cc {
            FloatCC::Eq => (ra, rb, 0),
            FloatCC::Lt => (ra, rb, 1),
            FloatCC::Le => (ra, rb, 2),
            FloatCC::Uno => (ra, rb, 3),
            FloatCC::Ne => (ra, rb, 4),
            FloatCC::Ord => (ra, rb, 7),
            FloatCC::Gt => (rb, ra, 1),
            FloatCC::Ge => (rb, ra, 2),
        };
        self.emit(MInst::VAluImm { op, rd, rn, rm, imm });
    }

    pub(super) fn vfcmp256(&mut self, cc: FloatCC, shape: VecShape, rd: Reg, ra: Reg, rb: Reg) {
        let op = if shape == VecShape::F32x8 { sse::CMPPS } else { sse::CMPPD };
        let (rn, rm, imm) = match cc {
            FloatCC::Eq => (ra, rb, 0),
            FloatCC::Lt => (ra, rb, 1),
            FloatCC::Le => (ra, rb, 2),
            FloatCC::Uno => (ra, rb, 3),
            FloatCC::Ne => (ra, rb, 4),
            FloatCC::Ord => (ra, rb, 7),
            FloatCC::Gt => (rb, ra, 1),
            FloatCC::Ge => (rb, ra, 2),
        };
        self.emit(MInst::VexAluImm256 { op, rd, rn, rm, imm });
    }

    pub(super) fn vbitmask128(&mut self, shape: VecShape, rd: Reg, rn: Reg) {
        match shape {
            VecShape::I8x16 => self.emit(MInst::VMovmsk { op: sse::PMOVMSKB, rd, rn }),
            VecShape::I32x4 | VecShape::F32x4 => self.emit(MInst::VMovmsk { op: sse::MOVMSKPS, rd, rn }),
            VecShape::I64x2 | VecShape::F64x2 => self.emit(MInst::VMovmsk { op: sse::MOVMSKPD, rd, rn }),
            VecShape::I16x8 => {
                // The high byte of every lane to the low 8 bytes, the rest zero.
                let t = self.new_vec();
                self.emit(MInst::VAluPoolV { op: sse::PSHUFB, rd: t, rn, bits: [0x0F0D_0B09_0705_0301, 0x8080_8080_8080_8080], wide: false });
                self.emit(MInst::VMovmsk { op: sse::PMOVMSKB, rd, rn: t });
            }
            _ => unreachable!("128-bit shape expected"),
        }
    }

    /// rd = (m & a) | (!m & b)
    fn vselect(&mut self, rd: Reg, m: Reg, a: Reg, b: Reg) {
        if self.c.features.avx512f && self.c.features.avx512vl && !crate::no_v512() {
            self.emit(MInst::EvexTern { op: &evex::VPTERNLOGQ, ll: VecLen::L128, rd, ra: m, rb: a, rc: b, imm: 0xCA });
            return;
        }
        let (t1, t2) = (self.new_vec(), self.new_vec());
        self.emit(MInst::VAlu { op: sse::PAND, comm: true, rd: t1, rn: a, rm: m });
        self.emit(MInst::VAlu { op: sse::PANDN, comm: false, rd: t2, rn: m, rm: b });
        self.emit(MInst::VAlu { op: sse::POR, comm: true, rd, rn: t1, rm: t2 });
    }

    /// `lo` and `hi` as halves of 256-bit values, `(a, a_hi, b, b_hi)`,
    /// when at least one is a high half.
    fn halves_of_wide(&self, lo: Value, hi: Value) -> Option<(Value, bool, Value, bool)> {
        let half = |v: Value| match self.f.value_inst_data(self.f.resolve(v)) {
            Some(&InstData::VHalf { hi, arg }) if self.f.value_type(arg) == Type::V256 => Some((self.f.resolve(arg), hi)),
            _ => None,
        };
        let ((a, a_hi), (b, b_hi)) = (half(lo)?, half(hi)?);
        (a_hi || b_hi).then_some((a, a_hi, b, b_hi))
    }

    pub(super) fn vconst(&mut self, bits: [u64; 2]) -> Reg {
        let c = self.new_vec();
        self.emit(MInst::VConst { rd: c, bits });
        c
    }

    fn vnot(&mut self, rd: Reg, rn: Reg) {
        if self.c.features.avx512f && self.c.features.avx512vl && !crate::no_v512() {
            self.emit(MInst::Evex { op: &evex::VPTERNLOGQ, ll: VecLen::L128, rd, rn, rm: rn, imm: 0x33 });
            return;
        }
        let ones = self.vconst([u64::MAX, u64::MAX]);
        self.emit(MInst::VAlu { op: sse::PXOR, comm: true, rd, rn, rm: ones });
    }

    /// The add of `shape`'s lanes, for the integer lane widths x86 shifts:
    /// `x << 1` is `x + x`.
    fn lane_add(shape: VecShape) -> Option<SseOp> {
        match shape.lane_bits() {
            _ if shape.is_float() => None,
            8 => Some(sse::PADDB),
            16 => Some(sse::PADDW),
            32 => Some(sse::PADDD),
            64 => Some(sse::PADDQ),
            _ => None,
        }
    }

    /// The same 64-bit pattern in both halves, built from a lane pattern.
    pub(super) fn lane_splat(shape: VecShape, lane: u64) -> [u64; 2] {
        let lb = shape.lane_bits();
        let mut v = 0u64;
        let mut i = 0;
        while i < 64 {
            v |= (lane & shape.lane_ty().mask()) << i;
            i += lb;
        }
        [v, v]
    }

    fn lower_vicmp128(&mut self, inst: Inst, cc: IntCC, shape: VecShape, args: [Value; 2], rd: Reg) {
        let s = size_of(shape) as usize;
        // Lean Wave 29 T17–T19: rewrite strict unsigned constant bounds (`a >u k`, `a <u k`,
        // and swapped constant-left equivalents) on 8/16/32-bit lanes to zero (saturated) or
        // inclusive `Uge`/`Ule` (`PMAXU`/`PMINU` + `PCMPEQ`, 2 insns, 0 sign-flip constants).
        if s < 3 && matches!(cc, IntCC::Ugt | IntCC::Ult) {
            let const_side = if let Some(k) = self.splat_const(args[1], shape) {
                Some((args[0], args[1], cc, k))
            } else {
                self.splat_const(args[0], shape).map(|k| (args[1], args[0], cc.swap(), k))
            };
            if let Some((var_arg, c_arg, eff_cc, k)) = const_side {
                let lane_max = shape.lane_ty().mask();
                match eff_cc {
                    IntCC::Ugt if k == lane_max => {
                        self.consume(args[0]);
                        self.consume(args[1]);
                        self.emit(MInst::VConst { rd, bits: [0, 0] });
                        return;
                    }
                    IntCC::Ult if k == 0 => {
                        self.consume(args[0]);
                        self.consume(args[1]);
                        self.emit(MInst::VConst { rd, bits: [0, 0] });
                        return;
                    }
                    IntCC::Ugt => {
                        self.consume(c_arg);
                        let rn = self.reg(var_arg);
                        let rm = self.vconst(Self::lane_splat(shape, k + 1));
                        self.vicmp(IntCC::Uge, shape, rd, rn, rm);
                        return;
                    }
                    IntCC::Ult => {
                        self.consume(c_arg);
                        let rn = self.reg(var_arg);
                        let rm = self.vconst(Self::lane_splat(shape, k - 1));
                        self.vicmp(IntCC::Ule, shape, rd, rn, rm);
                        return;
                    }
                    _ => unreachable!(),
                }
            }
        }
        // VEX 128-bit vpcmpeq*/vpcmpgt* accept unaligned memory operands.
        if self.c.avx {
            let eq = [sse::PCMPEQB, sse::PCMPEQW, sse::PCMPEQD, sse::PCMPEQQ][s];
            let gt = [sse::PCMPGTB, sse::PCMPGTW, sse::PCMPGTD, sse::PCMPGTQ][s];
            let folded = match cc {
                IntCC::Eq | IntCC::Ne => {
                    if let Some(mem) = self.mem_operand(args[1], inst, Type::V128) {
                        Some((args[0], mem, eq, cc == IntCC::Ne))
                    } else {
                        self.mem_operand(args[0], inst, Type::V128).map(|mem| (args[1], mem, eq, cc == IntCC::Ne))
                    }
                }
                IntCC::Sgt | IntCC::Sle => {
                    self.mem_operand(args[1], inst, Type::V128).map(|mem| (args[0], mem, gt, cc == IntCC::Sle))
                }
                IntCC::Slt | IntCC::Sge => {
                    self.mem_operand(args[0], inst, Type::V128).map(|mem| (args[1], mem, gt, cc == IntCC::Sge))
                }
                _ => None,
            };
            if let Some((reg_arg, mem, op, neg)) = folded {
                let rn = self.reg(reg_arg);
                if neg {
                    let t = self.new_vec();
                    self.emit(MInst::VAluMem { op, rd: t, rn, mem });
                    self.vnot(rd, t);
                } else {
                    self.emit(MInst::VAluMem { op, rd, rn, mem });
                }
                return;
            }
        }
        let rn = self.reg(args[0]);
        let rm = self.reg(args[1]);
        self.vicmp(cc, shape, rd, rn, rm);
    }

    fn lower_vicmp256(&mut self, inst: Inst, cc: IntCC, shape: VecShape, args: [Value; 2], rd: Reg) {
        debug_assert!(self.c.avx2 && shape.bits() == 256);
        let s = size_of(shape) as usize;
        // Lean Wave 29 T17–T19: strict unsigned constant-bound rewrite on 8/16/32-bit AVX2 lanes.
        if s < 3 && matches!(cc, IntCC::Ugt | IntCC::Ult) {
            let const_side = if let Some(k) = self.splat_const_256(args[1], shape) {
                Some((args[0], args[1], cc, k))
            } else {
                self.splat_const_256(args[0], shape).map(|k| (args[1], args[0], cc.swap(), k))
            };
            if let Some((var_arg, c_arg, eff_cc, k)) = const_side {
                let lane_max = shape.lane_ty().mask();
                match eff_cc {
                    IntCC::Ugt if k == lane_max => {
                        self.consume(args[0]);
                        self.consume(args[1]);
                        self.emit(MInst::VConst256 { rd, bits: [0; 4] });
                        return;
                    }
                    IntCC::Ult if k == 0 => {
                        self.consume(args[0]);
                        self.consume(args[1]);
                        self.emit(MInst::VConst256 { rd, bits: [0; 4] });
                        return;
                    }
                    IntCC::Ugt => {
                        self.consume(c_arg);
                        let rn = self.reg(var_arg);
                        let rm = self.vconst256(Self::lane_splat256(shape, k + 1));
                        self.vicmp256(IntCC::Uge, shape, rd, rn, rm);
                        return;
                    }
                    IntCC::Ult => {
                        self.consume(c_arg);
                        let rn = self.reg(var_arg);
                        let rm = self.vconst256(Self::lane_splat256(shape, k - 1));
                        self.vicmp256(IntCC::Ule, shape, rd, rn, rm);
                        return;
                    }
                    _ => unreachable!(),
                }
            }
        }
        let eq = [sse::PCMPEQB, sse::PCMPEQW, sse::PCMPEQD, sse::PCMPEQQ][s];
        let gt = [sse::PCMPGTB, sse::PCMPGTW, sse::PCMPGTD, sse::PCMPGTQ][s];
        let folded = match cc {
            IntCC::Eq | IntCC::Ne => {
                if let Some(mem) = self.mem_operand(args[1], inst, Type::V256) {
                    Some((args[0], mem, eq, cc == IntCC::Ne))
                } else {
                    self.mem_operand(args[0], inst, Type::V256).map(|mem| (args[1], mem, eq, cc == IntCC::Ne))
                }
            }
            IntCC::Sgt | IntCC::Sle => {
                self.mem_operand(args[1], inst, Type::V256).map(|mem| (args[0], mem, gt, cc == IntCC::Sle))
            }
            IntCC::Slt | IntCC::Sge => {
                self.mem_operand(args[0], inst, Type::V256).map(|mem| (args[1], mem, gt, cc == IntCC::Sge))
            }
            _ => None,
        };
        if let Some((reg_arg, mem, op, neg)) = folded {
            let rn = self.reg(reg_arg);
            if neg {
                let t = self.new_vec();
                self.emit(MInst::VexAluMem256 { op, rd: t, rn, mem });
                let ones = self.vconst256([u64::MAX; 4]);
                self.emit(MInst::VexAlu256 { op: sse::PXOR, rd, rn: t, rm: ones });
            } else {
                self.emit(MInst::VexAluMem256 { op, rd, rn, mem });
            }
            return;
        }
        let rn = self.reg(args[0]);
        let rm = self.reg(args[1]);
        self.vicmp256(cc, shape, rd, rn, rm);
    }

    fn vicmp(&mut self, cc: IntCC, shape: VecShape, rd: Reg, rn: Reg, rm: Reg) {
        let s = size_of(shape) as usize;
        let eq = [sse::PCMPEQB, sse::PCMPEQW, sse::PCMPEQD, sse::PCMPEQQ][s];
        let gt = [sse::PCMPGTB, sse::PCMPGTW, sse::PCMPGTD, sse::PCMPGTQ][s];
        // Lean Wave 29 T15/T16/T19: a <=u b <-> min_u(a, b) == a; a >=u b <-> max_u(a, b) == a.
        // Baseline x86-64-v2 provides PMINUB/PMAXUB (SSE2) and PMINUW/PMAXUW/PMINUD/PMAXUD (SSE4.1).
        if matches!(cc, IntCC::Ule | IntCC::Uge) && s < 3 {
            let mm = if cc == IntCC::Ule {
                [sse::PMINUB, sse::PMINUW, sse::PMINUD][s]
            } else {
                [sse::PMAXUB, sse::PMAXUW, sse::PMAXUD][s]
            };
            let t = self.new_vec();
            self.emit(MInst::VAlu { op: mm, comm: true, rd: t, rn, rm });
            self.emit(MInst::VAlu { op: eq, comm: true, rd, rn: t, rm: rn });
            return;
        }
        let (mut a, mut b) = (rn, rm);
        if !matches!(cc, IntCC::Eq | IntCC::Ne) && !cc.is_signed() {
            // Unsigned: flip the sign bits, then compare signed.
            let sign = self.vconst(Self::lane_splat(shape, 1 << (shape.lane_bits() - 1)));
            let (x, y) = (self.new_vec(), self.new_vec());
            self.emit(MInst::VAlu { op: sse::PXOR, comm: true, rd: x, rn: a, rm: sign });
            self.emit(MInst::VAlu { op: sse::PXOR, comm: true, rd: y, rn: b, rm: sign });
            (a, b) = (x, y);
        }
        // (operands, negate)
        let (x, y, op, neg) = match cc {
            IntCC::Eq => (a, b, eq, false),
            IntCC::Ne => (a, b, eq, true),
            IntCC::Sgt | IntCC::Ugt => (a, b, gt, false),
            IntCC::Slt | IntCC::Ult => (b, a, gt, false),
            IntCC::Sle | IntCC::Ule => (a, b, gt, true),
            IntCC::Sge | IntCC::Uge => (b, a, gt, true),
        };
        if neg {
            let t = self.new_vec();
            self.emit(MInst::VAlu { op, comm: op == eq, rd: t, rn: x, rm: y });
            self.vnot(rd, t);
        } else {
            self.emit(MInst::VAlu { op, comm: op == eq, rd, rn: x, rm: y });
        }
    }

    pub(super) fn vconst256(&mut self, bits: [u64; 4]) -> Reg {
        let c = self.new_vec();
        self.emit(MInst::VConst256 { rd: c, bits });
        c
    }

    fn lane_splat256(shape: VecShape, lane: u64) -> [u64; 4] {
        let h = Self::lane_splat(shape, lane);
        [h[0], h[1], h[0], h[1]]
    }

    pub(super) fn vicmp256(&mut self, cc: IntCC, shape: VecShape, rd: Reg, rn: Reg, rm: Reg) {
        debug_assert!(self.c.avx2 && shape.bits() == 256);
        let s = size_of(shape) as usize;
        let eq = [sse::PCMPEQB, sse::PCMPEQW, sse::PCMPEQD, sse::PCMPEQQ][s];
        let gt = [sse::PCMPGTB, sse::PCMPGTW, sse::PCMPGTD, sse::PCMPGTQ][s];
        // Lean Wave 29 T15/T16/T19: AVX2 8/16/32-bit unsigned <= / >= via VPMINU/VPMAXU + VPCMPEQ.
        if matches!(cc, IntCC::Ule | IntCC::Uge) && s < 3 {
            let mm = if cc == IntCC::Ule {
                [sse::PMINUB, sse::PMINUW, sse::PMINUD][s]
            } else {
                [sse::PMAXUB, sse::PMAXUW, sse::PMAXUD][s]
            };
            let t = self.new_vec();
            self.emit(MInst::VexAlu256 { op: mm, rd: t, rn, rm });
            self.emit(MInst::VexAlu256 { op: eq, rd, rn: t, rm: rn });
            return;
        }
        let (mut a, mut b) = (rn, rm);
        if !matches!(cc, IntCC::Eq | IntCC::Ne) && !cc.is_signed() {
            let sign = self.vconst256(Self::lane_splat256(shape, 1 << (shape.lane_bits() - 1)));
            let (x, y) = (self.new_vec(), self.new_vec());
            self.emit(MInst::VexAlu256 { op: sse::PXOR, rd: x, rn: a, rm: sign });
            self.emit(MInst::VexAlu256 { op: sse::PXOR, rd: y, rn: b, rm: sign });
            (a, b) = (x, y);
        }
        let (x, y, op, neg) = match cc {
            IntCC::Eq => (a, b, eq, false),
            IntCC::Ne => (a, b, eq, true),
            IntCC::Sgt | IntCC::Ugt => (a, b, gt, false),
            IntCC::Slt | IntCC::Ult => (b, a, gt, false),
            IntCC::Sle | IntCC::Ule => (a, b, gt, true),
            IntCC::Sge | IntCC::Uge => (b, a, gt, true),
        };
        if neg {
            let t = self.new_vec();
            self.emit(MInst::VexAlu256 { op, rd: t, rn: x, rm: y });
            let ones = self.vconst256([u64::MAX; 4]);
            self.emit(MInst::VexAlu256 { op: sse::PXOR, rd, rn: t, rm: ones });
        } else {
            self.emit(MInst::VexAlu256 { op, rd, rn: x, rm: y });
        }
    }

    /// Wave 29.2 (Lean T7, T9–T12): Fuse `VReduce(Umin, shape, arg) == 0` into `PTEST`/`VPTEST`.
    /// Returns the condition code for `result == 0` (`Cc::Ae` on CF fast path, `Cc::Ne` on general
    /// `PCMPEQ 0` + `PTEST` path). Fuses nothing when returning `None`.
    pub(super) fn ptest_umin_zero(&mut self, d: Inst, shape: VecShape, arg: Value) -> Option<Cc> {
        if shape.is_float() || !matches!(shape.bits(), 128 | 256) || self.ty(arg) != shape.vec_type() {
            return None;
        }
        let wide = shape.bits() == 256;
        if wide && !self.c.avx {
            return None;
        }
        let is_splat_one = |v: Value| -> bool {
            if wide {
                self.splat_const_256(v, shape) == Some(1)
            } else {
                self.splat_const(v, shape) == Some(1)
            }
        };
        // Fast path A (Lean T9–T11): certified low-bit lane equivalence (`x != 0 <-> (x & 1) != 0`),
        // strictly requiring matching lane width and vector width (`bs.lane_bits() == shape.lane_bits()`).
        // `PTEST(rn, rm=splat(1))` sets `CF = ((~rn) & 1) == 0`, so `CF == 0` (`Cc::Ae`) iff any lane is 0.
        let arg_r = self.f.resolve(arg);
        if let Some(data) = self.f.value_inst_data(arg_r).copied() {
            match data {
                InstData::VBinary { op: BinaryOp::Band, shape: bs, args: [p, q] }
                    if bs.lane_bits() == shape.lane_bits() && bs.bits() == shape.bits() =>
                {
                    let pair = if is_splat_one(q) {
                        Some((p, q))
                    } else if is_splat_one(p) {
                        Some((q, p))
                    } else {
                        None
                    };
                    if let Some((src, ones)) = pair {
                        // T9: `(~(src & ones)) & ones == (~src) & ones`, so a fusable `Band` can be elided.
                        if let Some(band_i) = self.fusable(arg, d) {
                            self.fuse(d);
                            self.fuse(band_i);
                            let rn = self.reg(src);
                            let rm = self.reg(ones);
                            self.emit(MInst::VTest { op: sse::PTEST, wide, rn, rm });
                            return Some(Cc::Ae);
                        }
                        self.fuse(d);
                        let rn = self.reg(arg);
                        let rm = if wide {
                            self.vconst256(Self::lane_splat256(shape, 1))
                        } else {
                            self.vconst(Self::lane_splat(shape, 1))
                        };
                        self.emit(MInst::VTest { op: sse::PTEST, wide, rn, rm });
                        return Some(Cc::Ae);
                    }
                }
                InstData::VBinary { op: BinaryOp::Umin, shape: bs, args: [p, q] }
                    if bs.lane_bits() == shape.lane_bits()
                        && bs.bits() == shape.bits()
                        && (is_splat_one(q) || is_splat_one(p)) =>
                {
                    // T9/T10: `Umin(x, 1)` satisfies `lowBitCert`, but MUST NOT elide `Umin` (`x = 2` counterexample).
                    self.fuse(d);
                    let rn = self.reg(arg);
                    let rm = if wide {
                        self.vconst256(Self::lane_splat256(shape, 1))
                    } else {
                        self.vconst(Self::lane_splat(shape, 1))
                    };
                    self.emit(MInst::VTest { op: sse::PTEST, wide, rn, rm });
                    return Some(Cc::Ae);
                }
                InstData::VIcmp { shape: cs, .. } | InstData::VFcmp { shape: cs, .. }
                    if cs.lane_bits() == shape.lane_bits() && cs.bits() == shape.bits() =>
                {
                    self.fuse(d);
                    let rn = self.reg(arg);
                    let rm = if wide {
                        self.vconst256(Self::lane_splat256(shape, 1))
                    } else {
                        self.vconst(Self::lane_splat(shape, 1))
                    };
                    self.emit(MInst::VTest { op: sse::PTEST, wide, rn, rm });
                    return Some(Cc::Ae);
                }
                _ => {}
            }
        }
        // General path B (Lean T12): arbitrary integer vector via `PCMPEQ(arg, 0)` + `PTEST(eq0, eq0)`.
        // `ZF == 0` (`Cc::Ne`) iff some lane equals 0 (`VReduce(Umin) == 0`).
        // 256-bit `VPCMPEQ*` requires AVX2; 128-bit `PCMPEQ{B,W,D,Q}` + `PTEST` are baseline x86-64-v2.
        if wide && !self.c.avx2 {
            return None;
        }
        self.fuse(d);
        let rn = self.reg(arg);
        let s = size_of(shape) as usize;
        let eq = [sse::PCMPEQB, sse::PCMPEQW, sse::PCMPEQD, sse::PCMPEQQ][s];
        let eq0 = self.new_vec();
        if wide {
            let z = self.vconst256([0; 4]);
            self.emit(MInst::VexAlu256 { op: eq, rd: eq0, rn, rm: z });
        } else {
            let z = self.vconst([0, 0]);
            self.emit(MInst::VAlu { op: eq, comm: true, rd: eq0, rn, rm: z });
        }
        self.emit(MInst::VTest { op: sse::PTEST, wide, rn: eq0, rm: eq0 });
        Some(Cc::Ne)
    }

    /// Lowers a `VSelect` whose mask is a single-use float comparison: the
    /// vector form of the scalar `select_min_max` and `select_fcmp_zero`
    /// peepholes in `lower.rs`. Returns whether it emitted the select.
    ///
    /// A strict `lt`/`gt` comparison of its own two arms (in either order) is
    /// one `vminps`/`vmaxps` (`vminpd`/`vmaxpd`): x86 returns its second source
    /// for a NaN on either side and for two zeros, which is the select's
    /// second arm when the ordered comparison is false, so NaN payloads and
    /// zero signs are kept bit for bit. A select against a zero vector
    /// (`x != x ? 0 : x`, `ord x, x ? x : 0`, ...) becomes a `vcmpps`/`vcmppd`
    /// mask followed by `vandps`, the mask selecting the non-zero arm.
    fn try_lower_vselect_float(&mut self, inst: Inst, args: [Value; 3], rd: Reg) -> bool {
        let [m_val, a_val, b_val] = args;
        let Some(cmp_i) = self.fusable(m_val, inst) else { return false };
        let InstData::VFcmp { cc, shape, args: [x, y] } = *self.f.inst(cmp_i) else { return false };
        if !shape.is_float() || !matches!(shape.bits(), 128 | 256) {
            return false;
        }
        let vty = shape.vec_type();
        if self.ty(a_val) != vty || self.ty(b_val) != vty || self.ty(x) != vty || self.ty(y) != vty {
            return false;
        }
        let (ar, br, xr, yr) = (self.f.resolve(a_val), self.f.resolve(b_val), self.f.resolve(x), self.f.resolve(y));
        let (min_op, max_op, cmp_op) = if shape.lane_ty() == Type::F32 {
            (sse::MINPS, sse::MAXPS, sse::CMPPS)
        } else {
            (sse::MINPD, sse::MAXPD, sse::CMPPD)
        };
        let wide = shape.bits() == 256;

        // Strict comparison of its own two arms: exactly min/max, bit for bit.
        if matches!(cc, FloatCC::Lt | FloatCC::Gt) && xr != yr {
            let pair = if (ar, br) == (xr, yr) {
                Some((cc == FloatCC::Gt, xr, yr))
            } else if (ar, br) == (yr, xr) {
                Some((cc == FloatCC::Lt, yr, xr))
            } else {
                None
            };
            if let Some((max, rn, rm)) = pair {
                self.fuse(cmp_i);
                // The select's arms alone now read the two operands.
                self.consume(x);
                self.consume(y);
                let rn = self.reg(rn);
                let rm = self.reg(rm);
                let op = if max { max_op } else { min_op };
                if wide {
                    self.emit(MInst::VexAlu256 { op, rd, rn, rm });
                } else {
                    // `comm: false`: the source order decides which operand a
                    // NaN or a zero pair returns.
                    self.emit(MInst::VAlu { op, comm: false, rd, rn, rm });
                }
                return true;
            }
        }

        // A zero arm: the comparison mask selects the non-zero arm.
        let a_zero = self.zero_vector(a_val) == Some(vty);
        let b_zero = self.zero_vector(b_val) == Some(vty);
        if (a_zero || b_zero) && ar != br {
            let (val, zero_arm, inv) = if b_zero { (a_val, b_val, false) } else { (b_val, a_val, true) };
            let (lhs, rhs, imm) = match (cc, inv) {
                (FloatCC::Eq, false) | (FloatCC::Ne, true) => (x, y, 0),
                (FloatCC::Lt, false) => (x, y, 1),
                (FloatCC::Le, false) => (x, y, 2),
                (FloatCC::Uno, false) | (FloatCC::Ord, true) => (x, y, 3),
                (FloatCC::Ne, false) | (FloatCC::Eq, true) => (x, y, 4),
                (FloatCC::Lt, true) => (x, y, 5),
                (FloatCC::Le, true) => (x, y, 6),
                (FloatCC::Ord, false) | (FloatCC::Uno, true) => (x, y, 7),
                (FloatCC::Gt, false) => (y, x, 1),
                (FloatCC::Ge, false) => (y, x, 2),
                (FloatCC::Gt, true) => (y, x, 5),
                (FloatCC::Ge, true) => (y, x, 6),
            };
            self.fuse(cmp_i);
            // The zero arm is not read; the comparison's operands stay live
            // for the CMP below, and `val` is read by the AND.
            self.consume(zero_arm);
            let rl = self.reg(lhs);
            let rr = self.reg(rhs);
            let rv = self.reg(val);
            let mask = self.new_vec();
            if wide {
                self.emit(MInst::VexAluImm256 { op: cmp_op, rd: mask, rn: rl, rm: rr, imm });
                self.emit(MInst::VexAlu256 { op: sse::ANDPS, rd, rn: mask, rm: rv });
            } else {
                self.emit(MInst::VAluImm { op: cmp_op, rd: mask, rn: rl, rm: rr, imm });
                self.emit(MInst::VAlu { op: sse::ANDPS, comm: true, rd, rn: mask, rm: rv });
            }
            return true;
        }

        false
    }

    fn lower_vselect256(&mut self, inst: Inst, args: [Value; 3], rd: Reg) {
        let [m_val, a_val, b_val] = args;
        if self.c.avx2 {
            // 1. Fuse `vselect(vicmp(..), a, b)` into `vpabs*`, `vpmin*`/`vpmax*`, or `vpblendvb`.
            if let Some(cmp_i) = self.fusable(m_val, inst)
                && let InstData::VIcmp { cc, shape, args: [x, y] } = *self.f.inst(cmp_i)
                && shape.bits() == 256
            {
                let (ar, br) = (self.f.resolve(a_val), self.f.resolve(b_val));
                let (xr, yr) = (self.f.resolve(x), self.f.resolve(y));
                // vpabsb/w/d: select(v < 0, -v, v) or select(0 > v, -v, v)
                if matches!(shape, VecShape::I8x32 | VecShape::I16x16 | VecShape::I32x8) {
                    let sign_pair = match cc {
                        IntCC::Slt if self.splat_const_256(y, shape) == Some(0) => Some((x, y)),
                        IntCC::Sgt if self.splat_const_256(x, shape) == Some(0) => Some((y, x)),
                        _ => None,
                    };
                    if let Some((v, z)) = sign_pair
                        && self.f.resolve(v) == br
                        && let Some(neg_i) = self.fusable(a_val, inst)
                        && let InstData::VUnary { op: UnaryOp::Ineg, shape: ns, arg: nv } = *self.f.inst(neg_i)
                        && ns == shape
                        && self.f.resolve(nv) == br
                    {
                        self.fuse(cmp_i);
                        self.fuse(neg_i);
                        self.consume(z);
                        self.consume(v);
                        self.consume(nv);
                        let rn = self.reg(b_val);
                        let op = match shape {
                            VecShape::I8x32 => sse::PABSB,
                            VecShape::I16x16 => sse::PABSW,
                            _ => sse::PABSD,
                        };
                        self.emit(MInst::VexUn256 { op, rd, rn });
                        return;
                    }
                }
                // vpmin*/vpmax*: select(x < y, x, y) etc. on i8x32 / i16x16 / i32x8
                if matches!(shape, VecShape::I8x32 | VecShape::I16x16 | VecShape::I32x8) {
                    let matched = if (ar, br) == (xr, yr) {
                        Some(false)
                    } else if (ar, br) == (yr, xr) {
                        Some(true)
                    } else {
                        None
                    };
                    if let Some(swapped) = matched {
                        let s = size_of(shape) as usize;
                        let op = match (cc, swapped) {
                            (IntCC::Slt | IntCC::Sle, false) | (IntCC::Sgt | IntCC::Sge, true) => {
                                Some([sse::PMINSB, sse::PMINSW, sse::PMINSD][s])
                            }
                            (IntCC::Sgt | IntCC::Sge, false) | (IntCC::Slt | IntCC::Sle, true) => {
                                Some([sse::PMAXSB, sse::PMAXSW, sse::PMAXSD][s])
                            }
                            (IntCC::Ult | IntCC::Ule, false) | (IntCC::Ugt | IntCC::Uge, true) => {
                                Some([sse::PMINUB, sse::PMINUW, sse::PMINUD][s])
                            }
                            (IntCC::Ugt | IntCC::Uge, false) | (IntCC::Ult | IntCC::Ule, true) => {
                                Some([sse::PMAXUB, sse::PMAXUW, sse::PMAXUD][s])
                            }
                            _ => None,
                        };
                        if let Some(op) = op {
                            self.fuse(cmp_i);
                            self.consume(x);
                            self.consume(y);
                            let rn = self.reg(a_val);
                            let rm = self.reg(b_val);
                            self.emit(MInst::VexAlu256 { op, rd, rn, rm });
                            return;
                        }
                    }
                }
                // _mm256_blendv_epi8: select(mask <s 0, b, a) -> vpblendvb rd, a, b, mask
                if shape == VecShape::I8x32 {
                    let sign_pair = match cc {
                        IntCC::Slt if self.splat_const_256(y, VecShape::I8x32) == Some(0) => Some((x, y)),
                        IntCC::Sgt if self.splat_const_256(x, VecShape::I8x32) == Some(0) => Some((y, x)),
                        _ => None,
                    };
                    if let Some((mask_src, z)) = sign_pair {
                        self.fuse(cmp_i);
                        self.consume(z);
                        let mask = self.reg(mask_src);
                        let a = self.reg(a_val);
                        let b = self.reg(b_val);
                        self.emit(MInst::VexBlendv256 { op: sse::VPBLENDVB, rd, rn: b, rm: a, mask });
                        return;
                    }
                }
            }
            // Any VIcmp produces all-0s/all-1s per lane, so byte bit 7 equals every bit.
            if matches!(self.f.value_inst_data(self.f.resolve(m_val)), Some(InstData::VIcmp { .. })) {
                let m = self.reg(m_val);
                let a = self.reg(a_val);
                let b = self.reg(b_val);
                self.emit(MInst::VexBlendv256 { op: sse::VPBLENDVB, rd, rn: b, rm: a, mask: m });
                return;
            }
        }
        let m = self.reg(m_val);
        let a = self.reg(a_val);
        let b = self.reg(b_val);
        if self.c.features.avx512f && self.c.features.avx512vl && !crate::no_v512() {
            self.emit(MInst::EvexTern { op: &evex::VPTERNLOGQ, ll: VecLen::L256, rd, ra: m, rb: a, rc: b, imm: 0xCA });
            return;
        }
        let (t1, t2) = (self.new_vec(), self.new_vec());
        let (and_op, andn_op, or_op) = if self.c.avx2 {
            (sse::PAND, sse::PANDN, sse::POR)
        } else {
            (sse::ANDPS, sse::ANDNPS, sse::ORPS)
        };
        self.emit(MInst::VexAlu256 { op: and_op, rd: t1, rn: a, rm: m });
        self.emit(MInst::VexAlu256 { op: andn_op, rd: t2, rn: m, rm: b });
        self.emit(MInst::VexAlu256 { op: or_op, rd, rn: t1, rm: t2 });
    }

    fn lower_vbinary256(
        &mut self,
        inst: Inst,
        op: BinaryOp,
        shape: VecShape,
        args: [Value; 2],
        rd: Reg,
    ) -> R<()> {
        if self.try_lower_duplicated_u16_shift_256(inst, op, shape, args, rd) {
            return Ok(());
        }
        // Unsigned saturating `i8`/`i16` add and subtract: `vpaddus*` / `vpsubus*`.
        if let Some((o, lhs, rhs, dup)) = self.sat_add_sub_u(inst, op, shape, args) {
            let rn = self.reg(lhs);
            let rm = self.reg(rhs);
            self.consume(dup);
            self.emit(MInst::VexAlu256 { op: o, rd, rn, rm });
            return Ok(());
        }
        // vpandn / vandnps: (~a) & b or a & (~b).
        if op == BinaryOp::Band {
            if let Some(a) = self.fuse_bnot_256(args[0], shape, inst) {
                let rn = self.reg(a);
                let rm = self.reg(args[1]);
                let o = if self.c.avx2 { sse::PANDN } else { sse::ANDNPS };
                self.emit(MInst::VexAlu256 { op: o, rd, rn, rm });
                return Ok(());
            }
            if let Some(b) = self.fuse_bnot_256(args[1], shape, inst) {
                let rn = self.reg(b);
                let rm = self.reg(args[0]);
                let o = if self.c.avx2 { sse::PANDN } else { sse::ANDNPS };
                self.emit(MInst::VexAlu256 { op: o, rd, rn, rm });
                return Ok(());
            }
        }
        if self.c.avx2 {
            if op == BinaryOp::Swizzle && shape == VecShape::I8x32 {
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                if self.swizzle_idx_lt16(args[1], shape) {
                    self.emit(MInst::VexAlu256 { op: sse::PSHUFB, rd, rn, rm });
                } else {
                    self.swizzle_bytes(rd, rn, rm, true);
                }
                return Ok(());
            }
            if op == BinaryOp::Band && shape == VecShape::I8x32 && self.try_fuse_byte_ushr_band(inst, shape, args, rd, true) {
                return Ok(());
            }
            // 64-bit multiplies whose lanes fit in u32 or i32 -> vpmuludq / vpmuldq.
            if op == BinaryOp::Imul && shape == VecShape::I64x4 && let Some(mul) = self.widening_mul(args) {
                let rn = self.low_dwords_reg(args[0], inst);
                let rm = self.low_dwords_reg(args[1], inst);
                self.emit(MInst::VexAlu256 { op: mul, rd, rn, rm });
                return Ok(());
            }
            if op == BinaryOp::Imul && shape == VecShape::I64x4 {
                self.lower_mul64(args, rd, true);
                return Ok(());
            }
        }
        if matches!(op, BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr | BinaryOp::Rotl | BinaryOp::Rotr)
            && self.try_lower_vshift_rotate_256(inst, op, shape, args, rd)
        {
            return Ok(());
        }
        if let Some(o) = self.native_vbinary256(op, shape) {
            if matches!(o, sse::PMULLW | sse::PMULLD) && self.try_signed_byte_product(inst, args, o, rd) {
                return Ok(());
            }
            let comm = match op {
                BinaryOp::Band
                | BinaryOp::Bor
                | BinaryOp::Bxor
                | BinaryOp::Iadd
                | BinaryOp::Imul
                | BinaryOp::Smin
                | BinaryOp::Smax
                | BinaryOp::Umin
                | BinaryOp::Umax
                | BinaryOp::FaddFast
                | BinaryOp::FmulFast => true,
                BinaryOp::Fadd | BinaryOp::Fmul => {
                    self.decls.commute_float_nans
                        || self.is_known_non_nan_vec(args[0], shape)
                        || self.is_known_non_nan_vec(args[1], shape)
                }
                _ => false,
            };
            if let Some(mem) = self.mem_operand(args[1], inst, Type::V256) {
                let rn = self.reg(args[0]);
                self.emit(MInst::VexAluMem256 { op: o, rd, rn, mem });
                return Ok(());
            }
            if comm && let Some(mem) = self.mem_operand(args[0], inst, Type::V256) {
                let rn = self.reg(args[1]);
                self.emit(MInst::VexAluMem256 { op: o, rd, rn, mem });
                return Ok(());
            }
        }
        let rn = self.reg(args[0]);
        let rm = self.reg(args[1]);
        self.vbinary256(op, shape, rd, rn, rm)
    }

    /// Recognize the vectorizer's exact low-dword sign-extension idiom.
    /// A zero-extending shuffle feeds `(zext(x) ^ sign) - sign`.
    fn dword_sign_extension(&self, sub: Inst) -> Option<(Inst, Inst, Value, [Value; 3])> {
        let InstData::VBinary { op: BinaryOp::Isub, shape: VecShape::I64x2, args: [flipped, sign] } = *self.f.inst(sub)
        else { return None };
        if self.splat_const(sign, VecShape::I64x2) != Some(0x8000_0000) {
            return None;
        }
        let xor = self.fusable(flipped, sub)?;
        let InstData::VBinary { op: BinaryOp::Bxor, shape: VecShape::I64x2, args: [a, b] } = *self.f.inst(xor)
        else { return None };
        let (wide, mask) = if self.splat_const(b, VecShape::I64x2) == Some(0x8000_0000) {
            (a, b)
        } else if self.splat_const(a, VecShape::I64x2) == Some(0x8000_0000) {
            (b, a)
        } else {
            return None;
        };
        let shuffle = self.fusable(wide, xor)?;
        let InstData::Shuffle { args: [src, zero], idx } = *self.f.inst(shuffle) else { return None };
        if Self::zext_shuffle_kind(idx, 0) != Some((4, 8)) || self.zero_vector(zero) != Some(Type::V128) {
            return None;
        }
        Some((xor, shuffle, src, [sign, mask, zero]))
    }

    /// A dword comparison mask contains only zero or all-ones lanes. Duplicating
    /// each low dword therefore sign-extends it to a qword without integer arithmetic.
    fn try_widen_dword_mask(&mut self, inst: Inst, rd: Reg) -> bool {
        let Some((xor, shuffle, src, constants)) = self.dword_sign_extension(inst) else { return false };
        if !matches!(self.f.value_inst_data(self.f.resolve(src)), Some(InstData::VIcmp { shape: VecShape::I32x4, .. })) {
            return false;
        }
        self.fuse(xor);
        self.fuse(shuffle);
        for c in constants { self.consume(c); }
        let rn = self.reg(src);
        self.emit(MInst::VUnImm { op: sse::PSHUFD, rd, rn, imm: 0x50 });
        true
    }

    /// If sign extension's sole consumer converts to f64, SSE2 converts the
    /// original signed dwords exactly, with no qword lanes or scalar spills.
    fn try_signed_dword_to_double(&mut self, inst: Inst, arg: Value, rd: Reg) -> bool {
        let Some(sub) = self.fusable(arg, inst) else { return false };
        let Some((xor, shuffle, src, constants)) = self.dword_sign_extension(sub) else { return false };
        self.fuse(sub);
        self.fuse(xor);
        self.fuse(shuffle);
        for c in constants { self.consume(c); }
        // The instruction reads exactly eight bytes. Only fold a load of
        // that same width whose value can be moved to this instruction.
        if let Some(insert) = self.fusable(src, inst)
            && let InstData::InsertLane { shape: VecShape::I64x2, lane: 0, args: [base, val] } = *self.f.inst(insert)
            && let Some(mem) = self.mem_operand(val, inst, Type::I64)
        {
            self.fuse(insert);
            self.consume(base);
            self.emit(MInst::VUnMem { op: sse::CVTDQ2PD, rd, mem });
            return true;
        }
        let rn = self.reg(src);
        self.emit(MInst::VUn { op: sse::CVTDQ2PD, rd, rn });
        true
    }

    fn evex_unary(&mut self, op: &'static EvexOp, ll: VecLen, rd: Reg, rn: Reg) -> bool {
        if !op.enabled(ll, &self.c.features) || crate::no_v512() {
            return false;
        }
        self.emit(MInst::Evex { op, ll, rd, rn, rm: rn, imm: 0 });
        true
    }

    /// Packed IEEE-754 round-half-away-from-zero (`trunc(x + copysign(0.5 - 1ulp, x))`),
    /// matching scalar `MInst::FRoundAway` bit-for-bit across all lanes.
    fn vround_away(&mut self, shape: VecShape, rd: Reg, rn: Reg) {
        let wide = shape.bits() == 256;
        let f32s = shape.lane_bits() == 32;
        let sign_bit = 1u64 << (shape.lane_bits() - 1);
        let almost_half = if f32s { 0x3EFF_FFFFu64 } else { 0x3FDF_FFFF_FFFF_FFFFu64 };
        let (add, round) = if f32s { (sse::ADDPS, sse::ROUNDPS) } else { (sse::ADDPD, sse::ROUNDPD) };
        let (sign, delta, sum) = (self.new_vec(), self.new_vec(), self.new_vec());
        if wide {
            let sm = self.vconst256(Self::lane_splat256(shape, sign_bit));
            let ah = self.vconst256(Self::lane_splat256(shape, almost_half));
            self.emit(MInst::VexAlu256 { op: sse::ANDPS, rd: sign, rn, rm: sm });
            self.emit(MInst::VexAlu256 { op: sse::ORPS, rd: delta, rn: ah, rm: sign });
            self.emit(MInst::VexAlu256 { op: add, rd: sum, rn, rm: delta });
            self.emit(MInst::VexUnImm256 { op: round, rd, rn: sum, imm: 11 });
        } else {
            let sm = self.vconst(Self::lane_splat(shape, sign_bit));
            let ah = self.vconst(Self::lane_splat(shape, almost_half));
            self.emit(MInst::VAlu { op: sse::ANDPS, comm: true, rd: sign, rn, rm: sm });
            self.emit(MInst::VAlu { op: sse::ORPS, comm: true, rd: delta, rn: ah, rm: sign });
            self.emit(MInst::VAlu { op: add, comm: true, rd: sum, rn, rm: delta });
            self.emit(MInst::VUnImm { op: round, rd, rn: sum, imm: 11 });
        }
    }

    /// Packed saturating float-to-integer conversion with exact Rust `as`
    /// semantics (truncating toward zero, clamping to `[MIN, MAX]`, `NaN -> 0`).
    fn vfto_int_sat(&mut self, signed: bool, shape: VecShape, rd: Reg, rn: Reg) -> R<()> {
        let wide = shape.bits() == 256;
        let ll = if wide { VecLen::L256 } else { VecLen::L128 };
        if shape.lane_bits() == 32 {
            if !signed && evex::VCVTTPS2UDQ.enabled(ll, &self.c.features) && !crate::no_v512() {
                // `vmaxps(x, +0.0)` returns `+0.0` for NaNs and negatives, then
                // `vcvttps2udq` truncates in-range values and returns `u32::MAX`
                // on `>= 2^32` (including `+inf`).
                let zero = if wide { self.vconst256([0; 4]) } else { self.vconst([0; 2]) };
                let clamped = self.new_vec();
                self.emit(MInst::Evex { op: &evex::VMAXPS, ll, rd: clamped, rn, rm: zero, imm: 0 });
                self.emit(MInst::Evex { op: &evex::VCVTTPS2UDQ, ll, rd, rn: clamped, rm: clamped, imm: 0 });
                return Ok(());
            }
            const F32_2P31: u64 = 2147483648.0f32.to_bits() as u64;
            const F32_2P32: u64 = 4294967296.0f32.to_bits() as u64;
            if signed {
                // `cvttps2dq` yields `0x8000_0000` (`i32::MIN`) for NaN,
                // `<= -2^31`, and `>= 2^31`. Masking out NaN (`& ord(x, x)`)
                // yields 0; XORing `-1` for `x >= 2^31` flips `0x8000_0000`
                // to `0x7fff_ffff` (`i32::MAX`).
                let (raw, non_nan, pos_ovf, clean) = (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
                if wide {
                    let lim = self.vconst256(Self::lane_splat256(shape, F32_2P31));
                    let (and_op, xor_op) = if self.c.avx2 { (sse::PAND, sse::PXOR) } else { (sse::ANDPS, sse::XORPS) };
                    self.emit(MInst::VexUn256 { op: sse::CVTTPS2DQ, rd: raw, rn });
                    self.emit(MInst::VexAluImm256 { op: sse::CMPPS, rd: non_nan, rn, rm: rn, imm: 7 });
                    self.emit(MInst::VexAluImm256 { op: sse::CMPPS, rd: pos_ovf, rn: lim, rm: rn, imm: 2 });
                    self.emit(MInst::VexAlu256 { op: and_op, rd: clean, rn: raw, rm: non_nan });
                    self.emit(MInst::VexAlu256 { op: xor_op, rd, rn: clean, rm: pos_ovf });
                } else {
                    let lim = self.vconst(Self::lane_splat(shape, F32_2P31));
                    self.emit(MInst::VUn { op: sse::CVTTPS2DQ, rd: raw, rn });
                    self.emit(MInst::VAluImm { op: sse::CMPPS, rd: non_nan, rn, rm: rn, imm: 7 });
                    self.emit(MInst::VAluImm { op: sse::CMPPS, rd: pos_ovf, rn: lim, rm: rn, imm: 2 });
                    self.emit(MInst::VAlu { op: sse::PAND, comm: true, rd: clean, rn: raw, rm: non_nan });
                    self.emit(MInst::VAlu { op: sse::PXOR, comm: true, rd, rn: clean, rm: pos_ovf });
                }
            } else {
                // Clamp NaN and negatives to `+0.0` (`maxps(x, +0.0)` returns
                // the second operand on NaN or `<= 0`). For `x0 in [2^31, 2^32)`,
                // `x0 - 2^31` is exact (Sterbenz) and converts cleanly with
                // `cvttps2dq`, then sets bit 31. `x0 >= 2^32` ORs in `-1` (`u32::MAX`).
                let (x0, ovf, hi, sub_amt, adj, raw, hi_bit, with_hi) = (
                    self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec(),
                    self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec(),
                );
                if wide {
                    let zero = self.vconst256([0; 4]);
                    let lim31 = self.vconst256(Self::lane_splat256(shape, F32_2P31));
                    let lim32 = self.vconst256(Self::lane_splat256(shape, F32_2P32));
                    let (and_op, or_op) = if self.c.avx2 { (sse::PAND, sse::POR) } else { (sse::ANDPS, sse::ORPS) };
                    self.emit(MInst::VexAlu256 { op: sse::MAXPS, rd: x0, rn, rm: zero });
                    self.emit(MInst::VexAluImm256 { op: sse::CMPPS, rd: ovf, rn: lim32, rm: x0, imm: 2 });
                    self.emit(MInst::VexAluImm256 { op: sse::CMPPS, rd: hi, rn: lim31, rm: x0, imm: 2 });
                    self.emit(MInst::VexAlu256 { op: sse::ANDPS, rd: sub_amt, rn: hi, rm: lim31 });
                    self.emit(MInst::VexAlu256 { op: sse::SUBPS, rd: adj, rn: x0, rm: sub_amt });
                    self.emit(MInst::VexUn256 { op: sse::CVTTPS2DQ, rd: raw, rn: adj });
                    if self.c.avx2 {
                        self.emit(MInst::VexShiftImm256 { op: sse::PSHIFTD, ext: 6, rd: hi_bit, rn: hi, amt: 31 });
                    } else {
                        let sign = self.vconst256(Self::lane_splat256(shape, 0x8000_0000));
                        self.emit(MInst::VexAlu256 { op: and_op, rd: hi_bit, rn: hi, rm: sign });
                    }
                    self.emit(MInst::VexAlu256 { op: or_op, rd: with_hi, rn: raw, rm: hi_bit });
                    self.emit(MInst::VexAlu256 { op: or_op, rd, rn: with_hi, rm: ovf });
                } else {
                    let zero = self.vconst([0; 2]);
                    let lim31 = self.vconst(Self::lane_splat(shape, F32_2P31));
                    let lim32 = self.vconst(Self::lane_splat(shape, F32_2P32));
                    self.emit(MInst::VAlu { op: sse::MAXPS, comm: false, rd: x0, rn, rm: zero });
                    self.emit(MInst::VAluImm { op: sse::CMPPS, rd: ovf, rn: lim32, rm: x0, imm: 2 });
                    self.emit(MInst::VAluImm { op: sse::CMPPS, rd: hi, rn: lim31, rm: x0, imm: 2 });
                    self.emit(MInst::VAlu { op: sse::ANDPS, comm: true, rd: sub_amt, rn: hi, rm: lim31 });
                    self.emit(MInst::VAlu { op: sse::SUBPS, comm: false, rd: adj, rn: x0, rm: sub_amt });
                    self.emit(MInst::VUn { op: sse::CVTTPS2DQ, rd: raw, rn: adj });
                    self.emit(MInst::VShiftImm { op: sse::PSHIFTD, ext: 6, rd: hi_bit, rn: hi, amt: 31 });
                    self.emit(MInst::VAlu { op: sse::POR, comm: true, rd: with_hi, rn: raw, rm: hi_bit });
                    self.emit(MInst::VAlu { op: sse::POR, comm: true, rd, rn: with_hi, rm: ovf });
                }
            }
            return Ok(());
        }
        // 64-bit lanes: `f64 -> i64`/`u64`.
        let evex_cvt = if signed { &evex::VCVTTPD2QQ } else { &evex::VCVTTPD2UQQ };
        if evex_cvt.enabled(ll, &self.c.features) && !crate::no_v512() {
            if signed {
                const F64_2P63: u64 = 9223372036854775808.0f64.to_bits();
                let fshape = shape.as_float().unwrap();
                let (raw, non_nan, pos_ovf) = (self.new_vec(), self.new_vec(), self.new_vec());
                self.emit(MInst::Evex { op: evex_cvt, ll, rd: raw, rn, rm: rn, imm: 0 });
                let lim = if wide { self.vconst256([F64_2P63; 4]) } else { self.vconst([F64_2P63; 2]) };
                if wide {
                    self.vfcmp256(FloatCC::Ord, fshape, non_nan, rn, rn);
                    self.vfcmp256(FloatCC::Ge, fshape, pos_ovf, rn, lim);
                } else {
                    self.vfcmp128(FloatCC::Ord, fshape, non_nan, rn, rn);
                    self.vfcmp128(FloatCC::Ge, fshape, pos_ovf, rn, lim);
                }
                // `(raw & non_nan) ^ pos_ovf` = truth table `0x6A`.
                self.emit(MInst::EvexTern { op: &evex::VPTERNLOGQ, ll, rd, ra: raw, rb: non_nan, rc: pos_ovf, imm: 0x6A });
            } else {
                let zero = if wide { self.vconst256([0; 4]) } else { self.vconst([0; 2]) };
                let clamped = self.new_vec();
                self.emit(MInst::Evex { op: &evex::VMAXPD, ll, rd: clamped, rn, rm: zero, imm: 0 });
                self.emit(MInst::Evex { op: evex_cvt, ll, rd, rn: clamped, rm: clamped, imm: 0 });
            }
            return Ok(());
        }
        if wide {
            let hi = self.new_vec();
            self.emit(MInst::VHalfHi { rd: hi, rn });
            let (r_lo, r_hi) = (self.new_vec(), self.new_vec());
            self.vfto_int_sat(signed, shape.half(), r_lo, rn)?;
            self.vfto_int_sat(signed, shape.half(), r_hi, hi)?;
            self.emit(MInst::VConcat { rd, lo: r_lo, hi: r_hi });
            return Ok(());
        }
        // Without AVX-512DQ+VL: convert both f64 lanes in registers (no stack spills).
        let op = if signed { UnaryOp::FToSSat } else { UnaryOp::FToUSat };
        let (x0, x1, r0, r1, v0) = (self.new_float(), self.new_float(), self.new_int(), self.new_int(), self.new_vec());
        self.extract_lane(VecShape::F64x2, 0, x0, rn);
        self.extract_lane(VecShape::F64x2, 1, x1, rn);
        self.unary_rr(op, Type::F64, Type::I64, r0, x0)?;
        self.unary_rr(op, Type::F64, Type::I64, r1, x1)?;
        self.emit(MInst::GprToXmm { sz: Sz::Q, rd: v0, rn: r0 });
        self.emit(MInst::VInsr { size: 3, rd, rn: v0, rm: r1, lane: 1 });
        Ok(())
    }

    /// Byte-wise bit reversal via SSSE3 `pshufb` nibble lookup tables.
    fn bitrev_bytes128(&mut self, rd: Reg, rn: Reg) {
        const REV_HI_0: u64 = u64::from_le_bytes([0x00, 0x08, 0x04, 0x0C, 0x02, 0x0A, 0x06, 0x0E]);
        const REV_HI_1: u64 = u64::from_le_bytes([0x01, 0x09, 0x05, 0x0D, 0x03, 0x0B, 0x07, 0x0F]);
        const REV_LO_0: u64 = u64::from_le_bytes([0x00, 0x80, 0x40, 0xC0, 0x20, 0xA0, 0x60, 0xE0]);
        const REV_LO_1: u64 = u64::from_le_bytes([0x10, 0x90, 0x50, 0xD0, 0x30, 0xB0, 0x70, 0xF0]);
        let mask = self.vconst([0x0f0f_0f0f_0f0f_0f0f; 2]);
        let lut_lo = self.vconst([REV_LO_0, REV_LO_1]);
        let lut_hi = self.vconst([REV_HI_0, REV_HI_1]);
        let (lo, shr, hi, r_lo, r_hi) = (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
        self.emit(MInst::VAlu { op: sse::PAND, comm: true, rd: lo, rn, rm: mask });
        self.emit(MInst::VShiftImm { op: sse::PSHIFTW, ext: 2, rd: shr, rn, amt: 4 });
        self.emit(MInst::VAlu { op: sse::PAND, comm: true, rd: hi, rn: shr, rm: mask });
        self.emit(MInst::VAlu { op: sse::PSHUFB, comm: false, rd: r_lo, rn: lut_lo, rm: lo });
        self.emit(MInst::VAlu { op: sse::PSHUFB, comm: false, rd: r_hi, rn: lut_hi, rm: hi });
        self.emit(MInst::VAlu { op: sse::POR, comm: true, rd, rn: r_lo, rm: r_hi });
    }

    /// Byte-wise leading-zero count via SSSE3/AVX2 `pshufb` nibble LUTs and `pminub`:
    /// `hi_clz = lut_hi[x >> 4]` (`8` for 0, `0..=3` for 1..=15),
    /// `lo_clz = lut_lo[x & 0xf]` (`4..=8`), so `min(hi_clz, lo_clz) == clz8(x)`.
    fn clz_bytes(&mut self, rd: Reg, rn: Reg, wide: bool) {
        const HI_0: u64 = u64::from_le_bytes([8, 3, 2, 2, 1, 1, 1, 1]);
        const HI_1: u64 = 0;
        const LO_0: u64 = u64::from_le_bytes([8, 7, 6, 6, 5, 5, 5, 5]);
        const LO_1: u64 = u64::from_le_bytes([4, 4, 4, 4, 4, 4, 4, 4]);
        let (lo, shr, hi, c_lo, c_hi) = (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
        if wide {
            let mask = self.vconst256([0x0f0f_0f0f_0f0f_0f0f; 4]);
            let lut_hi = self.vconst256([HI_0, HI_1, HI_0, HI_1]);
            let lut_lo = self.vconst256([LO_0, LO_1, LO_0, LO_1]);
            self.emit(MInst::VexAlu256 { op: sse::PAND, rd: lo, rn, rm: mask });
            self.emit(MInst::VexShiftImm256 { op: sse::PSHIFTW, ext: 2, rd: shr, rn, amt: 4 });
            self.emit(MInst::VexAlu256 { op: sse::PAND, rd: hi, rn: shr, rm: mask });
            self.emit(MInst::VexAlu256 { op: sse::PSHUFB, rd: c_hi, rn: lut_hi, rm: hi });
            self.emit(MInst::VexAlu256 { op: sse::PSHUFB, rd: c_lo, rn: lut_lo, rm: lo });
            self.emit(MInst::VexAlu256 { op: sse::PMINUB, rd, rn: c_hi, rm: c_lo });
        } else {
            let mask = self.vconst([0x0f0f_0f0f_0f0f_0f0f; 2]);
            let lut_hi = self.vconst([HI_0, HI_1]);
            let lut_lo = self.vconst([LO_0, LO_1]);
            self.emit(MInst::VAlu { op: sse::PAND, comm: true, rd: lo, rn, rm: mask });
            self.emit(MInst::VShiftImm { op: sse::PSHIFTW, ext: 2, rd: shr, rn, amt: 4 });
            self.emit(MInst::VAlu { op: sse::PAND, comm: true, rd: hi, rn: shr, rm: mask });
            self.emit(MInst::VAlu { op: sse::PSHUFB, comm: false, rd: c_hi, rn: lut_hi, rm: hi });
            self.emit(MInst::VAlu { op: sse::PSHUFB, comm: false, rd: c_lo, rn: lut_lo, rm: lo });
            self.emit(MInst::VAlu { op: sse::PMINUB, comm: true, rd, rn: c_hi, rm: c_lo });
        }
    }

    /// 16-bit lane leading-zero count from byte-wise CLZ:
    /// `clz16 = hi_c + (lo_c & (hi_c == 8))`.
    fn clz_words128(&mut self, rd: Reg, rn: Reg) {
        let c8 = self.new_vec();
        self.clz_bytes(c8, rn, false);
        let m_lo = self.vconst(Self::lane_splat(VecShape::I16x8, 0x00ff));
        let c_eight = self.vconst(Self::lane_splat(VecShape::I16x8, 8));
        let (hi, lo, eq, add) = (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
        self.emit(MInst::VShiftImm { op: sse::PSHIFTW, ext: 2, rd: hi, rn: c8, amt: 8 });
        self.emit(MInst::VAlu { op: sse::PAND, comm: true, rd: lo, rn: c8, rm: m_lo });
        self.emit(MInst::VAlu { op: sse::PCMPEQW, comm: true, rd: eq, rn: hi, rm: c_eight });
        self.emit(MInst::VAlu { op: sse::PAND, comm: true, rd: add, rn: lo, rm: eq });
        self.emit(MInst::VAlu { op: sse::PADDW, comm: true, rd, rn: hi, rm: add });
    }

    /// 32-bit lane leading-zero count from 16-bit CLZ:
    /// `clz32 = hi_c + (lo_c & (hi_c == 16))`.
    fn clz_dwords128(&mut self, rd: Reg, rn: Reg) {
        let c16 = self.new_vec();
        self.clz_words128(c16, rn);
        let m_lo = self.vconst(Self::lane_splat(VecShape::I32x4, 0x0000_ffff));
        let c_sixteen = self.vconst(Self::lane_splat(VecShape::I32x4, 16));
        let (hi, lo, eq, add) = (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
        self.emit(MInst::VShiftImm { op: sse::PSHIFTD, ext: 2, rd: hi, rn: c16, amt: 16 });
        self.emit(MInst::VAlu { op: sse::PAND, comm: true, rd: lo, rn: c16, rm: m_lo });
        self.emit(MInst::VAlu { op: sse::PCMPEQD, comm: true, rd: eq, rn: hi, rm: c_sixteen });
        self.emit(MInst::VAlu { op: sse::PAND, comm: true, rd: add, rn: lo, rm: eq });
        self.emit(MInst::VAlu { op: sse::PADDD, comm: true, rd, rn: hi, rm: add });
    }

    pub(super) fn vunary(&mut self, op: UnaryOp, shape: VecShape, rd: Reg, rn: Reg) -> R<()> {
        if shape.bits() == 256 {
            let f32s = shape == VecShape::F32x8;
            match op {
                UnaryOp::Bnot => {
                    if self.c.features.avx512f && self.c.features.avx512vl && !crate::no_v512() {
                        self.emit(MInst::Evex { op: &evex::VPTERNLOGQ, ll: VecLen::L256, rd, rn, rm: rn, imm: 0x33 });
                        return Ok(());
                    }
                    let ones = self.new_vec();
                    self.emit(MInst::VConst256 { rd: ones, bits: [u64::MAX; 4] });
                    let o = if self.c.avx2 { sse::PXOR } else { sse::XORPS };
                    self.emit(MInst::VexAlu256 { op: o, rd, rn, rm: ones });
                    return Ok(());
                }
                UnaryOp::Popcnt if self.c.avx2 && shape == VecShape::I8x32 => {
                    self.popcnt_bytes(rd, rn, true);
                    return Ok(());
                }
                UnaryOp::Ineg if self.c.avx2 && !shape.is_float() => {
                    let z = self.vconst256([0; 4]);
                    let sub = [sse::PSUBB, sse::PSUBW, sse::PSUBD, sse::PSUBQ][size_of(shape) as usize];
                    self.emit(MInst::VexAlu256 { op: sub, rd, rn: z, rm: rn });
                    return Ok(());
                }
                UnaryOp::Fneg | UnaryOp::Fabs => {
                    let sign = 1u64 << (shape.lane_bits() - 1);
                    if self.c.features.avx512f && self.c.features.avx512vl && !crate::no_v512() {
                        let (mask, o): (u64, &'static EvexOp) = match (op == UnaryOp::Fneg, f32s) {
                            (true, true) => (sign, &evex::VPXORD),
                            (true, false) => (sign, &evex::VPXORQ),
                            (false, true) => (!sign & 0xffff_ffff, &evex::VPANDD),
                            (false, false) => (!sign, &evex::VPANDQ),
                        };
                        self.emit(MInst::EvexPoolBcst { op: o, ll: VecLen::L256, rd, rn, bits: mask });
                        return Ok(());
                    }
                    let (mask, o) = if op == UnaryOp::Fneg { (sign, sse::XORPS) } else { (!sign, sse::ANDPS) };
                    let [w0, w1] = Self::lane_splat(shape.half(), mask);
                    let c = self.new_vec();
                    self.emit(MInst::VConst256 { rd: c, bits: [w0, w1, w0, w1] });
                    self.emit(MInst::VexAlu256 { op: o, rd, rn, rm: c });
                    return Ok(());
                }
                UnaryOp::Sqrt => {
                    let o = if f32s { sse::SQRTPS } else { sse::SQRTPD };
                    self.emit(MInst::VexUn256 { op: o, rd, rn });
                    return Ok(());
                }
                UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::FTrunc | UnaryOp::Nearest => {
                    let imm = match op {
                        UnaryOp::Floor => 9,
                        UnaryOp::Ceil => 10,
                        UnaryOp::FTrunc => 11,
                        _ => 8,
                    };
                    let o = if f32s { sse::ROUNDPS } else { sse::ROUNDPD };
                    self.emit(MInst::VexUnImm256 { op: o, rd, rn, imm });
                    return Ok(());
                }
                UnaryOp::Round => {
                    self.vround_away(shape, rd, rn);
                    return Ok(());
                }
                UnaryOp::SToF if f32s => {
                    self.emit(MInst::VexUn256 { op: sse::CVTDQ2PS, rd, rn });
                    return Ok(());
                }
                UnaryOp::UToF if f32s => {
                    if self.evex_unary(&evex::VCVTUDQ2PS, VecLen::L256, rd, rn) {
                        return Ok(());
                    }
                    if self.c.avx2 {
                        // Exact IEEE-754 u32 -> f32 with a single rounding step:
                        // lo = u & 0xFFFF (exact in f32), hi = (u >> 16) (exact in f32),
                        // hi * 65536.0 (exact power-of-2 scale), then one vaddps rounds lo + hi*2^16.
                        let mask = self.vconst256(Self::lane_splat256(VecShape::I32x8, 0xffff));
                        let scale = self.vconst256(Self::lane_splat256(VecShape::F32x8, 65536.0f32.to_bits() as u64));
                        let (lo, hi, lo_f, hi_f, hi_s) = (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
                        self.emit(MInst::VexAlu256 { op: sse::PAND, rd: lo, rn, rm: mask });
                        self.emit(MInst::VexShiftImm256 { op: sse::PSHIFTD, ext: 2, rd: hi, rn, amt: 16 });
                        self.emit(MInst::VexUn256 { op: sse::CVTDQ2PS, rd: lo_f, rn: lo });
                        self.emit(MInst::VexUn256 { op: sse::CVTDQ2PS, rd: hi_f, rn: hi });
                        self.emit(MInst::VexAlu256 { op: sse::MULPS, rd: hi_s, rn: hi_f, rm: scale });
                        self.emit(MInst::VexAlu256 { op: sse::ADDPS, rd, rn: lo_f, rm: hi_s });
                        return Ok(());
                    }
                }
                UnaryOp::SToF | UnaryOp::UToF if shape == VecShape::F64x4 => {
                    let o = if op == UnaryOp::SToF { &evex::VCVTQQ2PD } else { &evex::VCVTUQQ2PD };
                    if self.evex_unary(o, VecLen::L256, rd, rn) {
                        return Ok(());
                    }
                    if op == UnaryOp::UToF && self.c.avx2 {
                        self.utof_qwords(true, rd, rn);
                        return Ok(());
                    }
                }
                UnaryOp::FToSSat | UnaryOp::FToUSat => {
                    return self.vfto_int_sat(op == UnaryOp::FToSSat, shape, rd, rn);
                }
                UnaryOp::Popcnt if shape == VecShape::I8x32 && self.c.avx2 => {
                    self.popcnt_bytes(rd, rn, true);
                    return Ok(());
                }
                UnaryOp::Popcnt if matches!(shape, VecShape::I32x8 | VecShape::I64x4) => {
                    let o = if shape == VecShape::I32x8 { &evex::VPOPCNTD } else { &evex::VPOPCNTQ };
                    if self.evex_unary(o, VecLen::L256, rd, rn) {
                        return Ok(());
                    }
                }
                UnaryOp::Clz if shape == VecShape::I8x32 && self.c.avx2 => {
                    self.clz_bytes(rd, rn, true);
                    return Ok(());
                }
                UnaryOp::Clz if matches!(shape, VecShape::I32x8 | VecShape::I64x4) => {
                    let o = if shape == VecShape::I32x8 { &evex::VPLZCNTD } else { &evex::VPLZCNTQ };
                    if self.evex_unary(o, VecLen::L256, rd, rn) {
                        return Ok(());
                    }
                }
                _ => {}
            }
            let hi = self.new_vec();
            self.emit(MInst::VHalfHi { rd: hi, rn });
            let (r_lo, r_hi) = (self.new_vec(), self.new_vec());
            self.vunary(op, shape.half(), r_lo, rn)?;
            self.vunary(op, shape.half(), r_hi, hi)?;
            self.emit(MInst::VConcat { rd, lo: r_lo, hi: r_hi });
            return Ok(());
        }
        let s = size_of(shape) as usize;
        let f32s = shape == VecShape::F32x4;
        match op {
            UnaryOp::Ineg if !shape.is_float() => {
                let z = self.vconst([0, 0]);
                let sub = [sse::PSUBB, sse::PSUBW, sse::PSUBD, sse::PSUBQ][s];
                self.emit(MInst::VAlu { op: sub, comm: false, rd, rn: z, rm: rn });
            }
            UnaryOp::Bnot => self.vnot(rd, rn),
            UnaryOp::Popcnt if shape == VecShape::I8x16 => self.popcnt_bytes(rd, rn, false),
            UnaryOp::Popcnt
                if matches!(shape, VecShape::I32x4 | VecShape::I64x2)
                    && self.evex_unary(
                        if shape == VecShape::I32x4 { &evex::VPOPCNTD } else { &evex::VPOPCNTQ },
                        VecLen::L128,
                        rd,
                        rn,
                    ) => {}
            UnaryOp::Bitrev if shape == VecShape::I8x16 => self.bitrev_bytes128(rd, rn),
            UnaryOp::Clz if shape == VecShape::I8x16 => self.clz_bytes(rd, rn, false),
            UnaryOp::Clz if shape == VecShape::I16x8 => self.clz_words128(rd, rn),
            UnaryOp::Clz if shape == VecShape::I32x4 => {
                if !self.evex_unary(&evex::VPLZCNTD, VecLen::L128, rd, rn) {
                    self.clz_dwords128(rd, rn);
                }
            }
            UnaryOp::Clz if shape == VecShape::I64x2 && self.evex_unary(&evex::VPLZCNTQ, VecLen::L128, rd, rn) => {}
            UnaryOp::Bswap if !shape.is_float() => {
                if shape == VecShape::I8x16 {
                    self.emit(MInst::VMov { rd, rn });
                } else {
                    let bits = match shape {
                        VecShape::I16x8 => [0x0607_0405_0203_0001, 0x0E0F_0C0D_0A0B_0809],
                        VecShape::I32x4 => [0x0405_0607_0001_0203, 0x0C0D_0E0F_0809_0A0B],
                        _ => [0x0001_0203_0405_0607, 0x0809_0A0B_0C0D_0E0F],
                    };
                    self.emit(MInst::VAluPoolV { op: sse::PSHUFB, rd, rn, bits, wide: false });
                }
            }
            UnaryOp::Fneg | UnaryOp::Fabs => {
                let sign = 1u64 << (shape.lane_bits() - 1);
                if self.c.features.avx512f && self.c.features.avx512vl && !crate::no_v512() {
                    let (mask, o): (u64, &'static EvexOp) = match (op == UnaryOp::Fneg, f32s) {
                        (true, true) => (sign, &evex::VPXORD),
                        (true, false) => (sign, &evex::VPXORQ),
                        (false, true) => (!sign & 0xffff_ffff, &evex::VPANDD),
                        (false, false) => (!sign, &evex::VPANDQ),
                    };
                    self.emit(MInst::EvexPoolBcst { op: o, ll: VecLen::L128, rd, rn, bits: mask });
                    return Ok(());
                }
                let (mask, o) = if op == UnaryOp::Fneg { (sign, sse::XORPS) } else { (!sign, sse::ANDPS) };
                self.emit(MInst::VAluPoolV { op: o, rd, rn, bits: Self::lane_splat(shape, mask), wide: false });
            }
            UnaryOp::Sqrt => self.emit(MInst::VUn { op: if f32s { sse::SQRTPS } else { sse::SQRTPD }, rd, rn }),
            UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::FTrunc | UnaryOp::Nearest => {
                let imm = match op {
                    UnaryOp::Floor => 9,
                    UnaryOp::Ceil => 10,
                    UnaryOp::FTrunc => 11,
                    _ => 8,
                };
                self.emit(MInst::VUnImm { op: if f32s { sse::ROUNDPS } else { sse::ROUNDPD }, rd, rn, imm });
            }
            UnaryOp::Round => self.vround_away(shape, rd, rn),
            UnaryOp::SToF if f32s => self.emit(MInst::VUn { op: sse::CVTDQ2PS, rd, rn }),
            UnaryOp::UToF if f32s => {
                if !self.evex_unary(&evex::VCVTUDQ2PS, VecLen::L128, rd, rn) {
                    // Exact IEEE-754 u32 -> f32 with a single rounding step.
                    let mask = self.vconst(Self::lane_splat(VecShape::I32x4, 0xffff));
                    let scale = self.vconst(Self::lane_splat(VecShape::F32x4, 65536.0f32.to_bits() as u64));
                    let (lo, hi, lo_f, hi_f, hi_s) = (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
                    self.emit(MInst::VAlu { op: sse::PAND, comm: true, rd: lo, rn, rm: mask });
                    self.emit(MInst::VShiftImm { op: sse::PSHIFTD, ext: 2, rd: hi, rn, amt: 16 });
                    self.emit(MInst::VUn { op: sse::CVTDQ2PS, rd: lo_f, rn: lo });
                    self.emit(MInst::VUn { op: sse::CVTDQ2PS, rd: hi_f, rn: hi });
                    self.emit(MInst::VAlu { op: sse::MULPS, comm: true, rd: hi_s, rn: hi_f, rm: scale });
                    self.emit(MInst::VAlu { op: sse::ADDPS, comm: true, rd, rn: lo_f, rm: hi_s });
                }
            }
            UnaryOp::UToF => {
                if !self.evex_unary(&evex::VCVTUQQ2PD, VecLen::L128, rd, rn) {
                    self.utof_qwords(false, rd, rn);
                }
            }
            UnaryOp::SToF => {
                if !self.evex_unary(&evex::VCVTQQ2PD, VecLen::L128, rd, rn) {
                    // Convert both i64 lanes in GPRs/XMMs without stack spills.
                    let (g0, g1, f0, f1) = (self.new_int(), self.new_int(), self.new_float(), self.new_float());
                    self.extract_lane(VecShape::I64x2, 0, g0, rn);
                    self.extract_lane(VecShape::I64x2, 1, g1, rn);
                    self.unary_rr(op, Type::I64, Type::F64, f0, g0)?;
                    self.unary_rr(op, Type::I64, Type::F64, f1, g1)?;
                    self.emit(MInst::VAlu { op: sse::MOVLHPS, comm: false, rd, rn: f0, rm: f1 });
                }
            }
            UnaryOp::FToSSat | UnaryOp::FToUSat => {
                self.vfto_int_sat(op == UnaryOp::FToSSat, shape, rd, rn)?;
            }
            _ => {
                let lt = shape.lane_ty();
                self.lanewise(shape, shape, rd, rn, None, &mut |me, r, x, _| me.unary_rr(op, lt, lt, r, x))?;
            }
        }
        Ok(())
    }

    /// Packed qword arithmetic without scalarizing or splitting YMM inputs.
    /// Do not widen narrow values to ZMM when VL is missing.
    fn qword_evex(&mut self, op: BinaryOp, shape: VecShape, rd: Reg, rn: Reg, rm: Reg) -> bool {
        let ll = match shape {
            VecShape::I64x2 => VecLen::L128,
            VecShape::I64x4 => VecLen::L256,
            _ => return false,
        };
        let op = match op {
            BinaryOp::Imul => &evex::VPMULLQ,
            BinaryOp::Smin => &evex::VPMINSQ,
            BinaryOp::Smax => &evex::VPMAXSQ,
            BinaryOp::Umin => &evex::VPMINUQ,
            BinaryOp::Umax => &evex::VPMAXUQ,
            _ => return false,
        };
        if !op.enabled(ll, &self.c.features) || crate::no_v512() {
            return false;
        }
        self.emit(MInst::Evex { op, ll, rd, rn, rm, imm: 0 });
        true
    }

    pub(super) fn try_lower_qword_minmax(&mut self, inst: Inst, op: BinaryOp, shape: VecShape, args: [Value; 2], rd: Reg) -> bool {
        let Some((op, ll)) = self.packed_qword_minmax(op, shape) else { return false };
        // The operation is commutative and EVEX r/m reads an unaligned
        // full vector, so either single-use load can supply the memory.
        for [x, y] in [args, [args[1], args[0]]] {
            if let Some(mem) = self.mem_operand(y, inst, shape.vec_type()) {
                let rn = self.reg(x);
                self.emit(MInst::EvexBinMem { op, ll, rd, rn, mem });
                return true;
            }
        }
        let (rn, rm) = (self.reg(args[0]), self.reg(args[1]));
        self.emit(MInst::Evex { op, ll, rd, rn, rm, imm: 0 });
        true
    }

    pub(super) fn packed_qword_minmax(&self, op: BinaryOp, shape: VecShape) -> Option<(&'static EvexOp, VecLen)> {
        if crate::no_v512() {
            return None;
        }
        let ll = match shape {
            VecShape::I64x2 => VecLen::L128,
            VecShape::I64x4 => VecLen::L256,
            VecShape::I64x8 => VecLen::L512,
            _ => return None,
        };
        let op = match op {
            BinaryOp::Smin => &evex::VPMINSQ,
            BinaryOp::Smax => &evex::VPMAXSQ,
            BinaryOp::Umin => &evex::VPMINUQ,
            BinaryOp::Umax => &evex::VPMAXUQ,
            _ => return None,
        };
        op.enabled(ll, &self.c.features).then_some((op, ll))
    }

    fn native_vbinary256(&self, op: BinaryOp, shape: VecShape) -> Option<SseOp> {
        let s = size_of(shape) as usize;
        let f32s = shape == VecShape::F32x8;
        match op {
            BinaryOp::Band => Some(if self.c.avx2 { sse::PAND } else { sse::ANDPS }),
            BinaryOp::Bor => Some(if self.c.avx2 { sse::POR } else { sse::ORPS }),
            BinaryOp::Bxor => Some(if self.c.avx2 { sse::PXOR } else { sse::XORPS }),
            BinaryOp::Fadd | BinaryOp::FaddFast => Some(if f32s { sse::ADDPS } else { sse::ADDPD }),
            BinaryOp::Fsub | BinaryOp::FsubFast => Some(if f32s { sse::SUBPS } else { sse::SUBPD }),
            BinaryOp::Fmul | BinaryOp::FmulFast => Some(if f32s { sse::MULPS } else { sse::MULPD }),
            BinaryOp::Fdiv => Some(if f32s { sse::DIVPS } else { sse::DIVPD }),
            BinaryOp::Iadd if self.c.avx2 => Some([sse::PADDB, sse::PADDW, sse::PADDD, sse::PADDQ][s]),
            BinaryOp::Isub if self.c.avx2 => Some([sse::PSUBB, sse::PSUBW, sse::PSUBD, sse::PSUBQ][s]),
            BinaryOp::Imul if self.c.avx2 && shape == VecShape::I16x16 => Some(sse::PMULLW),
            BinaryOp::Imul if self.c.avx2 && shape == VecShape::I32x8 => Some(sse::PMULLD),
            BinaryOp::Smin if self.c.avx2 && s < 3 => Some([sse::PMINSB, sse::PMINSW, sse::PMINSD][s]),
            BinaryOp::Smax if self.c.avx2 && s < 3 => Some([sse::PMAXSB, sse::PMAXSW, sse::PMAXSD][s]),
            BinaryOp::Umin if self.c.avx2 && s < 3 => Some([sse::PMINUB, sse::PMINUW, sse::PMINUD][s]),
            BinaryOp::Umax if self.c.avx2 && s < 3 => Some([sse::PMAXUB, sse::PMAXUW, sse::PMAXUD][s]),
            _ => None,
        }
    }

    pub(super) fn vbinary256(
        &mut self,
        op: BinaryOp,
        shape: VecShape,
        rd: Reg,
        rn: Reg,
        rm: Reg,
    ) -> R<()> {
        if self.qword_evex(op, shape, rd, rn, rm) {
            return Ok(());
        }
        let f32s = shape == VecShape::F32x8;
        if let Some(o) = self.native_vbinary256(op, shape) {
            self.emit(MInst::VexAlu256 { op: o, rd, rn, rm });
            return Ok(());
        }
        match op {
            BinaryOp::Swizzle if self.c.avx2 && shape == VecShape::I8x32 => {
                self.swizzle_bytes(rd, rn, rm, true);
                return Ok(());
            }
            BinaryOp::Imul if self.c.avx2 && shape == VecShape::I64x4 => {
                self.mul_qwords(rd, rn, rm, true);
                return Ok(());
            }
            BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax
                if self.c.avx2 && shape == VecShape::I64x4 =>
            {
                self.minmax64(op, true, rd, rn, rm);
                return Ok(());
            }
            BinaryOp::Imul if self.c.avx2 && shape == VecShape::I8x32 => {
                self.mul_bytes(rd, rn, rm, true);
                return Ok(());
            }
            BinaryOp::Fmin | BinaryOp::Fmax => {
                // Rust min/max per lane in 256-bit YMM registers (AVX1-safe: FP bitwise ops).
                let (o, cmp) = match (op == BinaryOp::Fmin, f32s) {
                    (true, true) => (sse::MINPS, sse::CMPPS),
                    (true, false) => (sse::MINPD, sse::CMPPD),
                    (false, true) => (sse::MAXPS, sse::CMPPS),
                    (false, false) => (sse::MAXPD, sse::CMPPD),
                };
                let (t1, t2, ma, mb, u, r, zero) = (
                    self.new_vec(),
                    self.new_vec(),
                    self.new_vec(),
                    self.new_vec(),
                    self.new_vec(),
                    self.new_vec(),
                    self.new_vec(),
                );
                self.emit(MInst::VexAlu256 { op: o, rd: t1, rn, rm });
                self.emit(MInst::VexAlu256 { op: o, rd: t2, rn: rm, rm: rn });
                self.emit(MInst::VexAluImm256 { op: cmp, rd: ma, rn, rm: rn, imm: 3 });
                self.emit(MInst::VexAluImm256 { op: cmp, rd: mb, rn: rm, rm, imm: 3 });
                if self.c.features.avx512f && self.c.features.avx512vl && !crate::no_v512() {
                    let comb_imm = if op == BinaryOp::Fmin { 0xF2 } else { 0xE0 };
                    self.emit(MInst::EvexTern { op: &evex::VPTERNLOGQ, ll: VecLen::L256, rd: u, ra: t1, rb: ma, rc: t2, imm: comb_imm });
                    self.emit(MInst::EvexTern { op: &evex::VPTERNLOGQ, ll: VecLen::L256, rd: r, ra: mb, rb: t2, rc: u, imm: 0xCA });
                } else {
                    let (v, s1, s2) = (self.new_vec(), self.new_vec(), self.new_vec());
                    if op == BinaryOp::Fmin {
                        self.emit(MInst::VexAlu256 { op: sse::ANDNPS, rd: v, rn: ma, rm: t2 });
                        self.emit(MInst::VexAlu256 { op: sse::ORPS, rd: u, rn: t1, rm: v });
                    } else {
                        self.emit(MInst::VexAlu256 { op: sse::ORPS, rd: v, rn: ma, rm: t2 });
                        self.emit(MInst::VexAlu256 { op: sse::ANDPS, rd: u, rn: t1, rm: v });
                    }
                    self.emit(MInst::VexAlu256 { op: sse::ANDPS, rd: s1, rn: t2, rm: mb });
                    self.emit(MInst::VexAlu256 { op: sse::ANDNPS, rd: s2, rn: mb, rm: u });
                    self.emit(MInst::VexAlu256 { op: sse::ORPS, rd: r, rn: s1, rm: s2 });
                }
                self.emit(MInst::VConst256 { rd: zero, bits: [0; 4] });
                self.emit(MInst::VexAlu256 { op: if f32s { sse::SUBPS } else { sse::SUBPD }, rd, rn: r, rm: zero });
                return Ok(());
            }
            BinaryOp::Fcopysign => {
                if self.c.features.avx512f && self.c.features.avx512vl && !crate::no_v512() {
                    let sign = 1u64 << (shape.lane_bits() - 1);
                    let o: &'static EvexOp = if f32s { &evex::VPTERNLOGD } else { &evex::VPTERNLOGQ };
                    self.emit(MInst::EvexTernPoolBcst { op: o, ll: VecLen::L256, rd, ra: rn, rb: rm, bits: sign, imm: 0xD8 });
                    return Ok(());
                }
                let [w0, w1] = Self::lane_splat(shape.half(), 1 << (shape.lane_bits() - 1));
                let (sign, s1, s2) = (self.new_vec(), self.new_vec(), self.new_vec());
                self.emit(MInst::VConst256 { rd: sign, bits: [w0, w1, w0, w1] });
                self.emit(MInst::VexAlu256 { op: sse::ANDPS, rd: s1, rn: rm, rm: sign });
                self.emit(MInst::VexAlu256 { op: sse::ANDNPS, rd: s2, rn: sign, rm: rn });
                self.emit(MInst::VexAlu256 { op: sse::ORPS, rd, rn: s1, rm: s2 });
                return Ok(());
            }
            _ => {}
        }
        let (a_hi, b_hi) = (self.new_vec(), self.new_vec());
        self.emit(MInst::VHalfHi { rd: a_hi, rn });
        self.emit(MInst::VHalfHi { rd: b_hi, rn: rm });
        let (r_lo, r_hi) = (self.new_vec(), self.new_vec());
        self.vbinary(op, shape.half(), false, r_lo, rn, rm)?;
        self.vbinary(op, shape.half(), false, r_hi, a_hi, b_hi)?;
        self.emit(MInst::VConcat { rd, lo: r_lo, hi: r_hi });
        Ok(())
    }

    fn vbinary(
        &mut self,
        op: BinaryOp,
        shape: VecShape,
        fp_comm: bool,
        rd: Reg,
        rn: Reg,
        rm: Reg,
    ) -> R<()> {
        if self.qword_evex(op, shape, rd, rn, rm) {
            return Ok(());
        }
        let f32s = shape == VecShape::F32x4;
        if let Some((o, comm)) = self.native_vbinary128(op, shape, fp_comm) {
            self.emit(MInst::VAlu { op: o, comm, rd, rn, rm });
            return Ok(());
        }
        match op {
            BinaryOp::Swizzle if shape == VecShape::I8x16 => self.swizzle_bytes(rd, rn, rm, false),
            BinaryOp::Imul if shape == VecShape::I64x2 => self.mul_qwords(rd, rn, rm, false),
            BinaryOp::Imul if shape == VecShape::I8x16 => self.mul_bytes(rd, rn, rm, false),
            BinaryOp::Fmin | BinaryOp::Fmax => {
                // Rust min/max per lane: t1 = op(a, b), t2 = op(b, a) differ
                // only for NaNs and zeros of opposite signs.
                //   neither NaN: min = t1 | t2, max = t1 & t2
                //   a NaN: t1 (= b);  b NaN: t2 (= a)
                let (o, cmp) = match (op == BinaryOp::Fmin, f32s) {
                    (true, true) => (sse::MINPS, sse::CMPPS),
                    (true, false) => (sse::MINPD, sse::CMPPD),
                    (false, true) => (sse::MAXPS, sse::CMPPS),
                    (false, false) => (sse::MAXPD, sse::CMPPD),
                };
                let (t1, t2, ma, mb, u) =
                    (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
                self.emit(MInst::VAlu { op: o, comm: false, rd: t1, rn, rm });
                self.emit(MInst::VAlu { op: o, comm: false, rd: t2, rn: rm, rm: rn });
                self.emit(MInst::VAluImm { op: cmp, rd: ma, rn, rm: rn, imm: 3 });
                self.emit(MInst::VAluImm { op: cmp, rd: mb, rn: rm, rm, imm: 3 });
                if self.c.features.avx512f && self.c.features.avx512vl && !crate::no_v512() {
                    let comb_imm = if op == BinaryOp::Fmin { 0xF2 } else { 0xE0 };
                    self.emit(MInst::EvexTern { op: &evex::VPTERNLOGQ, ll: VecLen::L128, rd: u, ra: t1, rb: ma, rc: t2, imm: comb_imm });
                } else {
                    let v = self.new_vec();
                    if op == BinaryOp::Fmin {
                        // u = t1 | (!ma & t2)
                        self.emit(MInst::VAlu { op: sse::PANDN, comm: false, rd: v, rn: ma, rm: t2 });
                        self.emit(MInst::VAlu { op: sse::POR, comm: true, rd: u, rn: t1, rm: v });
                    } else {
                        // u = t1 & (ma | t2)
                        self.emit(MInst::VAlu { op: sse::POR, comm: true, rd: v, rn: ma, rm: t2 });
                        self.emit(MInst::VAlu { op: sse::PAND, comm: true, rd: u, rn: t1, rm: v });
                    }
                }
                // r = mb ? t2 : u, and rd = r - 0: r, but for the lanes
                // where both are NaN, which get the first one (t2) quieted
                // as the reference has it.
                let (r, zero) = (self.new_vec(), self.vconst([0, 0]));
                self.vselect(r, mb, t2, u);
                self.emit(MInst::VAlu { op: if f32s { sse::SUBPS } else { sse::SUBPD }, comm: false, rd, rn: r, rm: zero });
            }
            BinaryOp::Fcopysign => {
                if self.c.features.avx512f && self.c.features.avx512vl && !crate::no_v512() {
                    let sign = 1u64 << (shape.lane_bits() - 1);
                    let o: &'static EvexOp = if f32s { &evex::VPTERNLOGD } else { &evex::VPTERNLOGQ };
                    self.emit(MInst::EvexTernPoolBcst { op: o, ll: VecLen::L128, rd, ra: rn, rb: rm, bits: sign, imm: 0xD8 });
                    return Ok(());
                }
                let sign = self.vconst(Self::lane_splat(shape, 1 << (shape.lane_bits() - 1)));
                self.vselect(rd, sign, rm, rn);
            }
            BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax if shape == VecShape::I64x2 => {
                self.minmax64(op, false, rd, rn, rm);
            }
            _ => {
                let lt = shape.lane_ty();
                self.lanewise(shape, shape, rd, rn, Some(rm), &mut |me, r, x, y| me.binary_rrr(op, lt, r, x, y.unwrap()))?;
            }
        }
        Ok(())
    }

    /// Exact IEEE-754 `u64 -> f64` per lane with a single rounding step:
    /// split each `u = hi * 2^32 + lo` into exact doubles `2^52 + lo` and
    /// `(2^84 + hi * 2^32) - (2^84 + 2^52) = hi * 2^32 - 2^52`, then add once.
    fn utof_qwords(&mut self, wide: bool, rd: Reg, rn: Reg) {
        const TWO_52: u64 = 0x4330_0000_0000_0000;
        const TWO_84: u64 = 0x4530_0000_0000_0000;
        const TWO_84_PLUS_52: u64 = 0x4530_0000_0010_0000;
        let (lo_f, hi, hi_f, hi_sub) = (
            self.new_vec(),
            self.new_vec(),
            self.new_vec(),
            self.new_vec(),
        );
        if wide {
            let c_lo = self.vconst256([TWO_52; 4]);
            let c_hi = self.vconst256([TWO_84; 4]);
            let c_sub = self.vconst256([TWO_84_PLUS_52; 4]);
            self.emit(MInst::VexAluImm256 {
                op: sse::PBLENDW,
                rd: lo_f,
                rn,
                rm: c_lo,
                imm: 0xCC,
            });
            self.emit(MInst::VexShiftImm256 {
                op: sse::PSHIFTQ,
                ext: 2,
                rd: hi,
                rn,
                amt: 32,
            });
            self.emit(MInst::VexAlu256 {
                op: sse::POR,
                rd: hi_f,
                rn: hi,
                rm: c_hi,
            });
            self.emit(MInst::VexAlu256 {
                op: sse::SUBPD,
                rd: hi_sub,
                rn: hi_f,
                rm: c_sub,
            });
            self.emit(MInst::VexAlu256 {
                op: sse::ADDPD,
                rd,
                rn: lo_f,
                rm: hi_sub,
            });
        } else {
            let c_lo = self.vconst([TWO_52; 2]);
            let c_hi = self.vconst([TWO_84; 2]);
            let c_sub = self.vconst([TWO_84_PLUS_52; 2]);
            self.emit(MInst::VAluImm {
                op: sse::PBLENDW,
                rd: lo_f,
                rn,
                rm: c_lo,
                imm: 0xCC,
            });
            self.emit(MInst::VShiftImm {
                op: sse::PSHIFTQ,
                ext: 2,
                rd: hi,
                rn,
                amt: 32,
            });
            self.emit(MInst::VAlu {
                op: sse::POR,
                comm: true,
                rd: hi_f,
                rn: hi,
                rm: c_hi,
            });
            self.emit(MInst::VAlu {
                op: sse::SUBPD,
                comm: false,
                rd: hi_sub,
                rn: hi_f,
                rm: c_sub,
            });
            self.emit(MInst::VAlu {
                op: sse::ADDPD,
                comm: true,
                rd,
                rn: lo_f,
                rm: hi_sub,
            });
        }
    }

    /// 64-bit lane `smin`/`smax`/`umin`/`umax` (`i64x2`, or `i64x4` with
    /// `wide`, which needs AVX2) without the lane-by-lane stack round trip.
    /// AVX-512VL has them as one `vpminsq`/`vpmaxsq`/`vpminuq`/`vpmaxuq`.
    /// Otherwise a `pcmpgtq` (SSE4.2, in the x86-64-v2 baseline) of
    /// `a' = a ^ 2^63` and `b' = b ^ 2^63` for the unsigned ops (and of the
    /// operands themselves for the signed ones), then `max = b' > a' ? b : a`,
    /// `min = a' > b' ? b : a`, selected from the unflipped operands with
    /// `vpblendvb` or `pblendvb` (every byte of a `pcmpgtq` lane equals its
    /// sign).
    ///
    /// Lean Wave 31 `smax_via_sgt`, `smin_via_sgt`, `umax_via_flip`,
    /// `umin_via_flip` (all 2^64 x 2^64 inputs), and
    /// `umax_without_flip_counterexample` for why the flip is needed.
    fn minmax64(&mut self, op: BinaryOp, wide: bool, rd: Reg, rn: Reg, rm: Reg) {
        debug_assert!(!wide || self.c.avx2);
        if self.c.features.avx512f && self.c.features.avx512vl && !crate::no_v512() {
            let o: &'static EvexOp = match op {
                BinaryOp::Smin => &evex::VPMINSQ,
                BinaryOp::Smax => &evex::VPMAXSQ,
                BinaryOp::Umin => &evex::VPMINUQ,
                _ => &evex::VPMAXUQ,
            };
            let ll = if wide { VecLen::L256 } else { VecLen::L128 };
            self.emit(MInst::Evex { op: o, ll, rd, rn, rm, imm: 0 });
            return;
        }
        let (mut a, mut b) = (rn, rm);
        if matches!(op, BinaryOp::Umin | BinaryOp::Umax) {
            let (x, y) = (self.new_vec(), self.new_vec());
            if wide {
                let sign = self.vconst256([1 << 63; 4]);
                self.emit(MInst::VexAlu256 { op: sse::PXOR, rd: x, rn: a, rm: sign });
                self.emit(MInst::VexAlu256 { op: sse::PXOR, rd: y, rn: b, rm: sign });
            } else {
                let sign = self.vconst([1 << 63; 2]);
                self.emit(MInst::VAlu { op: sse::PXOR, comm: true, rd: x, rn: a, rm: sign });
                self.emit(MInst::VAlu { op: sse::PXOR, comm: true, rd: y, rn: b, rm: sign });
            }
            (a, b) = (x, y);
        }
        let gt = self.new_vec();
        // `rn` where the compare fails, `rm` where it holds, so a two-address
        // `pblendvb` updates an accumulator in `rn` in place: `b > a` for max.
        if matches!(op, BinaryOp::Smax | BinaryOp::Umax) {
            (a, b) = (b, a);
        }
        let (on_gt, on_le) = (rm, rn);
        if wide {
            self.emit(MInst::VexAlu256 { op: sse::PCMPGTQ, rd: gt, rn: a, rm: b });
            self.emit(MInst::VexBlendv256 { op: sse::VPBLENDVB, rd, rn: on_le, rm: on_gt, mask: gt });
        } else {
            self.emit(MInst::VAlu { op: sse::PCMPGTQ, comm: false, rd: gt, rn: a, rm: b });
            if self.c.avx {
                self.emit(MInst::VexBlendv { op: sse::VPBLENDVB, wide: false, rd, rn: on_le, rm: on_gt, mask: gt });
            } else {
                self.emit(MInst::VMov { rd: rr(xmm(0)), rn: gt });
                self.emit(MInst::PBlendvb { rd, rn: on_le, rm: on_gt });
            }
        }
    }

    /// Byte popcount (`i8x16`, or `i8x32` with `wide`, which needs AVX2)
    /// as two nibble lookups instead of sixteen scalar `popcnt`s through
    /// the stack: `pshufb(lut, v & 0x0f) + pshufb(lut, (v >> 4) & 0x0f)`
    /// with `lut[i] = popcount(i)` for `i < 16` (in both 128-bit lanes for
    /// `vpshufb`, which looks up within each lane). The word shift moves
    /// bits of the next byte into bits 4..7 of each byte, which the mask
    /// clears; the indices stay below 16, so no lookup is zeroed.
    ///
    /// Lean Wave 31 `popcnt_nibble_lut_exact` (all 256 bytes).
    fn popcnt_bytes(&mut self, rd: Reg, rn: Reg, wide: bool) {
        const LUT: [u64; 2] = [0x0302_0201_0201_0100, 0x0403_0302_0302_0201];
        const LOW_NIBBLES: u64 = 0x0f0f_0f0f_0f0f_0f0f;
        let (lo, sh, hi, plo, phi) = (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
        if wide {
            debug_assert!(self.c.avx2);
            let lut = self.vconst256([LUT[0], LUT[1], LUT[0], LUT[1]]);
            let mask = self.vconst256([LOW_NIBBLES; 4]);
            self.emit(MInst::VexAlu256 { op: sse::PAND, rd: lo, rn, rm: mask });
            self.emit(MInst::VexShiftImm256 { op: sse::PSHIFTW, ext: 2, rd: sh, rn, amt: 4 });
            self.emit(MInst::VexAlu256 { op: sse::PAND, rd: hi, rn: sh, rm: mask });
            self.emit(MInst::VexAlu256 { op: sse::PSHUFB, rd: plo, rn: lut, rm: lo });
            self.emit(MInst::VexAlu256 { op: sse::PSHUFB, rd: phi, rn: lut, rm: hi });
            self.emit(MInst::VexAlu256 { op: sse::PADDB, rd, rn: plo, rm: phi });
        } else {
            let lut = self.vconst(LUT);
            let mask = self.vconst([LOW_NIBBLES; 2]);
            self.emit(MInst::VAlu { op: sse::PAND, comm: true, rd: lo, rn, rm: mask });
            self.emit(MInst::VShiftImm { op: sse::PSHIFTW, ext: 2, rd: sh, rn, amt: 4 });
            self.emit(MInst::VAlu { op: sse::PAND, comm: true, rd: hi, rn: sh, rm: mask });
            self.emit(MInst::VAlu { op: sse::PSHUFB, comm: false, rd: plo, rn: lut, rm: lo });
            self.emit(MInst::VAlu { op: sse::PSHUFB, comm: false, rd: phi, rn: lut, rm: hi });
            self.emit(MInst::VAlu { op: sse::PADDB, comm: true, rd, rn: plo, rm: phi });
        }
    }

    /// `a b mod 2^64` in each 64-bit lane, from three `pmuludq`
    /// ([`Mul64::General`]; `wide`: `v256`, AVX2).
    fn mul_qwords(&mut self, rd: Reg, a: Reg, b: Reg, wide: bool) {
        let shift = |me: &mut Self, ext: u8, rd: Reg, rn: Reg| {
            if wide {
                me.emit(MInst::VexShiftImm256 { op: sse::PSHIFTQ, ext, rd, rn, amt: 32 });
            } else {
                me.emit(MInst::VShiftImm { op: sse::PSHIFTQ, ext, rd, rn, amt: 32 });
            }
        };
        let alu = |me: &mut Self, op: SseOp, rd: Reg, rn: Reg, rm: Reg| {
            if wide {
                me.emit(MInst::VexAlu256 { op, rd, rn, rm });
            } else {
                me.emit(MInst::VAlu { op, comm: true, rd, rn, rm });
            }
        };
        let [ah, bh, p1, p2, cross, cs, lo] = [(); 7].map(|()| self.new_vec());
        // ext 6: shift left, ext 2: logical shift right.
        shift(self, 2, ah, a);
        alu(self, sse::PMULUDQ, p1, ah, b);
        shift(self, 2, bh, b);
        alu(self, sse::PMULUDQ, p2, bh, a);
        alu(self, sse::PADDQ, cross, p1, p2);
        shift(self, 6, cs, cross);
        alu(self, sse::PMULUDQ, lo, a, b);
        alu(self, sse::PADDQ, rd, cs, lo);
    }

    /// Byte multiply (`i8x16`, or `i8x32` with `wide`), which x86 has no
    /// instruction for, as two word multiplies: the low byte of a word
    /// product is the product of the words' low bytes, so `pmullw(a, b) &
    /// 0x00ff` holds the even bytes' products, and `pmullw(a >> 8, b &
    /// 0xff00)` holds the odd bytes' products in its high bytes, over zero
    /// low bytes. Six instructions and a constant instead of sixteen scalar
    /// multiplies through the stack.
    fn mul_bytes(&mut self, rd: Reg, rn: Reg, rm: Reg, wide: bool) {
        const LOW_BYTES: u64 = 0x00ff_00ff_00ff_00ff;
        let (mask, even, low, a_odd, b_odd, odd) =
            (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
        if wide {
            self.emit(MInst::VConst256 { rd: mask, bits: [LOW_BYTES; 4] });
            self.emit(MInst::VexAlu256 { op: sse::PMULLW, rd: even, rn, rm });
            self.emit(MInst::VexAlu256 { op: sse::PAND, rd: low, rn: even, rm: mask });
            self.emit(MInst::VexShiftImm256 { op: sse::PSHIFTW, ext: 2, rd: a_odd, rn, amt: 8 });
            self.emit(MInst::VexAlu256 { op: sse::PANDN, rd: b_odd, rn: mask, rm });
            self.emit(MInst::VexAlu256 { op: sse::PMULLW, rd: odd, rn: a_odd, rm: b_odd });
            self.emit(MInst::VexAlu256 { op: sse::POR, rd, rn: low, rm: odd });
        } else {
            self.emit(MInst::VConst { rd: mask, bits: [LOW_BYTES; 2] });
            self.emit(MInst::VAlu { op: sse::PMULLW, comm: true, rd: even, rn, rm });
            self.emit(MInst::VAlu { op: sse::PAND, comm: true, rd: low, rn: even, rm: mask });
            self.emit(MInst::VShiftImm { op: sse::PSHIFTW, ext: 2, rd: a_odd, rn, amt: 8 });
            self.emit(MInst::VAlu { op: sse::PANDN, comm: false, rd: b_odd, rn: mask, rm });
            self.emit(MInst::VAlu { op: sse::PMULLW, comm: true, rd: odd, rn: a_odd, rm: b_odd });
            self.emit(MInst::VAlu { op: sse::POR, comm: true, rd, rn: low, rm: odd });
        }
    }

    /// Lane-by-lane fallback through scratch stack slots: for every lane,
    /// `body(self, result, a_lane, b_lane)` computes the result lane (of
    /// `to`'s lane type) from the operand lanes (of `from`'s lane type).
    #[allow(clippy::too_many_arguments)]
    fn lanewise(
        &mut self,
        to: VecShape,
        from: VecShape,
        rd: Reg,
        a: Reg,
        b: Option<Reg>,
        body: &mut LaneOp<'a, '_>,
    ) -> R<()> {
        let sa = self.scratch_slot(16, 16);
        let sb = self.scratch_slot(16, 16);
        let sr = self.scratch_slot(16, 16);
        self.emit(MInst::Store { op: StoreOp::V128, rs: a, mem: AMode::Slot { slot: sa, off: 0 } });
        if let Some(b) = b {
            self.emit(MInst::Store { op: StoreOp::V128, rs: b, mem: AMode::Slot { slot: sb, off: 0 } });
        }
        let (ft, tt) = (from.lane_ty(), to.lane_ty());
        for lane in 0..to.lanes() {
            let off = (lane * ft.bytes()) as i32;
            let x = self.new_vreg(class_of(ft));
            self.emit(MInst::Load { op: load_op(ft), rd: x, mem: AMode::Slot { slot: sa, off } });
            let y = b.map(|_| {
                let y = self.new_vreg(class_of(ft));
                self.emit(MInst::Load { op: load_op(ft), rd: y, mem: AMode::Slot { slot: sb, off } });
                y
            });
            let r = self.new_vreg(class_of(tt));
            body(self, r, x, y)?;
            self.emit(MInst::Store { op: store_op(tt), rs: r, mem: AMode::Slot { slot: sr, off: (lane * tt.bytes()) as i32 } });
        }
        self.emit(MInst::Load { op: LoadOp::V128, rd, mem: AMode::Slot { slot: sr, off: 0 } });
        Ok(())
    }
}

/// How [`Lower::lower_mul64`] multiplies 64-bit lanes by `c` (the
/// constant splat operand, if any). The same choice as
/// `forge_opt::vectorize::mul64_plan`, which vectorizes a product only if
/// it pays. Lean: `wave29_collect_mul64.lean` (`Wave29Mul64.plan`,
/// `Wave29Mul64.plan_valid`; the guards' counterexamples `lo32_needs_small_c`,
/// `shlSub_needs_its_constant`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mul64 {
    /// `c = 2^k`: one shift (`x + x` for `k = 1`, a move for `k = 0`).
    Shl(u8),
    /// `c = 2^k + 1`, `1 <= k <= 63`: `(x << k) + x`.
    ShlAdd(u8),
    /// `c = 2^k - 1`, `2 <= k <= 63`: `(x << k) - x`.
    ShlSub(u8),
    /// `c = 2^64 - 1`: `0 - x`.
    Neg,
    /// `c < 2^32`: `xl c + ((xh c) << 32)`.
    Lo32,
    /// `xl yl + ((xh yl + xl yh) << 32)`.
    General,
}

pub(crate) fn mul64_plan(c: Option<u64>) -> Mul64 {
    let Some(c) = c else { return Mul64::General };
    if c.is_power_of_two() {
        Mul64::Shl(c.trailing_zeros() as u8)
    } else if c > 2 && (c - 1).is_power_of_two() {
        Mul64::ShlAdd((c - 1).trailing_zeros() as u8)
    } else if c == u64::MAX {
        Mul64::Neg
    } else if c > 2 && (c + 1).is_power_of_two() {
        Mul64::ShlSub((c + 1).trailing_zeros() as u8)
    } else if c <= u64::from(u32::MAX) {
        Mul64::Lo32
    } else {
        Mul64::General
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MASK: &str = "0xffffffff, 0xffffffff";

    fn lower_parts(ir: &str) -> (Vec<MInst>, Vec<MBlock>) {
        let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
        forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{ir}"));
        let (_, f) = m.defined_funcs().next().unwrap();
        let (wide, zmm) = f.vector_widths();
        let mut features = crate::X86Features::of(&m.decls, f);
        if wide && !features.avx {
            features.avx = true;
            features.avx2 = true;
        }
        let mut c = LowerCtx::default();
        c.set_features(features, wide, zmm);
        Lower { f, decls: &m.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        (c.insts, c.mblocks)
    }

    fn lower(ir: &str) -> Vec<MInst> {
        lower_parts(ir).0
    }

    /// A function of two `v128` returning one, with `body` computing `r`.
    fn f128(body: &str) -> Vec<MInst> {
        lower(&format!("func @f(v128, v128) -> v128 export {{\nblock0(a: v128, b: v128):\n{body}\n  return r\n}}\n"))
    }

    /// The same of `v256`, compiled for AVX2.
    fn f256(body: &str) -> Vec<MInst> {
        lower(&format!(
            "decl @__forge_x86_vpmovsxdq_256(v128) -> v256 import\ndecl @__forge_x86_vpmovzxdq_256(v128) -> v256 import\n\
             func @f(v256, v256) -> v256 export target_features \"avx2\" {{\nblock0(a: v256, b: v256):\n{body}\n  return r\n}}\n"
        ))
    }

    #[test]
    fn pmovzx_preserves_splat_load_before_aliasing_store() {
        for (ty, widen) in [
            ("v256", "call @__forge_x86_vpmovzxbd_256(ys)"),
            ("v128", "shuffle ys, z, [0, 1, 16, 17, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23]"),
        ] {
            let insts = lower(&format!(r#"
decl @__forge_x86_vpmovzxbd_256(v128) -> v256 import
func @f(i64, i64) -> {ty} export target_features "avx2" {{
block0(p: i64, v: i64):
  z = vconst 0, 0
  yl = load.f64 p
  ys = splat.f64x2 yl
  store v, p
  r = {widen}
  return r
}}
"#));
            let store = insts.iter().position(|mi| matches!(mi, MInst::Store { .. })).unwrap();
            assert!(insts[..store].iter().any(|mi| matches!(mi, MInst::Load { .. })), "{insts:#?}");
        }
    }

    #[test]
    fn loop_increment_follows_last_scaled_vector_read() {
        let insts = lower(r#"
func @sum(i64, i64) -> v128 export {
block0(p: i64, n: i64):
  zero = iconst.i64 0
  z = vconst 0, 0
  jump block1(zero, z)
block1(i: i64, acc: v128):
  step = iconst.i64 2
  next = iadd i, step
  scale = iconst.i64 3
  offset = ishl i, scale
  address = iadd p, offset
  x = load.v128 address
  sum = viadd.i32x4 x, acc
  again = icmp ult next, n
  brif again, block1(next, sum), block2
block2:
  return sum
}
"#);
        let load = insts.iter().position(|mi| matches!(mi, MInst::Load { mem: AMode::Index { shift: 3, .. }, .. })).unwrap();
        let inc = insts.iter().position(|mi| matches!(mi, MInst::AluImm { op: AluOp::Add, imm: 2, .. })).unwrap();
        assert!(load < inc, "{insts:#?}");
    }

    #[test]
    fn qword_minmax_folds_plain_load_and_uses_evex_only_with_vl() {
        for (ty, shape, ll) in [("v128", "i64x2", VecLen::L128), ("v256", "i64x4", VecLen::L256)] {
            for (op, evex_op) in [
                ("smin", &evex::VPMINSQ),
                ("smax", &evex::VPMAXSQ),
                ("umin", &evex::VPMINUQ),
                ("umax", &evex::VPMAXUQ),
            ] {
                for features in ["avx2", "avx512f", "avx512f,avx512vl"] {
                    for flag in ["notrap", "volatile"] {
                        let ir = format!(r#"
func @f(ptr, {ty}) -> i64 export target_features "{features}" {{
block0(p: ptr, seed: {ty}):
  x = load.{ty} {flag} p
  v = v{op}.{shape} seed, x
  r = vreduce_{op}.{shape} v
  return r
}}
"#);
                        let insts = lower(&ir);
                        let native = features.contains("avx512vl");
                        let memory = insts.iter().filter(|i| matches!(
                            i, MInst::EvexBinMem { op, ll: l, .. } if op.name == evex_op.name && *l == ll
                        )).count();
                        let register = insts.iter().filter(|i| matches!(
                            i, MInst::Evex { op, .. } if op.name == evex_op.name
                        )).count();
                        assert_eq!(memory, usize::from(native && flag != "volatile"), "{ir}\n{insts:?}");
                        let tree = if ty == "v256" { 2 } else { 1 };
                        assert_eq!(register, if native { tree + usize::from(flag == "volatile") } else { 0 }, "{ir}\n{insts:?}");
                        assert!(!scalarized(&insts), "{ir}\n{insts:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn signed_dword_to_double_uses_packed_conversion() {
        for shuffle in [
            "[0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 16, 17, 18, 19]",
            "[0, 1, 2, 3, 16, 16, 16, 16, 4, 5, 6, 7, 16, 16, 16, 16]",
            "[4, 5, 6, 7, 16, 16, 16, 16, 0, 1, 2, 3, 16, 16, 16, 16]",
        ] {
            for sign in [0x8000_0000u64, 0x4000_0000] {
                let insts = f128(&format!(
                    "  z = vconst 0, 0\n  w = shuffle a, z, {shuffle}\n  k = vconst {sign}, {sign}\n  x = vbxor.i64x2 w, k\n  y = visub.i64x2 x, k\n  r = vstof.f64x2 y"
                ));
                let packed = insts.iter().filter(|i| matches!(i, MInst::VUn { op: sse::CVTDQ2PD, .. })).count();
                assert_eq!(packed, usize::from(sign == 0x8000_0000 && shuffle.starts_with("[0,")), "{insts:#?}");
            }
        }
    }

    #[test]
    fn signed_dword_to_double_folds_only_a_load_that_can_move() {
        let load = "  l = load.i64 p+8\n";
        let volatile = "  l = load.i64 volatile p+8\n";
        let insert = "  v = insertlane.i64x2 z, l, 0\n";
        let write = "  store q, p+8\n";
        let mut wrong = Vec::new();
        for (name, source, after, folded) in [
            ("memory", [load, insert, ""], "", true),
            ("volatile", [volatile, insert, ""], "", false),
            ("write before the insert", [load, write, insert], "", false),
            ("write after the insert", [load, insert, write], "", false),
            ("shared load", [load, insert, ""], "  store l, q+16\n", false),
            ("shared insert", [load, insert, ""], "  store v, q+16\n", false),
        ] {
            for features in ["sse2", "avx"] {
                let insts = lower(&format!(
                    "func @f(i64, i64) export target_features \"{features}\" {{\nblock0(p: i64, q: i64):\n  z = vconst 0, 0\n{}  \
                     w = shuffle v, z, [0, 1, 2, 3, 16, 16, 16, 16, 4, 5, 6, 7, 16, 16, 16, 16]\n  k = vconst 0x80000000, 0x80000000\n  \
                     x = vbxor.i64x2 w, k\n  y = visub.i64x2 x, k\n  r = vstof.f64x2 y\n  store r, q\n{after}  return\n}}\n",
                    source.concat()
                ));
                let memory = n(&insts, |i| matches!(i, MInst::VUnMem { op: sse::CVTDQ2PD, mem: AMode::Base { disp: 8, .. }, .. }));
                let register = n(&insts, |i| matches!(i, MInst::VUn { op: sse::CVTDQ2PD, .. }));
                // A load that does not fold is still there, once.
                let loads = n(&insts, |i| matches!(i, MInst::Load { .. }));
                let want = if folded { (1, 0, 0) } else { (0, 1, 1) };
                if (memory, register, loads) != want {
                    wrong.push(format!("{features}, {name}: {memory} from memory, {register} from a register, {loads} loads"));
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    #[test]
    fn signed_dword_compare_mask_widening_duplicates_dwords() {
        for source in ["a", "m"] {
            let insts = f128(&format!(
                "  m = vicmp.i32x4 eq a, b\n  z = vconst 0, 0\n  w = shuffle {source}, z, [0, 1, 2, 3, 16, 16, 16, 16, 4, 5, 6, 7, 16, 16, 16, 16]\n  k = vconst 0x80000000, 0x80000000\n  x = vbxor.i64x2 w, k\n  r = visub.i64x2 x, k"
            ));
            let n = insts.iter().filter(|i| matches!(i, MInst::VUnImm { op: sse::PSHUFD, imm: 0x50, .. })).count();
            assert_eq!(n, usize::from(source == "m"), "{insts:#?}");
        }
    }

    #[test]
    fn early_lane_permutations_preserve_dependencies_and_locations() {
        let [a, b, d, x, y] = [0, 1, 2, 3, 4].map(|i| Reg::vreg(VReg(i)));
        let perm = MInst::VexAluImm256 { op: sse::VPERM2I128, rd: d, rn: a, rm: b, imm: 0x21 };
        let and = |rd, rn, rm| MInst::VexAlu256 { op: sse::PAND, rd, rn, rm };
        for fence in [
            and(a, x, y), and(b, x, y), and(d, x, y), and(x, d, y), and(x, y, d),
            MInst::Load { op: LoadOp::V256, rd: x, mem: AMode::Base { base: y, disp: 0 } },
        ] {
            let mut insts = [fence, and(y, x, x), perm, and(x, d, y)];
            let mut locs = [10, 20, 30, 40];
            schedule_lane_permutations(&mut insts, &mut locs);
            assert_eq!(locs, [10, 30, 20, 40]);
            assert!(matches!(insts[1], MInst::VexAluImm256 { op: sse::VPERM2I128, .. }));
        }
    }

    #[test]
    fn interleave_byte_alignment_without_crossing_its_inputs() {
        let [a, b, d, x, y, z] = [0, 1, 2, 3, 4, 5].map(|i| Reg::vreg(VReg(i)));
        let perm = MInst::VexAluImm256 { op: sse::VPERM2I128, rd: d, rn: a, rm: b, imm: 0x21 };
        let align = MInst::VexAluImm256 { op: sse::PALIGNR, rd: z, rn: b, rm: d, imm: 7 };
        let and = |rd, rn, rm| MInst::VexAlu256 { op: sse::PAND, rd, rn, rm };
        let mut insts = [and(a, x, y), perm, and(x, y, y), and(y, x, x), and(x, y, b), align];
        let mut locs = [1, 2, 3, 4, 5, 6];
        schedule_lane_permutations(&mut insts, &mut locs);
        assert_eq!(locs, [1, 2, 3, 4, 6, 5]);
        assert_eq!(insts[4], align);
        for fence in [
            and(b, x, y), and(d, x, y), and(z, x, y), and(x, z, y), and(x, y, z),
            MInst::Load { op: LoadOp::V256, rd: x, mem: AMode::Base { base: y, disp: 0 } },
        ] {
            let mut insts = [and(a, x, y), perm, and(x, y, y), and(y, x, x), fence, align];
            schedule_lane_permutations(&mut insts, &mut []);
            assert_eq!(insts[5], align);
        }
    }

    #[test]
    fn delayed_pointer_updates_respect_dependencies_and_locations() {
        let [p, q, d] = [0, 1, 2].map(|i| Reg::vreg(VReg(i)));
        let add = MInst::AluImm { op: AluOp::Add, sz: Sz::Q, flags: false, rd: q, rn: p, imm: 64 };
        let read = |base| MInst::Load { op: LoadOp::V512, rd: d, mem: AMode::Base { base, disp: 0 } };
        let jump = MInst::Jump { target: 0 };
        let mut insts = [add, read(p), jump];
        let mut locs = [1, 2, 3];
        sink_vector_updates(&mut insts, &mut locs);
        assert!(matches!(insts[1], MInst::AluImm { .. }));
        assert_eq!(locs, [2, 1, 3]);

        for barrier in [read(q), MInst::CmpImm { sz: Sz::Q, rn: p, imm: 0 }] {
            let mut insts = [add, barrier, read(p), jump];
            sink_vector_updates(&mut insts, &mut []);
            assert!(matches!(insts[0], MInst::AluImm { .. }));
        }

        // A pool shuffle (vpshufb with a rip-relative mask) and an independent
        // store before the final vector read do not block the update.
        let other = Reg::vreg(VReg(3));
        let pool = MInst::VexAluPool256 { op: sse::PSHUFB, rd: d, rn: d, idx: 0 };
        let ind_store = MInst::Store { op: StoreOp::V256, rs: other, mem: AMode::Base { base: other, disp: 0 } };
        let mut insts = [add, pool, ind_store, read(p), jump];
        sink_vector_updates(&mut insts, &mut []);
        assert!(matches!(insts[3], MInst::AluImm { .. }), "{insts:#?}");

        // A store that reads the add's result still blocks crossing it.
        let dep_store = MInst::Store { op: StoreOp::V256, rs: q, mem: AMode::Base { base: other, disp: 0 } };
        let mut insts = [add, dep_store, read(p), jump];
        sink_vector_updates(&mut insts, &mut []);
        assert!(matches!(insts[0], MInst::AluImm { .. }), "{insts:#?}");

        // AVX2 shift/shuffle/blend/psadbw ops (e.g. `xxh3_64_long_default`'s
        // `vpsrlq` + `vpshufd`) and `AluOp::Sub` must not block sinking past a
        // `VexAluMem256` using the loop index.
        let sh = MInst::VexShiftImm256 { op: sse::PSHIFTQ, ext: 2, rd: d, rn: d, amt: 32 };
        let shuf = MInst::VexUnImm256 { op: sse::PSHUFD, rd: d, rn: d, imm: 0x4e };
        let psad = MInst::VPsadbwZero { wide256: true, rd: d, rn: d };
        let xor_mem = MInst::VexAluMem256 {
            op: sse::PXOR,
            rd: d,
            rn: d,
            mem: AMode::Index { base: other, index: p, shift: 3, disp: 32 },
        };
        let mut insts = [add, sh, shuf, psad, xor_mem, jump];
        sink_vector_updates(&mut insts, &mut []);
        assert!(matches!(insts[4], MInst::AluImm { op: AluOp::Add, .. }), "{insts:#?}");

        let sub = MInst::AluImm { op: AluOp::Sub, sz: Sz::Q, flags: false, rd: q, rn: p, imm: 1 };
        let mut insts = [sub, sh, shuf, xor_mem, jump];
        sink_vector_updates(&mut insts, &mut []);
        assert!(matches!(insts[3], MInst::AluImm { op: AluOp::Sub, .. }), "{insts:#?}");

        // Flag-writing add (`flags: true`) must never be sunk.
        let add_flags = MInst::AluImm { op: AluOp::Add, sz: Sz::Q, flags: true, rd: q, rn: p, imm: 1 };
        let mut insts = [add_flags, sh, xor_mem, jump];
        sink_vector_updates(&mut insts, &mut []);
        assert!(matches!(insts[0], MInst::AluImm { flags: true, .. }), "{insts:#?}");
    }

    fn count(insts: &[MInst], op: SseOp) -> usize {
        insts.iter().filter(|i| matches!(i, MInst::VAlu { op: o, .. } | MInst::VexAlu256 { op: o, .. } if *o == op)).count()
    }

    /// Scalar multiplies and the scratch slots of the lane-by-lane fallback.
    fn scalarized(insts: &[MInst]) -> bool {
        insts.iter().any(|i| {
            matches!(
                i,
                MInst::Alu { op: AluOp::Imul, .. }
                    | MInst::Load { mem: AMode::Slot { .. }, .. }
                    | MInst::Store { mem: AMode::Slot { .. }, .. }
            )
        })
    }

    /// The vector instructions of `insts` are exactly `n` of the multiply `op`.
    #[track_caller]
    fn assert_only_mul(insts: &[MInst], op: SseOp, n: usize) {
        assert_eq!(count(insts, op), n, "{insts:#?}");
        assert!(!scalarized(insts), "{insts:#?}");
        let other = insts.iter().filter(|i| {
            matches!(
                i,
                MInst::VAlu { .. }
                    | MInst::VexAlu256 { .. }
                    | MInst::VAluImm { .. }
                    | MInst::VUn { .. }
                    | MInst::VUnImm { .. }
                    | MInst::VexUn256 { .. }
                    | MInst::VShiftImm { .. }
                    | MInst::VexShiftImm256 { .. }
                    | MInst::VConst { .. }
                    | MInst::VConst256 { .. }
            )
        });
        assert_eq!(other.count(), n, "{insts:#?}");
    }

    #[test]
    fn mul_epu32_is_one_pmuludq() {
        // `_mm_mul_epu32(a, b)` as stdarch writes it.
        let insts = f128(&format!("  m = vconst {MASK}\n  x = vband.i64x2 a, m\n  y = vband.i64x2 b, m\n  r = vimul.i64x2 x, y"));
        assert_only_mul(&insts, sse::PMULUDQ, 1);
        // The mask on either side of the `and`, and one operand twice.
        let insts = f128(&format!("  m = vconst {MASK}\n  x = vband.i64x2 m, a\n  r = vimul.i64x2 x, x"));
        assert_only_mul(&insts, sse::PMULUDQ, 1);
        // A mask that keeps more than the low halves keeps them too.
        let insts = f128(&format!(
            "  m = vconst {MASK}\n  ones = vconst 0xffffffffffffffff, 0xffffffffffffffff\n  x = vband.i64x2 a, m\n  y = vband.i64x2 b, m\n  \
             z = vband.i64x2 y, ones\n  r = vimul.i64x2 x, z"
        ));
        assert_only_mul(&insts, sse::PMULUDQ, 1);
    }

    #[test]
    fn mul_epu32_256_is_one_vpmuludq() {
        let insts = f256(&format!(
            "  h = vconst {MASK}\n  m = vconcat h, h\n  x = vband.i64x4 a, m\n  y = vband.i64x4 b, m\n  r = vimul.i64x4 x, y"
        ));
        assert_only_mul(&insts, sse::PMULUDQ, 1);
        let insts = f256("  k = iconst.i64 0xffffffff\n  m = splat.i64x4 k\n  x = vband.i64x4 a, m\n  y = vband.i64x4 m, b\n  r = vimul.i64x4 x, y");
        assert_only_mul(&insts, sse::PMULUDQ, 1);
    }

    #[test]
    fn constant_operands_with_clear_high_halves_multiply_with_pmuludq() {
        // The xxh3 scramble: `_mm_mul_epu32(x, _mm_set1_epi32(PRIME32_1))`.
        let insts = f128(&format!("  m = vconst {MASK}\n  x = vband.i64x2 a, m\n  k = vconst 0x9e3779b1, 0x9e3779b1\n  r = vimul.i64x2 x, k"));
        assert_eq!((count(&insts, sse::PMULUDQ), count(&insts, sse::PAND), scalarized(&insts)), (1, 0, false), "{insts:#?}");
        let insts = f128(&format!("  m = vconst {MASK}\n  x = vband.i64x2 a, m\n  s = iconst.i64 7\n  k = splat.i64x2 s\n  r = vimul.i64x2 k, x"));
        assert_eq!((count(&insts, sse::PMULUDQ), count(&insts, sse::PAND), scalarized(&insts)), (1, 0, false), "{insts:#?}");
        let insts = f256(&format!(
            "  h = vconst {MASK}\n  m = vconcat h, h\n  x = vband.i64x4 a, m\n  lo = vconst 0x9e3779b1, 1\n  hi = vconst 0xffffffff, 0\n  \
             k = vconcat lo, hi\n  r = vimul.i64x4 x, k"
        ));
        assert_eq!((count(&insts, sse::PMULUDQ), count(&insts, sse::PAND), scalarized(&insts)), (1, 0, false), "{insts:#?}");
        // One set bit in a high half, and the product needs all 64 bits: three (`lower_mul64`).
        let insts = f128(&format!("  m = vconst {MASK}\n  x = vband.i64x2 a, m\n  k = vconst 0x9e3779b1, 0x100000000\n  r = vimul.i64x2 x, k"));
        assert_eq!((count(&insts, sse::PMULUDQ), scalarized(&insts)), (3, false), "{insts:#?}");
    }

    #[test]
    fn narrower_masks_stay_and_still_multiply_with_pmuludq() {
        // `x & 0xffff` fits in 32 bits, and the `and` changes the low halves.
        let insts = f128(&format!("  m = vconst {MASK}\n  n = vconst 0xffff, 0xffff\n  x = vband.i64x2 a, n\n  y = vband.i64x2 b, m\n  r = vimul.i64x2 x, y"));
        assert_eq!((count(&insts, sse::PMULUDQ), count(&insts, sse::PAND), scalarized(&insts)), (1, 1, false), "{insts:#?}");
        let insts = f256(&format!(
            "  h = vconst {MASK}\n  m = vconcat h, h\n  l = vconst 0xffff, 0xff\n  n = vconcat l, h\n  x = vband.i64x4 a, n\n  \
             y = vband.i64x4 b, m\n  r = vimul.i64x4 x, y"
        ));
        assert_eq!((count(&insts, sse::PMULUDQ), count(&insts, sse::PAND), scalarized(&insts)), (1, 1, false), "{insts:#?}");
    }

    #[test]
    fn a_mask_with_another_use_stays_for_it_alone() {
        let insts = f128(&format!("  m = vconst {MASK}\n  x = vband.i64x2 a, m\n  y = vband.i64x2 b, m\n  p = vimul.i64x2 x, y\n  r = viadd.i64x2 p, x"));
        assert_eq!((count(&insts, sse::PMULUDQ), count(&insts, sse::PAND), scalarized(&insts)), (1, 1, false), "{insts:#?}");
    }

    #[test]
    fn high_halves_shifted_down_multiply_with_pmuludq() {
        for shift in [32, 33, 63, 96] {
            let insts = f128(&format!(
                "  m = vconst {MASK}\n  n = vconst {shift}, {shift}\n  x = vushr.i64x2 a, n\n  y = vband.i64x2 b, m\n  r = vimul.i64x2 x, y"
            ));
            assert_eq!((count(&insts, sse::PMULUDQ), count(&insts, sse::PAND), scalarized(&insts)), (1, 0, false), "{shift}: {insts:#?}");
            let shifts = insts.iter().filter(|i| matches!(i, MInst::VShiftImm { op: sse::PSHIFTQ, ext: 2, .. })).count();
            assert_eq!(shifts, 1, "{shift}: {insts:#?}");
        }
        // 31 bits down leaves 33, and a count of 64 is one of 0: the full product.
        for shift in [31, 64] {
            let insts = f128(&format!(
                "  m = vconst {MASK}\n  n = vconst {shift}, {shift}\n  x = vushr.i64x2 a, n\n  y = vband.i64x2 b, m\n  r = vimul.i64x2 x, y"
            ));
            assert_eq!((count(&insts, sse::PMULUDQ), scalarized(&insts)), (3, false), "{shift}: {insts:#?}");
        }
        let insts = f256(&format!(
            "  h = vconst {MASK}\n  m = vconcat h, h\n  s = iconst.i64 32\n  n = splat.i64x4 s\n  x = vushr.i64x4 a, n\n  \
             y = vband.i64x4 b, m\n  r = vimul.i64x4 x, y"
        ));
        assert_eq!((count(&insts, sse::PMULUDQ), count(&insts, sse::PAND), scalarized(&insts)), (1, 0, false), "{insts:#?}");
    }

    #[test]
    fn the_xxh3_round_keeps_its_shuffle_and_drops_both_masks() {
        // `_mm_mul_epu32(k, _mm_shuffle_epi32(k, 0x31))`: the low halves of
        // the second operand are the high halves of the first.
        let insts = f128(&format!(
            "  k = vbxor.i64x2 a, b\n  hi = shuffle k, k, [4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 0, 1, 2, 3]\n  m = vconst {MASK}\n  \
             x = vband.i64x2 k, m\n  y = vband.i64x2 hi, m\n  r = vimul.i64x2 x, y"
        ));
        assert_eq!((count(&insts, sse::PMULUDQ), count(&insts, sse::PAND), scalarized(&insts)), (1, 0, false), "{insts:#?}");
        assert_eq!(insts.iter().filter(|i| matches!(i, MInst::VUnImm { op: sse::PSHUFD, imm: 0x31, .. })).count(), 1, "{insts:#?}");
        assert!(!insts.iter().any(|i| matches!(i, MInst::VConst { .. })), "{insts:#?}");
    }

    #[test]
    fn mul_epi32_is_one_pmuldq() {
        // `_mm_mul_epi32(a, b)`: stdarch truncates to `i32x2` and sign-extends back.
        const SEXT: &str = "[0, 1, 2, 3, 8, 9, 10, 11, 0, 1, 2, 3, 8, 9, 10, 11]";
        const DUP: &str = "[0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7]";
        let insts = f128(&format!(
            "  n = vconst 32, 32\n  a1 = shuffle a, a, {SEXT}\n  a2 = shuffle a1, a1, {DUP}\n  x = vsshr.i64x2 a2, n\n  \
             b1 = shuffle b, b, {SEXT}\n  b2 = shuffle b1, b1, {DUP}\n  y = vsshr.i64x2 b2, n\n  r = vimul.i64x2 x, y"
        ));
        assert_only_mul(&insts, sse::PMULDQ, 1);
        // `_mm256_mul_epi32(a, b)`.
        const LOW: &str = "[0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27]";
        let insts = f256(&format!(
            "  al = vhalf.lo a\n  ah = vhalf.hi a\n  a1 = shuffle al, ah, {LOW}\n  x = call @__forge_x86_vpmovsxdq_256(a1)\n  \
             bl = vhalf.lo b\n  bh = vhalf.hi b\n  b1 = shuffle bl, bh, {LOW}\n  y = call @__forge_x86_vpmovsxdq_256(b1)\n  r = vimul.i64x4 x, y"
        ));
        assert_only_mul(&insts, sse::PMULDQ, 1);
    }

    #[test]
    fn sign_extended_lanes_multiply_with_pmuldq() {
        // High halves shifted down arithmetically: `psrlq` moves them where
        // `pmuldq` reads, in place of two lane-by-lane `sar`.
        let insts = f128("  n = vconst 32, 32\n  x = vsshr.i64x2 a, n\n  y = vsshr.i64x2 b, n\n  r = vimul.i64x2 x, y");
        assert_eq!((count(&insts, sse::PMULDQ), scalarized(&insts)), (1, false), "{insts:#?}");
        assert_eq!(insts.iter().filter(|i| matches!(i, MInst::VShiftImm { op: sse::PSHIFTQ, ext: 2, amt: 32, .. })).count(), 2, "{insts:#?}");
        // Constants that are an `i32`, negative ones too.
        let insts = f128("  n = vconst 32, 32\n  x = vsshr.i64x2 a, n\n  k = vconst 0xffffffff80000000, 0x7fffffff\n  r = vimul.i64x2 x, k");
        assert_eq!((count(&insts, sse::PMULDQ), scalarized(&insts)), (1, false), "{insts:#?}");
        let insts = f256(
            "  al = vhalf.lo a\n  x = call @__forge_x86_vpmovsxdq_256(al)\n  lo = vconst 0xffffffffffffffff, 5\n  \
             hi = vconst 0xffffffff80000000, 0x7fffffff\n  k = vconcat lo, hi\n  r = vimul.i64x4 x, k",
        );
        assert_eq!((count(&insts, sse::PMULDQ), scalarized(&insts)), (1, false), "{insts:#?}");
        // `0x80000000` is a `u32` and no `i32`: neither multiply has both operands, the full product it is.
        let insts = f128("  n = vconst 32, 32\n  x = vsshr.i64x2 a, n\n  k = vconst 0x80000000, 1\n  r = vimul.i64x2 x, k");
        assert_eq!((count(&insts, sse::PMULDQ), count(&insts, sse::PMULUDQ)), (0, 3), "{insts:#?}");
    }

    #[test]
    fn full_64_bit_multiplies_keep_every_bit() {
        // Nothing known about the high halves: three 32-bit multiplies,
        // `al bl + ((ah bl + al bh) << 32)` (`lower_mul64`), no lane-by-lane `imul`.
        let insts = f128("  r = vimul.i64x2 a, b");
        assert_eq!((count(&insts, sse::PMULUDQ), count(&insts, sse::PMULDQ), scalarized(&insts)), (3, 0, false), "{insts:#?}");
        // One operand alone is not enough for one.
        let insts = f128(&format!("  m = vconst {MASK}\n  x = vband.i64x2 a, m\n  r = vimul.i64x2 x, b"));
        assert_eq!((count(&insts, sse::PMULUDQ), count(&insts, sse::PMULDQ), scalarized(&insts)), (3, 0, false), "{insts:#?}");
        let insts = f256("  r = vimul.i64x4 a, b");
        assert_eq!((count(&insts, sse::PMULUDQ), count(&insts, sse::PMULDQ), scalarized(&insts)), (3, 0, false), "{insts:#?}");
    }

    #[test]
    fn baseline_and_avx2_full_qword_multiply_stays_packed() {
        let sse_v128 = f128("  r = vimul.i64x2 a, b");
        let avx2_v128 = lower("func @f(v128, v128) -> v128 export target_features \"avx2\" {\nblock0(a: v128, b: v128):\n  r = vimul.i64x2 a, b\n  return r\n}\n");
        let v256 = f256("  r = vimul.i64x4 a, b");
        for insts in [&sse_v128, &avx2_v128, &v256] {
            assert_eq!((count(insts, sse::PMULUDQ), count(insts, sse::PMULLD), scalarized(insts)), (3, 0, false), "{insts:#?}");
        }
    }

    #[test]
    fn split_rounded_average_selects_pavg_for_unsigned_bytes_and_words() {
        for (shape, one, lower, op) in [
            ("i8x16", 0x0101_0101_0101_0101u64, f128 as fn(&str) -> Vec<MInst>, sse::PAVGB),
            ("i16x8", 0x0001_0001_0001_0001u64, f128, sse::PAVGW),
            ("i8x32", 0x0101_0101_0101_0101u64, f256, sse::PAVGB),
            ("i16x16", 0x0001_0001_0001_0001u64, f256, sse::PAVGW),
        ] {
            let is_wide = shape.ends_with("x32") || shape == "i16x16";
            let constant = |name: &str, n: u64| {
                if is_wide {
                    format!("  {name}h = vconst {n}, {n}\n  {name} = vconcat {name}h, {name}h")
                } else {
                    format!("  {name} = vconst {n}, {n}")
                }
            };
            let body = format!(
                "{}\n{}\n  x = vbxor.{shape} b, a\n  c = vband.{shape} a, b\n  h = vushr.{shape} x, one\n  p = vband.{shape} one, x",
                constant("one", one), constant("two", one * 2)
            );
            for (x, y, z) in [("h", "c", "p"), ("p", "h", "c"), ("c", "p", "h")] {
                let code = format!("{body}\n  s = viadd.{shape} {x}, {y}\n  r = viadd.{shape} {z}, s");
                let insts = lower(&code);
                assert_eq!(count(&insts, op), 1, "{insts:#?}");
                assert_eq!(count(&insts, sse::PXOR), 0, "{insts:#?}");
                assert_eq!(count(&insts, sse::PAND), 0, "{insts:#?}");
                let masked = code.replace("  h =", &format!("  k = vband.{shape} one, one\n  h ="))
                    .replace("x, one", "x, k");
                assert_eq!(count(&lower(&masked), op), 1, "{masked}");
                for wrong in [
                    code.replace("x, one", "x, two"),
                    code.replace("one, x", "two, x"),
                    code.replace("a, b", "a, a"),
                    code.replace("vushr", "vsshr"),
                ] {
                    assert_eq!(count(&lower(&wrong), op), 0, "{wrong}");
                }
            }
        }
    }

    #[test]
    fn narrow_qword_evex_checked_by_width_and_features() {
        for (width, lanes, len) in [(128, 2, VecLen::L128), (256, 4, VecLen::L256)] {
            for (ir, mnemonic, needs_dq) in [
                ("vimul", "vpmullq", true),
                ("vsmin", "vpminsq", false),
                ("vsmax", "vpmaxsq", false),
                ("vumin", "vpminuq", false),
                ("vumax", "vpmaxuq", false),
            ] {
                for (features, expect) in [
                    ("avx2,avx512f,avx512vl,avx512dq", true),
                    ("avx2,avx512f,avx512vl", !needs_dq),
                    ("avx2,avx512f,avx512dq", false),
                    ("avx2", false),
                ] {
                    let insts = lower(&format!(
                        "func @f(v{width}, v{width}) -> v{width} export target_features \"{features}\" {{\n\
                         block0(a: v{width}, b: v{width}):\n  r = {ir}.i64x{lanes} a, b\n  return r\n}}\n"
                    ));
                    let count = insts.iter().filter(|inst| {
                        matches!(inst, MInst::Evex { op, ll, .. } if op.name == mnemonic && *ll == len)
                    }).count();
                    assert_eq!(count, usize::from(expect), "{ir}.i64x{lanes} {features}: {insts:#?}");
                    if expect || ir != "vimul" {
                        assert!(
                            !scalarized(&insts),
                            "{ir}.i64x{lanes} {features}: {insts:#?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn byte_multiply_is_two_pmullw() {
        // The even and the odd bytes, never lane by lane.
        for insts in [f128("  r = vimul.i8x16 a, b"), f128("  r = vimul.i8x16 a, a"), f256("  r = vimul.i8x32 a, b")] {
            assert_eq!(count(&insts, sse::PMULLW), 2, "{insts:#?}");
            assert_eq!((count(&insts, sse::PAND), count(&insts, sse::PANDN), count(&insts, sse::POR)), (1, 1, 1), "{insts:#?}");
            assert!(!scalarized(&insts), "{insts:#?}");
        }
        // Without AVX2 a 256-bit multiply is two of the 128-bit ones.
        let m = forge_ir::parse::parse_module(
            "func @f(v256, v256) -> v256 export target_features \"avx\" {\nblock0(a: v256, b: v256):\n  r = vimul.i8x32 a, b\n  return r\n}\n",
        )
        .unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        let mut c = LowerCtx { avx: true, ymm: true, ..Default::default() };
        Lower { f, decls: &m.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        assert_eq!(count(&c.insts, sse::PMULLW), 4, "{:#?}", c.insts);
        assert!(!scalarized(&c.insts), "{:#?}", c.insts);
    }

    /// The `ptest`s of `insts` (`(wide, count)`), and whether any vector
    /// lane still reaches a general register.
    fn ptests(insts: &[MInst]) -> (usize, usize, bool) {
        let n = |w: bool| insts.iter().filter(|i| matches!(i, MInst::VTest { op: sse::PTEST, wide, .. } if *wide == w)).count();
        let lanes = insts.iter().any(|i| matches!(i, MInst::XmmToGpr { .. } | MInst::VExtr { .. } | MInst::VHalfHi { .. }));
        (n(false), n(true), lanes)
    }

    /// A function of `params` testing `x == 0` (`cmp` empty: `brif x`, so
    /// `x != 0`) after `body`.
    fn zero_test(params: &str, features: &str, body: &str, cmp: &str) -> Vec<MInst> {
        let names: Vec<&str> = ["a", "b"][..params.split(',').count()].to_vec();
        let test = if cmp.is_empty() {
            "  brif x, block1, block2\nblock1:\n  one = iconst.i32 1\n  return one\nblock2:\n  zero = iconst.i32 0\n  return zero\n".to_string()
        } else {
            format!("  z = iconst.{} 0\n  c = icmp {cmp} x, z\n  r = uext.i32 c\n  return r\n", if body.contains("vreduce_umax.i8") { "i8" } else { "i64" })
        };
        let args: Vec<String> = params.split(',').map(str::trim).zip(&names).map(|(t, n)| format!("{n}: {t}")).collect();
        lower(&format!("func @f({params}) -> i32 export{features} {{\nblock0({}):\n{body}\n{test}}}\n", args.join(", ")))
    }

    #[test]
    fn zero_tests_of_all_bits_are_ptest() {
        let lanes = "  l0 = extractlane.i64x2 v, 0\n  l1 = extractlane.i64x2 v, 1\n  x = bor l1, l0";
        for cmp in ["eq", "ne", ""] {
            // `_mm_testz_si128(a, b)`, `_mm_testc_si128(a, b)`, a plain vector.
            for pre in ["  v = vband.i64x2 a, b", "  n = vbnot.i64x2 a\n  v = vband.i64x2 b, n", "  v = vbxor.i32x4 a, b"] {
                let insts = zero_test("v128, v128", "", &format!("{pre}\n{lanes}"), cmp);
                assert_eq!(ptests(&insts), (1, 0, false), "{pre} {cmp}\n{insts:#?}");
                // `ptest` does the AND (and the NOT) itself.
                assert_eq!(count(&insts, sse::PAND) + count(&insts, sse::PXOR) + count(&insts, sse::PANDN), usize::from(pre.contains("vbxor")), "{insts:#?}");
            }
            // `simd_reduce_any`.
            let insts = zero_test("v128", "", "  x = vreduce_umax.i8x16 a", cmp);
            assert_eq!(ptests(&insts), (1, 0, false), "{cmp}\n{insts:#?}");
            // `_mm256_testz_si256(v, v)` as the AVX2 memchr loop has it: the
            // halves ORed, then the lanes.
            let insts = zero_test("v256", " target_features \"avx2\"", &format!("  lo = vhalf.lo a\n  hi = vhalf.hi a\n  v = vbor.i64x2 hi, lo\n{lanes}"), cmp);
            assert_eq!(ptests(&insts), (0, 1, false), "{cmp}\n{insts:#?}");
            assert_eq!(count(&insts, sse::POR), 0, "{insts:#?}");
        }
        // Not every bit: two lanes of one vector and one of another.
        let insts = zero_test("v128, v128", "", "  l0 = extractlane.i64x2 a, 0\n  l1 = extractlane.i64x2 b, 1\n  x = bor l0, l1", "eq");
        assert_eq!(ptests(&insts).0, 0, "{insts:#?}");
        let insts = zero_test("v128", "", "  l0 = extractlane.i64x2 a, 1\n  l1 = extractlane.i64x2 a, 1\n  x = bor l0, l1", "eq");
        assert_eq!(ptests(&insts).0, 0, "{insts:#?}");
    }

    #[test]
    fn ptest_requires_a_full_zero_comparison_mask() {
        let test = |lanes: &str, mask: &str, cmp: &str, scalar: &str, expected: u64, shared: bool| {
            let wide = VecShape::from_name(lanes).unwrap().bits() == 256;
            let (ty, zero) = if wide { ("v256", "vconcat h, h") } else { ("v128", "vconst 0, 0") };
            let ret = if shared { "r = bxor bit, m\n  return r" } else { "return bit" };
            lower(&format!("func @f({ty}) -> i32 export {{
block0(a: {ty}):
  h = vconst 0, 0
  z = {zero}
  v = vicmp.{lanes} {cmp} z, a
  m = vbitmask.{mask} v
  k = iconst.i32 {expected}
  c = icmp {scalar} m, k
  bit = uext.i32 c
  {ret}
}}"))
        };
        for (shape, all, counts) in [("i8x32", 0xffff_ffff, (0, 1, false)), ("i16x8", 255, (1, 0, false))] {
            for (cmp, expected) in [("eq", all), ("ne", 0)] {
                for (scalar, cc) in [("eq", Cc::E), ("ne", Cc::Ne)] {
                    let insts = test(shape, shape, cmp, scalar, expected, false);
                    assert_eq!(ptests(&insts), counts, "{insts:#?}");
                    assert!(insts.iter().any(|i| matches!(i, MInst::Setcc { cc: got, .. } if *got == cc)), "{insts:#?}");
                }
            }
            for (cmp, expected, shared) in [("eq", all - 1, false), ("ne", all, false), ("eq", all, true)] {
                let insts = test(shape, shape, cmp, "eq", expected, shared);
                assert_eq!(ptests(&insts), (0, 0, false), "{insts:#?}");
            }
        }
        let mixed = test("i8x32", "i16x16", "eq", "eq", 65535, false);
        assert_eq!(ptests(&mixed).0 + ptests(&mixed).1, 0, "{mixed:#?}");
    }

    /// `vreduce_{op}.{shape}` of the argument (`v256` under AVX2).
    fn reduce(op: &str, shape: &str) -> Vec<MInst> {
        let s = VecShape::from_name(shape).unwrap();
        let (vt, feat) = if s.bits() == 256 { ("v256", " target_features \"avx2\"") } else { ("v128", "") };
        lower(&format!("func @f({vt}) -> {} export{feat} {{\nblock0(a: {vt}):\n  r = vreduce_{op}.{shape} a\n  return r\n}}\n", s.lane_ty()))
    }

    fn n(insts: &[MInst], f: impl Fn(&MInst) -> bool) -> usize {
        insts.iter().filter(|i| f(i)).count()
    }

    #[test]
    fn unsigned_word_minimum_uses_phminpos_with_safe_memory_operand() {
        for (features, flags, folded) in [("avx2", "", true), ("avx2", "volatile ", false), ("sse2", "", false)] {
            let src = format!(
                "func @words(i64) -> i16 export target_features \"{features}\" {{\n\
                 block0(p: i64):\n  v = load.v128 {flags}p\n  r = vreduce_umin.i16x8 v\n  return r\n}}"
            );
            let insts = lower(&src);
            assert_eq!(n(&insts, |i| matches!(i, MInst::VUnMem { op: sse::PHMINPOSUW, .. })), usize::from(folded), "{insts:?}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::VUn { op: sse::PHMINPOSUW, .. })), usize::from(features == "avx2" && !folded), "{insts:?}");
        }
    }

    #[test]
    fn integer_reductions_fold_halves() {
        let pshufd = |i: &MInst| matches!(i, MInst::VUnImm { op: sse::PSHUFD, .. });
        let shift = |i: &MInst| matches!(i, MInst::VShiftImm { .. });
        let extr = |i: &MInst| matches!(i, MInst::VExtr { lane: 0, .. });
        // (op, shape, vector op, its count, pshufd, shifts)
        for (op, shape, vop, ops, shufs, shifts) in [
            ("iadd", "i32x4", sse::PADDD, 2, 2, 0),
            ("iadd", "i64x2", sse::PADDQ, 1, 1, 0),
            ("iadd", "i16x8", sse::PADDW, 3, 2, 1),
            ("umax", "i16x8", sse::PMAXUW, 3, 2, 1),
            ("smin", "i8x16", sse::PMINSB, 4, 2, 2),
            ("smax", "i32x4", sse::PMAXSD, 2, 2, 0),
            ("umin", "i8x16", sse::PMINUB, 4, 2, 2),
            // The high half folded first, then as the 128-bit shape.
            ("iadd", "i32x8", sse::PADDD, 3, 2, 0),
            ("umax", "i8x32", sse::PMAXUB, 5, 2, 2),
        ] {
            let insts = reduce(op, shape);
            let what = format!("{op}.{shape}: {insts:#?}");
            assert_eq!(count(&insts, vop), ops, "{what}");
            assert_eq!(n(&insts, pshufd), shufs, "{what}");
            assert_eq!(n(&insts, shift), shifts, "{what}");
            // Lane 0 read once, no scalar operation on lanes.
            assert_eq!(n(&insts, extr), 1, "{what}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::VExtr { .. } | MInst::XmmToGpr { .. })), 1, "{what}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::Alu { .. } | MInst::Cmov { .. })), 0, "{what}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::VHalfHi { .. })), usize::from(VecShape::from_name(shape).unwrap().bits() == 256), "{what}");
        }
    }

    #[test]
    fn byte_sums_end_in_psadbw() {
        // The two halves added, then the eight low bytes summed at once.
        for shape in ["i8x16", "i8x32"] {
            let insts = reduce("iadd", shape);
            assert_eq!(n(&insts, |i| matches!(i, MInst::VPsadbwZero { wide256: false, .. })), 1, "{insts:#?}");
            assert_eq!(count(&insts, sse::PADDB), if shape == "i8x32" { 2 } else { 1 }, "{insts:#?}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::VShiftImm { .. })), 0, "{insts:#?}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::VExtr { lane: 0, size: 0, .. })), 1, "{insts:#?}");
        }
    }

    #[test]
    fn float_minmax_reductions_fold_halves() {
        let pshufd = |i: &MInst| matches!(i, MInst::VUnImm { op: sse::PSHUFD, .. });
        // (op, shape, vector op, vector op count, pshufd count)
        for (op, shape, vop, ops, shufs) in [
            ("fmin", "f32x4", sse::MINPS, 4, 2),
            ("fmax", "f32x4", sse::MAXPS, 4, 2),
            ("fmin", "f64x2", sse::MINPD, 2, 1),
            ("fmax", "f64x2", sse::MAXPD, 2, 1),
            ("fmin", "f32x8", sse::MINPS, 6, 2),
            ("fmax", "f32x8", sse::MAXPS, 6, 2),
            ("fmin", "f64x4", sse::MINPD, 4, 1),
            ("fmax", "f64x4", sse::MAXPD, 4, 1),
        ] {
            let insts = reduce(op, shape);
            let what = format!("{op}.{shape}: {insts:#?}");
            assert_eq!(count(&insts, vop), ops, "{what}");
            assert_eq!(n(&insts, pshufd), shufs, "{what}");
            // No scalar lane-by-lane min/max fallback: only the final
            // scalar return moves, and no integer lane extraction.
            assert_eq!(n(&insts, |i| matches!(i, MInst::FMinMax { .. })), 0, "{what}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::VExtr { .. } | MInst::XmmToGpr { .. })), 0, "{what}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::Alu { .. } | MInst::Cmov { .. } | MInst::FCmov { .. })), 0, "{what}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::FMov { .. })), 2, "{what}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::VHalfHi { .. })), usize::from(VecShape::from_name(shape).unwrap().bits() == 256), "{what}");
        }
    }

    #[test]
    fn reductions_without_a_lane_operation_stay_lane_by_lane() {
        // Float addition is not associative (rounding and NaNs): keep its
        // left-to-right order instead of folding halves.
        let insts = reduce("fadd", "f32x4");
        assert_eq!(count(&insts, sse::ADDPS), 0, "{insts:#?}");
        assert_eq!(count(&insts, sse::ADDSS), 3, "{insts:#?}");
        let insts = reduce("fadd", "f64x2");
        assert_eq!(count(&insts, sse::ADDPD), 0, "{insts:#?}");
        assert_eq!(count(&insts, sse::ADDSD), 1, "{insts:#?}");
    }

    #[test]
    fn qword_minmax_lowers_in_registers_without_avx512vl() {
        for op in ["smin", "smax", "umin", "umax"] {
            let unsigned = op.starts_with('u');
            // Baseline SSE4.2 (`i64x2`): pcmpgtq + pblendvb (+ 2x pxor for unsigned), zero spills.
            let sse = f128(&format!("  r = v{op}.i64x2 a, b"));
            assert!(!scalarized(&sse), "sse {op}: {sse:#?}");
            assert_eq!(count(&sse, sse::PCMPGTQ), 1, "sse {op}: {sse:#?}");
            assert_eq!(
                n(&sse, |i| matches!(i, MInst::PBlendvb { .. })),
                1,
                "sse {op}: {sse:#?}"
            );
            assert_eq!(
                count(&sse, sse::PXOR),
                if unsigned { 2 } else { 0 },
                "sse {op}: {sse:#?}"
            );

            // AVX (`i64x2`): vpcmpgtq + 128-bit vpblendvb, zero spills.
            let avx = lower(&format!(
                "func @f(v128, v128) -> v128 export target_features \"avx\" {{\nblock0(a: v128, b: v128):\n  r = v{op}.i64x2 a, b\n  return r\n}}\n"
            ));
            assert!(!scalarized(&avx), "avx {op}: {avx:#?}");
            assert_eq!(count(&avx, sse::PCMPGTQ), 1, "avx {op}: {avx:#?}");
            assert_eq!(
                n(&avx, |i| matches!(
                    i,
                    MInst::VexBlendv {
                        op: sse::VPBLENDVB,
                        wide: false,
                        ..
                    }
                )),
                1,
                "avx {op}: {avx:#?}"
            );
            assert_eq!(
                count(&avx, sse::PXOR),
                if unsigned { 2 } else { 0 },
                "avx {op}: {avx:#?}"
            );

            // AVX2 (`i64x4`): 256-bit vpcmpgtq + vpblendvb (+ 2x vpxor for unsigned), zero spills.
            let avx2 = f256(&format!("  r = v{op}.i64x4 a, b"));
            assert!(!scalarized(&avx2), "avx2 {op}: {avx2:#?}");
            assert_eq!(
                n(&avx2, |i| matches!(
                    i,
                    MInst::VexAlu256 {
                        op: sse::PCMPGTQ,
                        ..
                    }
                )),
                1,
                "avx2 {op}: {avx2:#?}"
            );
            assert_eq!(
                n(&avx2, |i| matches!(
                    i,
                    MInst::VexBlendv256 {
                        op: sse::VPBLENDVB,
                        ..
                    }
                )),
                1,
                "avx2 {op}: {avx2:#?}"
            );
            assert_eq!(
                n(&avx2, |i| matches!(
                    i,
                    MInst::VexAlu256 { op: sse::PXOR, .. }
                )),
                if unsigned { 2 } else { 0 },
                "avx2 {op}: {avx2:#?}"
            );

            // Reductions fold in registers with one lane extraction and zero spills.
            let red128 = reduce(op, "i64x2");
            assert!(!scalarized(&red128), "red128 {op}: {red128:#?}");
            assert_eq!(count(&red128, sse::PCMPGTQ), 1, "red128 {op}: {red128:#?}");
            assert_eq!(
                n(&red128, |i| matches!(i, MInst::PBlendvb { .. })),
                1,
                "red128 {op}: {red128:#?}"
            );
            assert_eq!(
                n(&red128, |i| matches!(i, MInst::VExtr { lane: 0, .. })),
                1,
                "red128 {op}: {red128:#?}"
            );

            let red256 = reduce(op, "i64x4");
            assert!(!scalarized(&red256), "red256 {op}: {red256:#?}");
            assert_eq!(count(&red256, sse::PCMPGTQ), 2, "red256 {op}: {red256:#?}");
            assert_eq!(
                n(&red256, |i| matches!(
                    i,
                    MInst::VexBlendv {
                        op: sse::VPBLENDVB,
                        wide: false,
                        ..
                    }
                )),
                2,
                "red256 {op}: {red256:#?}"
            );
            assert_eq!(
                n(&red256, |i| matches!(i, MInst::VExtr { lane: 0, .. })),
                1,
                "red256 {op}: {red256:#?}"
            );
        }
    }

    #[test]
    fn utof_f64x2_and_f64x4_lower_natively_without_spills() {
        let insts = f128("  r = vutof.f64x2 a");
        assert!(!scalarized(&insts), "{insts:#?}");
        assert_eq!(
            n(&insts, |i| matches!(
                i,
                MInst::VAluImm {
                    op: sse::PBLENDW,
                    imm: 0xCC,
                    ..
                }
            )),
            1,
            "{insts:#?}"
        );
        assert_eq!(
            n(&insts, |i| matches!(
                i,
                MInst::VShiftImm {
                    op: sse::PSHIFTQ,
                    ext: 2,
                    amt: 32,
                    ..
                }
            )),
            1,
            "{insts:#?}"
        );
        assert_eq!(count(&insts, sse::SUBPD), 1, "{insts:#?}");
        assert_eq!(count(&insts, sse::ADDPD), 1, "{insts:#?}");

        let insts = f256("  r = vutof.f64x4 a");
        assert!(!scalarized(&insts), "{insts:#?}");
        assert_eq!(
            n(&insts, |i| matches!(
                i,
                MInst::VexAluImm256 {
                    op: sse::PBLENDW,
                    imm: 0xCC,
                    ..
                }
            )),
            1,
            "{insts:#?}"
        );
        assert_eq!(
            n(&insts, |i| matches!(
                i,
                MInst::VexShiftImm256 {
                    op: sse::PSHIFTQ,
                    ext: 2,
                    amt: 32,
                    ..
                }
            )),
            1,
            "{insts:#?}"
        );
        assert_eq!(
            n(&insts, |i| matches!(
                i,
                MInst::VexAlu256 { op: sse::SUBPD, .. }
            )),
            1,
            "{insts:#?}"
        );
        assert_eq!(
            n(&insts, |i| matches!(
                i,
                MInst::VexAlu256 { op: sse::ADDPD, .. }
            )),
            1,
            "{insts:#?}"
        );
    }

    #[test]
    fn u8_to_u64_pairwise_widening_sum_lowers_to_psadbw() {
        let src = r#"
func @f(v128) -> v128 export {
block0(v: v128):
  m8 = vconst 0x00ff00ff00ff00ff, 0x00ff00ff00ff00ff
  s8 = vconst 0x0008000800080008, 0x0008000800080008
  e16 = vband.i16x8 v, m8
  o16 = vushr.i16x8 v, s8
  w16 = viadd.i16x8 e16, o16
  m16 = vconst 0x0000ffff0000ffff, 0x0000ffff0000ffff
  s16 = vconst 0x0000001000000010, 0x0000001000000010
  e32 = vband.i32x4 w16, m16
  o32 = vushr.i32x4 w16, s16
  w32 = viadd.i32x4 e32, o32
  m32 = vconst 0x00000000ffffffff, 0x00000000ffffffff
  s32 = vconst 0x0000000000000020, 0x0000000000000020
  e64 = vband.i64x2 w32, m32
  o64 = vushr.i64x2 w32, s32
  w64 = viadd.i64x2 e64, o64
  return w64
}
"#;
        let insts = lower(src);
        assert_eq!(n(&insts, |i| matches!(i, MInst::VPsadbwZero { wide256: false, .. })), 1, "{insts:#?}");
        assert_eq!(count(&insts, sse::PAND), 0, "{insts:#?}");
        assert_eq!(n(&insts, |i| matches!(i, MInst::VShiftImm { .. })), 0, "{insts:#?}");

        let src256 = r#"
func @f(v256) -> v256 export target_features "avx2" {
block0(v: v256):
  m8h = vconst 0x00ff00ff00ff00ff, 0x00ff00ff00ff00ff
  m8 = vconcat m8h, m8h
  s8h = vconst 0x0008000800080008, 0x0008000800080008
  s8 = vconcat s8h, s8h
  e16 = vband.i16x16 v, m8
  o16 = vushr.i16x16 v, s8
  w16 = viadd.i16x16 e16, o16
  m16h = vconst 0x0000ffff0000ffff, 0x0000ffff0000ffff
  m16 = vconcat m16h, m16h
  s16h = vconst 0x0000001000000010, 0x0000001000000010
  s16 = vconcat s16h, s16h
  e32 = vband.i32x8 w16, m16
  o32 = vushr.i32x8 w16, s16
  w32 = viadd.i32x8 e32, o32
  m32h = vconst 0x00000000ffffffff, 0x00000000ffffffff
  m32 = vconcat m32h, m32h
  s32h = vconst 0x0000000000000020, 0x0000000000000020
  s32 = vconcat s32h, s32h
  e64 = vband.i64x4 w32, m32
  o64 = vushr.i64x4 w32, s32
  w64 = viadd.i64x4 e64, o64
  return w64
}
"#;
        let insts = lower(src256);
        assert_eq!(n(&insts, |i| matches!(i, MInst::VPsadbwZero { wide256: true, .. })), 1, "{insts:#?}");
        assert_eq!(count(&insts, sse::PAND), 0, "{insts:#?}");
        assert!(!scalarized(&insts), "{insts:#?}");
    }

    #[test]
    fn utof_f32x4_and_f32x8_lower_natively_with_nonneg_fast_path() {
        // General unsigned u32 -> f32 splits into 2x CVTDQ2PS + MULPS + ADDPS, never scalarized.
        let insts = f128("  r = vutof.f32x4 a");
        assert!(!scalarized(&insts), "{insts:#?}");
        assert_eq!(n(&insts, |i| matches!(i, MInst::VUn { op: sse::CVTDQ2PS, .. })), 2, "{insts:#?}");
        assert_eq!(count(&insts, sse::MULPS), 1, "{insts:#?}");
        assert_eq!(count(&insts, sse::ADDPS), 1, "{insts:#?}");

        let insts = f256("  r = vutof.f32x8 a");
        assert!(!scalarized(&insts), "{insts:#?}");
        assert_eq!(n(&insts, |i| matches!(i, MInst::VexUn256 { op: sse::CVTDQ2PS, .. })), 2, "{insts:#?}");
        assert_eq!(n(&insts, |i| matches!(i, MInst::VexAlu256 { op: sse::MULPS, .. })), 1, "{insts:#?}");
        assert_eq!(n(&insts, |i| matches!(i, MInst::VexAlu256 { op: sse::ADDPS, .. })), 1, "{insts:#?}");

        // When bit 31 is proven 0 (e.g. shifted right by >= 1 or masked with <= 0x7fff_ffff),
        // u32 -> f32 collapses to a single CVTDQ2PS / VCVTDQ2PS.
        let insts = f128("  one = vconst 0x0000000100000001, 0x0000000100000001\n  x = vushr.i32x4 a, one\n  r = vutof.f32x4 x");
        assert!(!scalarized(&insts), "{insts:#?}");
        assert_eq!(n(&insts, |i| matches!(i, MInst::VUn { op: sse::CVTDQ2PS, .. })), 1, "{insts:#?}");
        assert_eq!(count(&insts, sse::MULPS), 0, "{insts:#?}");

        let insts = f256("  h = vconst 0x7fffffff7fffffff, 0x7fffffff7fffffff\n  m = vconcat h, h\n  x = vband.i32x8 a, m\n  r = vutof.f32x8 x");
        assert!(!scalarized(&insts), "{insts:#?}");
        assert_eq!(n(&insts, |i| matches!(i, MInst::VexUn256 { op: sse::CVTDQ2PS, .. })), 1, "{insts:#?}");
        assert_eq!(n(&insts, |i| matches!(i, MInst::VexAlu256 { op: sse::MULPS, .. })), 0, "{insts:#?}");
    }

    #[test]
    fn variable_and_constant_shifts_lower_natively_on_avx2_and_sse() {
        // 128-bit AVX2 per-lane variable shifts.
        for (op, shape, want) in [
            ("vishl", "i32x4", sse::VPSLLVD),
            ("vushr", "i32x4", sse::VPSRLVD),
            ("vsshr", "i32x4", sse::VPSRAVD),
            ("vishl", "i64x2", sse::VPSLLVQ),
            ("vushr", "i64x2", sse::VPSRLVQ),
        ] {
            let src = format!(
                "func @f(v128, v128) -> v128 export target_features \"avx2\" {{\nblock0(a: v128, b: v128):\n  r = {op}.{shape} a, b\n  return r\n}}\n"
            );
            let insts = lower(&src);
            assert!(!scalarized(&insts), "{op}.{shape}: {insts:#?}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::VAlu { op: o, .. } if *o == want)), 1, "{op}.{shape}: {insts:#?}");
        }

        // 256-bit AVX2 per-lane variable shifts.
        for (op, shape, want) in [
            ("vishl", "i32x8", sse::VPSLLVD),
            ("vushr", "i32x8", sse::VPSRLVD),
            ("vsshr", "i32x8", sse::VPSRAVD),
            ("vishl", "i64x4", sse::VPSLLVQ),
            ("vushr", "i64x4", sse::VPSRLVQ),
        ] {
            let insts = f256(&format!("  r = {op}.{shape} a, b"));
            assert!(!scalarized(&insts), "{op}.{shape}: {insts:#?}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::VexAlu256 { op: o, .. } if *o == want)), 1, "{op}.{shape}: {insts:#?}");
        }

        // Baseline SSE uniform runtime splat shifts use PSLLD/PSRLD/PSRAD, not scalarization.
        for (op, want) in [("vishl", sse::PSLLD), ("vushr", sse::PSRLD), ("vsshr", sse::PSRAD)] {
            let src = format!(
                "func @f(v128, i32) -> v128 export {{\nblock0(a: v128, s: i32):\n  sv = splat.i32x4 s\n  r = {op}.i32x4 a, sv\n  return r\n}}\n"
            );
            let insts = lower(&src);
            assert!(!scalarized(&insts), "{op}: {insts:#?}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::VAlu { op: o, .. } if *o == want)), 1, "{op}: {insts:#?}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::GprToXmm { .. })), 1, "{op}: {insts:#?}");
        }

        // Constant byte shifts lower to 16-bit shift + PAND mask on both 128-bit and AVX2 256-bit.
        for op in ["vishl", "vushr"] {
            let insts = f128(&format!("  c = vconst 0x0303030303030303, 0x0303030303030303\n  r = {op}.i8x16 a, c"));
            assert!(!scalarized(&insts), "i8x16 {op}: {insts:#?}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::VShiftImm { op: sse::PSHIFTW, amt: 3, .. })), 1, "{insts:#?}");
            assert_eq!(count(&insts, sse::PAND), 1, "{insts:#?}");

            let insts = f256(&format!("  h = vconst 0x0303030303030303, 0x0303030303030303\n  c = vconcat h, h\n  r = {op}.i8x32 a, c"));
            assert!(!scalarized(&insts), "i8x32 {op}: {insts:#?}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::VexShiftImm256 { op: sse::PSHIFTW, amt: 3, .. })), 1, "{insts:#?}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::VexAlu256 { op: sse::PAND, .. })), 1, "{insts:#?}");
        }
    }

    #[test]
    fn stride2_shufps_and_pmovzx_lower_natively_on_sse_and_avx2() {
        // Stride-2 dword deinterleave -> single SHUFPS (0x88 even, 0xdd odd).
        let insts = f128("  r = shuffle a, b, [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27]");
        assert_eq!(n(&insts, |i| matches!(i, MInst::VAluImm { op: sse::SHUFPS, imm: 0x88, .. })), 1, "{insts:#?}");
        let insts = f128("  r = shuffle a, b, [4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31]");
        assert_eq!(n(&insts, |i| matches!(i, MInst::VAluImm { op: sse::SHUFPS, imm: 0xdd, .. })), 1, "{insts:#?}");

        // Zero-extending shuffles [src, zero] -> PMOVZXBD / PMOVZXWD / PMOVZXBW.
        let insts = f128("  z = vconst 0, 0\n  r = shuffle a, z, [0, 16, 16, 16, 1, 16, 16, 16, 2, 16, 16, 16, 3, 16, 16, 16]");
        assert_eq!(n(&insts, |i| matches!(i, MInst::VUn { op: sse::PMOVZXBD, .. })), 1, "{insts:#?}");
        let insts = f128("  z = vconst 0, 0\n  r = shuffle a, z, [0, 1, 16, 16, 2, 3, 16, 16, 4, 5, 16, 16, 6, 7, 16, 16]");
        assert_eq!(n(&insts, |i| matches!(i, MInst::VUn { op: sse::PMOVZXWD, .. })), 1, "{insts:#?}");
        let insts = f128("  z = vconst 0, 0\n  r = shuffle a, z, [0, 16, 1, 16, 2, 16, 3, 16, 4, 16, 5, 16, 6, 16, 7, 16]");
        assert_eq!(n(&insts, |i| matches!(i, MInst::VUn { op: sse::PMOVZXBW, .. })), 1, "{insts:#?}");

        // AVX2 vconcat(lo_pmovzx, hi_pmovzx) fuses into a single 256-bit VPMOVZX*.
        let src_vpmovzxbd = r#"
func @f(v128) -> v256 export target_features "avx2" {
block0(a: v128):
  z = vconst 0, 0
  lo = shuffle a, z, [0, 16, 16, 16, 1, 16, 16, 16, 2, 16, 16, 16, 3, 16, 16, 16]
  hi = shuffle a, z, [4, 16, 16, 16, 5, 16, 16, 16, 6, 16, 16, 16, 7, 16, 16, 16]
  r = vconcat lo, hi
  return r
}
"#;
        let insts = lower(src_vpmovzxbd);
        assert_eq!(n(&insts, |i| matches!(i, MInst::VexUn256 { op: sse::PMOVZXBD, .. })), 1, "{insts:#?}");
        assert_eq!(n(&insts, |i| matches!(i, MInst::VConcat { .. })), 0, "{insts:#?}");

        let src_vpmovzxwd = r#"
func @f(v128) -> v256 export target_features "avx2" {
block0(a: v128):
  z = vconst 0, 0
  lo = shuffle a, z, [0, 1, 16, 16, 2, 3, 16, 16, 4, 5, 16, 16, 6, 7, 16, 16]
  hi = shuffle a, z, [8, 9, 16, 16, 10, 11, 16, 16, 12, 13, 16, 16, 14, 15, 16, 16]
  r = vconcat lo, hi
  return r
}
"#;
        let insts = lower(src_vpmovzxwd);
        assert_eq!(n(&insts, |i| matches!(i, MInst::VexUn256 { op: sse::PMOVZXWD, .. })), 1, "{insts:#?}");
        assert_eq!(n(&insts, |i| matches!(i, MInst::VConcat { .. })), 0, "{insts:#?}");
    }

    #[test]
    fn pmaddwd_requires_matching_products_of_both_signed_halves() {
        let body = r#"
  k = vconst 0x1000000010, 0x1000000010
  ax = vishl.i32x4 a, k
  bx = vishl.i32x4 b, k
  al = vsshr.i32x4 ax, k
  bl = vsshr.i32x4 bx, k
  ah = vsshr.i32x4 a, k
  bh = vsshr.i32x4 b, k
  lo = vimul.i32x4 al, bl
  hi = vimul.i32x4 bh, ah
  r = viadd.i32x4 hi, lo"#;
        let count = |s: &str| n(&f128(s), |i| matches!(i, MInst::VAlu { op: sse::PMADDWD, .. }));
        assert_eq!(count(body), 1);
        assert_eq!(count(&body.replace("hi, lo", "lo, hi")), 1);
        for wrong in [
            body.replace("bh = vsshr", "bh = vushr"),
            body.replace("ax = vishl.i32x4 a", "ax = vishl.i32x4 b"),
            body.replace("0x1000000010", "0x100000000f"),
            body.replace("viadd", "visub"),
        ] {
            assert_eq!(count(&wrong), 0);
        }
    }

    #[test]
    fn signed_byte_product_needs_contiguous_lanes_from_each_source() {
        for (dst_bytes, shape, wide, expected) in [
            (2, "i16x8", "i16x16", sse::PMOVSXBW),
            (4, "i32x4", "i32x8", sse::PMOVSXBD),
        ] {
            let idx = |base| {
                let mut mask = [16u8; 16];
                for (i, dst) in mask.chunks_exact_mut(dst_bytes).enumerate() {
                    dst[dst_bytes - 1] = (base + i) as u8;
                }
                mask
            };
            let lo = idx(0);
            let hi = idx(16 / dst_bytes);
            let amount = (dst_bytes - 1) * 8;
            let ir = format!(r#"
func @f(v128, v128) -> v256 export target_features "avx2" {{
block0(a: v128, b: v128):
  z = vconst 0, 0
  l = shuffle a, z, {lo:?}
  h = shuffle a, z, {hi:?}
  c = iconst.i{bits} {amount}
  k = splat.{shape} c
  x = vsshr.{shape} l, k
  y = vsshr.{shape} h, k
  a2 = vconcat x, y
  m = shuffle b, z, {lo:?}
  n = shuffle b, z, {hi:?}
  a3 = vsshr.{shape} m, k
  b3 = vsshr.{shape} n, k
  b2 = vconcat a3, b3
  r = vimul.{wide} a2, b2
  return r
}}
"#, bits = dst_bytes * 8);
            let count = |s: &str| n(&lower(s), |i| matches!(i, MInst::VexUn256 { op, .. } if *op == expected));
            assert_eq!(count(&ir), 2);
            let mut swapped = hi;
            swapped.swap(15, 15 - dst_bytes);
            for wrong in [
                ir.replace("h = shuffle a", "h = shuffle b"),
                ir.replace("y = vsshr", "y = vushr"),
                ir.replace(&format!("{hi:?}"), &format!("{swapped:?}")),
                ir.replace("vconcat x, y", "vconcat y, x"),
                ir.replace("a2, b2", "a2, a2"),
                ir.replace("y = vsshr", "y = vishl"),
                ir.replace(&format!(" {amount}\n"), " 3\n"),
            ] {
                assert_eq!(count(&wrong), 0, "{wrong}");
            }
            let load = if expected == sse::PMOVSXBD {
                "d = load.i64 p\n  a = splat.i64x2 d"
            } else {
                "a = load.v128 p"
            };
            let mem_ir = ir
                .replace("@f(v128, v128)", "@f(i64, v128)")
                .replace("block0(a: v128, b: v128):", &format!("block0(p: i64, b: v128):\n  {load}"));
            let folded = |s: &str| n(&lower(s), |i| matches!(i, MInst::VexUnMem256 { op, .. } if *op == expected));
            assert_eq!(folded(&mem_ir), 1);
            for unfused in [
                mem_ir.replace(" p\n", " volatile p\n"),
                mem_ir.replace("  r = vimul", "  store b, p\n  r = vimul"),
                mem_ir.replace("  return r", "  store a, p\n  return r"),
            ] {
                assert_eq!(folded(&unfused), 0, "{unfused}");
                assert_eq!(count(&unfused), 2, "{unfused}");
            }
        }
    }

    #[test]
    fn avx2_and_avx512_compile_v256_utof_varshift_and_vpmovzx_across_targets() {
        use forge_codegen::{CodegenContext, TargetIsa, Triple};
        let template = r#"
func @kernel(i64, i64, i64) export target_features "{feat}" {
block0(src_u8: i64, shifts: i64, dst_f32: i64):
  raw64 = load.i64 src_u8
  z = vconst 0, 0
  v0 = insertlane.i64x2 z, raw64, 0
  lo = shuffle v0, z, [0, 16, 16, 16, 1, 16, 16, 16, 2, 16, 16, 16, 3, 16, 16, 16]
  hi = shuffle v0, z, [4, 16, 16, 16, 5, 16, 16, 16, 6, 16, 16, 16, 7, 16, 16, 16]
  w = vconcat lo, hi
  sh = load.v256 shifts
  shifted = vishl.i32x8 w, sh
  flt = vutof.f32x8 shifted
  store flt, dst_f32
  return
}
"#;
        for triple_str in ["x86_64-unknown-linux-gnu", "x86_64-apple-darwin", "x86_64-pc-windows-msvc"] {
            let isa = crate::X64Isa::new(Triple::parse(triple_str).unwrap());
            let mut ctx = CodegenContext::default();
            for feat in ["avx2", "avx512f,avx512vl,avx512bw,avx512dq"] {
                let src = template.replace("{feat}", feat);
                let m = forge_ir::parse::parse_module(&src).unwrap();
                forge_ir::verify::verify_module(&m).unwrap();
                let (_, f) = m.defined_funcs().next().unwrap();
                let compiled = isa.compile_function(&m.decls, f, &mut ctx).unwrap_or_else(|e| panic!("{triple_str} {feat}: {e:?}"));
                // Confirm 256-bit VEX/EVEX encoding is present (C4/C5 VEX or 62 EVEX prefix).
                let has_vex_or_evex = compiled.code.iter().any(|&b| b == 0xc4 || b == 0xc5 || b == 0x62);
                assert!(has_vex_or_evex, "{triple_str} {feat}: expected VEX/EVEX bytes in {:02x?}", compiled.code);
            }
        }
    }

    const NV12_ROW: &str = r#"
decl @__forge_x86_vpmovzxbd_256(v128) -> v256 import
decl @__forge_x86_vpermd_256(v256, v256) -> v256 import
func @row(i64, i64, i64, i64) export target_features "avx2" {
block0(y: i64, uv: i64, out: i64, width_d2: i64):
  two = iconst.i64 2
  blocks = ushr width_d2, two
  zero = iconst.i64 0
  idx0 = vconst 0x0, 0x100000001
  idx1 = vconst 0x200000002, 0x300000003
  dup = vconcat idx0, idx1
  sh0 = vconst 0x800000008, 0x800000008
  sh8 = vconcat sh0, sh0
  jump block1(zero)
block1(i: i64):
  c = icmp ugt blocks, i
  brif c, block2, block3
block2:
  one = iconst.i64 1
  i1 = iadd i, one
  three = iconst.i64 3
  off = ishl i, three
  yp = iadd y, off
  yl = load.f64 notrap yp
  ys = splat.f64x2 yl
  l = call @__forge_x86_vpmovzxbd_256(ys)
  uvp = iadd uv, off
  uvl = load.f64 notrap uvp
  uvs = splat.f64x2 uvl
  z = vconst 0, 0
  w = shuffle uvs, z, [0, 1, 16, 17, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23]
  wc = vconcat w, w
  p = call @__forge_x86_vpermd_256(wc, dup)
  sh = vishl.i32x8 p, sh8
  r = vbor.i32x8 l, sh
  five = iconst.i64 5
  o32 = ishl i, five
  op = iadd out, o32
  store r, op
  jump block1(i1)
block3:
  return
}
"#;

    #[test]
    fn nv12_row_lowers_duplicated_words_to_byte_shuffle() {
        const MASK_QWORDS: [u64; 4] = [0x8004_0080_8004_0080, 0x800c_0880_800c_0880, 0x8004_0080_8004_0080, 0x800c_0880_800c_0880];
        let (insts, blocks) = lower_parts(NV12_ROW);
        let n = |pred: &dyn Fn(&MInst) -> bool| insts.iter().filter(|i| pred(i)).count();
        assert_eq!(n(&|i| matches!(i, MInst::VexUnMem256 { op: sse::PMOVZXBD, .. })), 2, "{insts:#?}");
        assert_eq!(n(&|i| matches!(i, MInst::VexAluPool256 { op: sse::PSHUFB, .. })), 0, "{insts:#?}");
        assert_eq!(n(&|i| matches!(i, MInst::VexAlu256 { op: sse::PSHUFB, .. })), 1, "{insts:#?}");
        // The shuffle mask is materialized once in the entry block and used
        // as a register operand, not a per-block RIP-relative memory load.
        let masks: Vec<_> = insts
            .iter()
            .enumerate()
            .filter_map(|(i, mi)| match mi {
                MInst::VConst256 { bits, .. } if *bits == MASK_QWORDS => Some(i),
                _ => None,
            })
            .collect();
        assert_eq!(masks.len(), 1, "{insts:#?}");
        let entry = blocks.iter().find(|mb| mb.id == 0).expect("entry block");
        assert!(
            (entry.start as usize..entry.end as usize).contains(&masks[0]),
            "mask definition outside entry block {entry:?}: {insts:#?}"
        );
        let mask_reg = match insts[masks[0]] {
            MInst::VConst256 { rd, .. } => rd,
            _ => unreachable!(),
        };
        let shuffle = insts.iter().find_map(|mi| match *mi {
            MInst::VexAlu256 { op: sse::PSHUFB, rd, rn, rm } => Some((rd, rn, rm)),
            _ => None,
        });
        let (_, _, rm) = shuffle.expect("register vpshufb missing");
        assert_eq!(rm, mask_reg, "{insts:#?}");
        // The loads were folded into the widening instructions, so no separate
        // load, splat duplicate, register-source widening, permute or shift remains.
        assert_eq!(n(&|i| matches!(i, MInst::Load { .. })), 0, "{insts:#?}");
        assert_eq!(n(&|i| matches!(i, MInst::VexUn256 { .. } | MInst::VUnMem { .. })), 0, "{insts:#?}");
        assert_eq!(n(&|i| matches!(i, MInst::VexAluImm256 { op: sse::VINSERTI128, .. })), 0, "{insts:#?}");
        assert_eq!(n(&|i| matches!(i, MInst::VexAlu256 { op: sse::VPERMD, .. })), 0, "{insts:#?}");
        // Both widening memory operands are pointer-based, not stack slots.
        for m in insts.iter() {
            if let MInst::VexUnMem256 { mem, .. } = m {
                assert!(matches!(mem, AMode::Index { .. } | AMode::Base { .. }), "{mem:?}");
            }
        }
    }

    #[test]
    fn a_catch_landing_keeps_the_duplicated_word_mask_at_the_shuffle() {
        let m = forge_ir::parse::parse_module(NV12_ROW).unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        let mut c = LowerCtx::default();
        c.set_features(crate::X86Features::of(&m.decls, f), true, false);
        let mut lower = Lower { f, decls: &m.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 };
        lower.run_with_landings(&[f.layout[1]]).unwrap();
        assert!(c.pshufb_mask.is_none());
        assert!(c.insts.iter().any(|i| matches!(i, MInst::VexAluPool256 { op: sse::PSHUFB, .. })));
    }

    #[test]
    fn unrelated_i32x8_shift_does_not_materialize_duplicated_u16_mask() {
        let insts = lower(r#"
func @f(v256) -> v256 export target_features "avx2" {
block0(a: v256):
  sh0 = vconst 0x800000008, 0x800000008
  sh8 = vconcat sh0, sh0
  r = vishl.i32x8 a, sh8
  return r
}
"#);
        let mask = [0x8004_0080_8004_0080u64, 0x800c_0880_800c_0880, 0x8004_0080_8004_0080, 0x800c_0880_800c_0880];
        assert!(
            !insts.iter().any(|mi| matches!(*mi, MInst::VConst256 { bits, .. } if bits == mask)),
            "unrelated shift got the duplicated-u16 mask: {insts:#?}"
        );
        assert!(!insts.iter().any(|mi| matches!(mi, MInst::VexAlu256 { op: sse::PSHUFB, .. })));
    }

    #[test]
    fn nv12_row_fold_requires_single_use_splat_and_load() {
        // The same load feeding two splats (or one splat used twice) cannot
        // fold: the memory read stays a separate load and each widening uses
        // a register source.
        let ir = r#"
decl @__forge_x86_vpmovzxbd_256(v128) -> v256 import
func @row(i64) -> v256 export target_features "avx2" {
block0(p: i64):
  yl = load.f64 notrap p
  ys = splat.f64x2 yl
  a = call @__forge_x86_vpmovzxbd_256(ys)
  b = call @__forge_x86_vpmovzxbd_256(ys)
  r = vbor.i32x8 a, b
  return r
}
"#;
        let insts = lower(ir);
        let n = |pred: &dyn Fn(&MInst) -> bool| insts.iter().filter(|i| pred(i)).count();
        assert_eq!(n(&|i| matches!(i, MInst::VexUnMem256 { .. })), 0, "{insts:#?}");
        assert_eq!(n(&|i| matches!(i, MInst::VexUn256 { op: sse::PMOVZXBD, .. })), 2, "{insts:#?}");
    }

    #[test]
    fn vpermd_skips_concat_only_when_indices_stay_in_low_half() {
        let make = |idx: &str| {
            format!(
                r#"decl @__forge_x86_vpermd_256(v256, v256) -> v256 import
func @f(v256, v256) -> v256 export target_features "avx2" {{
block0(a: v256, b: v256):
  lo = vhalf.lo a
  w = vconcat lo, lo
  {idx}
  r = call @__forge_x86_vpermd_256(w, idx)
  return r
}}
"#
            )
        };
        let low = lower(&make("a0 = vconst 0x0, 0x100000001
  a1 = vconst 0x200000002, 0x300000003
  idx = vconcat a0, a1"));
        let n = |insts: &[MInst], pred: &dyn Fn(&MInst) -> bool| insts.iter().filter(|i| pred(i)).count();
        assert_eq!(n(&low, &|i| matches!(i, MInst::VexAlu256 { op: sse::VPERMD, .. })), 1, "{low:#?}");
        assert_eq!(n(&low, &|i| matches!(i, MInst::VConcat { .. })), 0, "{low:#?}");
        // Indices >= 4 read the concat's high half, which the bare 128-bit
        // value does not provide: keep the vinserti128.
        let high = lower(&make("h0 = vconst 0x400000004, 0x500000005
  h1 = vconst 0x600000006, 0x700000007
  idx = vconcat h0, h1"));
        assert_eq!(n(&high, &|i| matches!(i, MInst::VexAlu256 { op: sse::VPERMD, .. })), 1, "{high:#?}");
        assert!(n(&high, &|i| matches!(i, MInst::VConcat { .. })) >= 1, "{high:#?}");
    }


    #[test]
    fn v128_mem_operand_and_avx2_idioms() {
        // SSE2 folds aligned load.v128 into VAluMem, but rejects unaligned load.v128.
        let sse_aligned = r#"func @f(v128, i64) -> v128 export {
block0(a: v128, p: i64):
  b = load.v128 notrap aligned align16 p
  r = vfmul.f32x4 a, b
  return r
}
"#;
        let sse_unaligned = r#"func @f(v128, i64) -> v128 export {
block0(a: v128, p: i64):
  b = load.v128 notrap p
  r = vfmul.f32x4 a, b
  return r
}
"#;
        let avx_unaligned = r#"func @f(v128, i64) -> v128 export target_features "avx" {
block0(a: v128, p: i64):
  b = load.v128 notrap p
  r = vfmul.f32x4 a, b
  return r
}
"#;
        let ia = lower(sse_aligned);
        let iu = lower(sse_unaligned);
        let iv = lower(avx_unaligned);
        assert_eq!(ia.iter().filter(|i| matches!(i, MInst::VAluMem { op: sse::MULPS, .. })).count(), 1, "{ia:#?}");
        assert_eq!(iu.iter().filter(|i| matches!(i, MInst::VAluMem { op: sse::MULPS, .. })).count(), 0, "{iu:#?}");
        assert_eq!(iv.iter().filter(|i| matches!(i, MInst::VAluMem { op: sse::MULPS, .. })).count(), 1, "{iv:#?}");

        // Qword-aligned vpermd lowers to immediate vpermq.
        let vpermq_ir = r#"decl @__forge_x86_vpermd_256(v256, v256) -> v256 import
func @f(v256) -> v256 export target_features "avx2" {
block0(a: v256):
  lo = vconst 0x0000000100000000, 0x0000000500000004
  hi = vconst 0x0000000300000002, 0x0000000700000006
  idx = vconcat lo, hi
  r = call @__forge_x86_vpermd_256(a, idx)
  return r
}
"#;
        let iq = lower(vpermq_ir);
        assert_eq!(iq.iter().filter(|i| matches!(i, MInst::VexUnImm256 { op: sse::VPERMQ, imm: 0xd8, .. })).count(), 1, "{iq:#?}");
        assert_eq!(iq.iter().filter(|i| matches!(i, MInst::VexAlu256 { op: sse::VPERMD, .. })).count(), 0, "{iq:#?}");

        // vpsrldq(band(x, byte_mask), amt) folds to vpshufb pool op.
        let pshufb_ir = r#"decl @__forge_x86_vpsrldq_256_1(v256) -> v256 import
func @f(v256) -> v256 export target_features "avx2" {
block0(a: v256):
  m = vconst 0x00ff00ff00ff00ff, 0x00ff00ff00ff00ff
  m256 = vconcat m, m
  masked = vband.i8x32 a, m256
  r = call @__forge_x86_vpsrldq_256_1(masked)
  return r
}
"#;
        let ip = lower(pshufb_ir);
        assert_eq!(ip.iter().filter(|i| matches!(i, MInst::VAluPoolV { op: sse::PSHUFB, wide: true, .. })).count(), 1, "{ip:#?}");
        assert_eq!(ip.iter().filter(|i| matches!(i, MInst::VexShiftImm256 { .. })).count(), 0, "{ip:#?}");

        // Lane-0 extractlane.i64x2 feeding a store folds directly to StoreOp::F64.
        let store_ir = r#"func @f(v128, i64) export {
block0(v: v128, p: i64):
  lo = extractlane.i64x2 v, 0
  store notrap lo, p
  return
}
"#;
        let is = lower(store_ir);
        assert_eq!(is.iter().filter(|i| matches!(i, MInst::Store { op: StoreOp::F64, .. })).count(), 1, "{is:#?}");
        assert_eq!(is.iter().filter(|i| matches!(i, MInst::XmmToGpr { .. })).count(), 0, "{is:#?}");

        // 256-bit vpmovzxbw of zero-extended 64-bit load folds to 128-bit VEX VUnMem.
        let widen_ir = r#"decl @__forge_x86_vpmovzxbw_256(v128) -> v256 import
func @f(i64) -> v256 export target_features "avx2" {
block0(p: i64):
  z = vconst 0, 0
  q = load.i64 notrap p
  v = insertlane.i64x2 z, q, 0
  r = call @__forge_x86_vpmovzxbw_256(v)
  return r
}
"#;
        let iw = lower(widen_ir);
        assert_eq!(iw.iter().filter(|i| matches!(i, MInst::VUnMem { op: sse::PMOVZXBW, .. })).count(), 1, "{iw:#?}");
        assert_eq!(iw.iter().filter(|i| matches!(i, MInst::Load { .. })).count(), 0, "{iw:#?}");
    }

    #[test]
    fn sse2_v128_mem_operand_requires_align16() {
        // Legacy SSE2 VAluMem requires MemFlags::ALIGN16 (16-byte alignment),
        // never legacy MemFlags::ALIGNED alone.
        for (op_ir, sse_op) in [("vfadd.f32x4", sse::ADDPS), ("vimul.i16x8", sse::PMULLW)] {
            let aligned_only = format!(
                r#"func @f(v128, i64) -> v128 export {{
block0(a: v128, p: i64):
  b = load.v128 notrap aligned p
  r = {op_ir} a, b
  return r
}}
"#
            );
            let align16 = format!(
                r#"func @f(v128, i64) -> v128 export {{
block0(a: v128, p: i64):
  b = load.v128 notrap aligned align16 p
  r = {op_ir} a, b
  return r
}}
"#
            );
            let ia = lower(&aligned_only);
            let i16 = lower(&align16);
            assert_eq!(
                ia.iter().filter(|i| matches!(i, MInst::VAluMem { op, .. } if *op == sse_op)).count(),
                0,
                "{op_ir} must NOT fold load.v128 aligned (without align16) on SSE2:\n{ia:#?}"
            );
            assert_eq!(
                ia.iter().filter(|i| matches!(i, MInst::Load { op: LoadOp::V128, .. })).count(),
                1,
                "{op_ir} should keep unaligned load.v128 separate on SSE2:\n{ia:#?}"
            );
            assert_eq!(
                i16.iter().filter(|i| matches!(i, MInst::VAluMem { op, .. } if *op == sse_op)).count(),
                1,
                "{op_ir} SHOULD fold load.v128 aligned align16 on SSE2:\n{i16:#?}"
            );
            assert_eq!(
                i16.iter().filter(|i| matches!(i, MInst::Load { op: LoadOp::V128, .. })).count(),
                0,
                "{op_ir} should fuse align16 load.v128 on SSE2:\n{i16:#?}"
            );
        }
    }

    #[test]
    fn wave29_ucmp_pmin_pmax_and_ptest_umin() {
        // 1. Pillar 29.3 (Lean T15–T19): Ule/Uge on 8/16/32-bit V128 and V256 use PMINU/PMAXU + PCMPEQ
        //    with ZERO PXOR sign-flip/inversion instructions; I64x2/I64x4 keep PXOR fallback.
        for (shape, cc, mm_op, eq_op, wide) in [
            ("i8x16", "ule", sse::PMINUB, sse::PCMPEQB, false),
            ("i8x16", "uge", sse::PMAXUB, sse::PCMPEQB, false),
            ("i16x8", "ule", sse::PMINUW, sse::PCMPEQW, false),
            ("i16x8", "uge", sse::PMAXUW, sse::PCMPEQW, false),
            ("i32x4", "ule", sse::PMINUD, sse::PCMPEQD, false),
            ("i32x4", "uge", sse::PMAXUD, sse::PCMPEQD, false),
            ("i8x32", "ule", sse::PMINUB, sse::PCMPEQB, true),
            ("i8x32", "uge", sse::PMAXUB, sse::PCMPEQB, true),
            ("i16x16", "ule", sse::PMINUW, sse::PCMPEQW, true),
            ("i16x16", "uge", sse::PMAXUW, sse::PCMPEQW, true),
            ("i32x8", "ule", sse::PMINUD, sse::PCMPEQD, true),
            ("i32x8", "uge", sse::PMAXUD, sse::PCMPEQD, true),
        ] {
            let body = format!("  r = vicmp.{shape} {cc} a, b");
            let insts = if wide { f256(&body) } else { f128(&body) };
            assert_eq!(count(&insts, mm_op), 1, "{shape} {cc}: expected 1 min/max:\n{insts:#?}");
            assert_eq!(count(&insts, eq_op), 1, "{shape} {cc}: expected 1 pcmpeq:\n{insts:#?}");
            assert_eq!(count(&insts, sse::PXOR), 0, "{shape} {cc}: expected 0 pxor:\n{insts:#?}");
        }
        // I64x2 and I64x4 retain sign-flip PXOR fallback.
        assert!(count(&f128("  r = vicmp.i64x2 ule a, b"), sse::PXOR) >= 2);
        assert!(count(&f256("  r = vicmp.i64x4 uge a, b"), sse::PXOR) >= 2);

        // Constant-bound strict Ugt/Ult (right and left constant) + saturated endpoints (0 and MAX).
        let ugt_100 = f256("  k = iconst.i8 100\n  s = splat.i8x32 k\n  r = vicmp.i8x32 ugt a, s");
        assert_eq!((count(&ugt_100, sse::PMAXUB), count(&ugt_100, sse::PCMPEQB), count(&ugt_100, sse::PXOR)), (1, 1, 0), "{ugt_100:#?}");
        let ult_left = f128("  k = iconst.i16 100\n  s = splat.i16x8 k\n  r = vicmp.i16x8 ult s, a");
        assert_eq!((count(&ult_left, sse::PMAXUW), count(&ult_left, sse::PCMPEQW), count(&ult_left, sse::PXOR)), (1, 1, 0), "{ult_left:#?}");
        let ult_50 = f128("  k = iconst.i32 50\n  s = splat.i32x4 k\n  r = vicmp.i32x4 ult a, s");
        assert_eq!((count(&ult_50, sse::PMINUD), count(&ult_50, sse::PCMPEQD), count(&ult_50, sse::PXOR)), (1, 1, 0), "{ult_50:#?}");
        let sat_max = f128("  k = iconst.i8 255\n  s = splat.i8x16 k\n  r = vicmp.i8x16 ugt a, s");
        assert_eq!((count(&sat_max, sse::PMAXUB), count(&sat_max, sse::PCMPGTB)), (0, 0), "{sat_max:#?}");
        assert!(sat_max.iter().any(|i| matches!(i, MInst::VConst { bits: [0, 0], .. })), "{sat_max:#?}");
        let sat_zero = f256("  k = iconst.i32 0\n  s = splat.i32x8 k\n  r = vicmp.i32x8 ult a, s");
        assert_eq!((count(&sat_zero, sse::PMINUD), count(&sat_zero, sse::PCMPGTD)), (0, 0), "{sat_zero:#?}");
        assert!(sat_zero.iter().any(|i| matches!(i, MInst::VConst256 { bits: [0, 0, 0, 0], .. })), "{sat_zero:#?}");
        // Shared splat constant: second use still compiles cleanly without refcount underflow.
        let shared = f128("  k = iconst.i8 10\n  s = splat.i8x16 k\n  m = vicmp.i8x16 ugt a, s\n  r = vbor.i8x16 m, s");
        assert_eq!((count(&shared, sse::PMAXUB), count(&shared, sse::POR)), (1, 1), "{shared:#?}");

        // 2. Pillar 29.2 x86-64 (Lean T7, T9–T12): VReduce(Umin) zero tests via PTEST.
        // Helper to inspect the emitted VTest operand order and CondBr condition code.
        let vtest_and_cc = |insts: &[MInst]| -> (Option<(bool, Reg, Reg)>, Option<Cc>) {
            let vt = insts.iter().find_map(|i| match *i {
                MInst::VTest { op: sse::PTEST, wide, rn, rm } => Some((wide, rn, rm)),
                _ => None,
            });
            let cc = insts.iter().find_map(|i| match *i {
                MInst::CondBr { cc, .. } => Some(cc),
                _ => None,
            });
            (vt, cc)
        };
        let vconst_reg = |insts: &[MInst], b0: u64, b1: u64| -> Option<Reg> {
            insts.iter().find_map(|i| match *i {
                MInst::VConst { rd, bits } if bits == [b0, b1] => Some(rd),
                _ => None,
            })
        };

        // Fast path A1: fusable `Band(x, splat(1))` elides `PAND`, puts `splat(1)` in `rm`,
        // and branches on CF (`Cc::B` for `brif x` nonzero, `Cc::Ae` for `icmp eq x, 0`).
        let band_umin = zero_test(
            "v128",
            "",
            "  c1 = iconst.i8 1\n  ones = splat.i8x16 c1\n  m = vband.i8x16 a, ones\n  x = vreduce_umin.i8x16 m",
            "",
        );
        assert_eq!(ptests(&band_umin), (1, 0, false), "{band_umin:#?}");
        assert_eq!((count(&band_umin, sse::PAND), count(&band_umin, sse::PCMPEQB)), (0, 0), "{band_umin:#?}");
        let (vt_b, cc_b) = vtest_and_cc(&band_umin);
        let ones_r = vconst_reg(&band_umin, 0x0101_0101_0101_0101, 0x0101_0101_0101_0101).unwrap();
        let (w_b, rn_b, rm_b) = vt_b.unwrap();
        assert!(!w_b && rm_b == ones_r && rn_b != rm_b, "PTEST must put splat(1) in rm and src in rn:\n{band_umin:#?}");
        assert_eq!(cc_b, Some(Cc::B), "brif(vreduce_umin) must branch on CF=1 (Cc::B):\n{band_umin:#?}");

        // Inverted polarity (`icmp eq x, 0` -> `brif`): branches on CF=0 (`Cc::Ae`).
        let band_umin_eq0 = lower(
            "func @f(v128) -> i32 export {\nblock0(a: v128):\n  c1 = iconst.i8 1\n  ones = splat.i8x16 c1\n  m = vband.i8x16 a, ones\n  x = vreduce_umin.i8x16 m\n  z = iconst.i8 0\n  c = icmp eq x, z\n  brif c, block1, block2\nblock1:\n  one = iconst.i32 1\n  return one\nblock2:\n  zero = iconst.i32 0\n  return zero\n}\n",
        );
        assert_eq!(vtest_and_cc(&band_umin_eq0).1, Some(Cc::Ae), "icmp eq 0 must branch on CF=0 (Cc::Ae):\n{band_umin_eq0:#?}");

        // Shared `Band` producer (second use): must NOT elide `PAND`, still emits CF `PTEST` on `m`.
        let shared_band_src = "func @f(v128, i64) -> i32 export {\nblock0(a: v128, dst: i64):\n  c1 = iconst.i8 1\n  ones = splat.i8x16 c1\n  m = vband.i8x16 a, ones\n  store m, dst\n  x = vreduce_umin.i8x16 m\n  brif x, block1, block2\nblock1:\n  one = iconst.i32 1\n  return one\nblock2:\n  zero = iconst.i32 0\n  return zero\n}\n";
        let m_sb = forge_ir::parse::parse_module(shared_band_src).unwrap();
        let (_, f_sb) = m_sb.defined_funcs().next().unwrap();
        let mut c_sb = LowerCtx::default();
        Lower { f: f_sb, decls: &m_sb.decls, c: &mut c_sb, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        assert_eq!(ptests(&c_sb.insts), (1, 0, false), "{:#?}", c_sb.insts);
        assert_eq!(count(&c_sb.insts, sse::PAND), 1, "shared vband must not be elided:\n{:#?}", c_sb.insts);
        assert_eq!(vtest_and_cc(&c_sb.insts).1, Some(Cc::B), "{:#?}", c_sb.insts);

        // Fast path A2: `Umin(x, splat(1))` uses CF `PTEST` WITHOUT eliding `PMINUB` (`x = 2` soundness!).
        let umin_one = zero_test(
            "v128",
            "",
            "  c1 = iconst.i8 1\n  ones = splat.i8x16 c1\n  m = vumin.i8x16 a, ones\n  x = vreduce_umin.i8x16 m",
            "",
        );
        assert_eq!(ptests(&umin_one), (1, 0, false), "{umin_one:#?}");
        assert_eq!((count(&umin_one, sse::PMINUB), count(&umin_one, sse::PCMPEQB)), (1, 0), "{umin_one:#?}");
        assert_eq!(vtest_and_cc(&umin_one).1, Some(Cc::B), "{umin_one:#?}");

        // Fast path A3: matching `VIcmp` and `VFcmp` (including NaN-producing float compares) use CF `PTEST`.
        let vcmp_umin = zero_test(
            "v128, v128",
            "",
            "  m = vicmp.i8x16 eq a, b\n  x = vreduce_umin.i8x16 m",
            "",
        );
        assert_eq!(ptests(&vcmp_umin), (1, 0, false), "{vcmp_umin:#?}");
        assert_eq!(count(&vcmp_umin, sse::PCMPEQB), 1, "only the original vicmp eq:\n{vcmp_umin:#?}");
        assert_eq!(vtest_and_cc(&vcmp_umin).1, Some(Cc::B), "{vcmp_umin:#?}");

        let vfcmp_umin = zero_test(
            "v128, v128",
            "",
            "  m = vfcmp.f32x4 eq a, b\n  x = vreduce_umin.i32x4 m",
            "",
        );
        assert_eq!(ptests(&vfcmp_umin), (1, 0, false), "{vfcmp_umin:#?}");
        assert_eq!(count(&vfcmp_umin, sse::PCMPEQD), 0, "vfcmp mask needs no extra PCMPEQD:\n{vfcmp_umin:#?}");
        assert_eq!(vtest_and_cc(&vfcmp_umin).1, Some(Cc::B), "{vfcmp_umin:#?}");

        // General path B: arbitrary vector uses `PCMPEQ 0` + `PTEST(eq0, eq0)` with ZF polarity (`Cc::E` / `Cc::Ne`).
        let gen_umin = zero_test("v128", "", "  x = vreduce_umin.i32x4 a", "");
        assert_eq!(ptests(&gen_umin), (1, 0, false), "{gen_umin:#?}");
        assert_eq!(count(&gen_umin, sse::PCMPEQD), 1, "{gen_umin:#?}");
        let (vt_g, cc_g) = vtest_and_cc(&gen_umin);
        let (_, rn_g, rm_g) = vt_g.unwrap();
        assert_eq!(rn_g, rm_g, "general path must emit PTEST(eq0, eq0):\n{gen_umin:#?}");
        assert_eq!(cc_g, Some(Cc::E), "brif(vreduce_umin) general path must branch on ZF=1 (Cc::E):\n{gen_umin:#?}");

        let gen_umin_eq0 = lower(
            "func @f(v128) -> i32 export {\nblock0(a: v128):\n  x = vreduce_umin.i32x4 a\n  z = iconst.i32 0\n  c = icmp eq x, z\n  brif c, block1, block2\nblock1:\n  one = iconst.i32 1\n  return one\nblock2:\n  zero = iconst.i32 0\n  return zero\n}\n",
        );
        assert_eq!(vtest_and_cc(&gen_umin_eq0).1, Some(Cc::Ne), "icmp eq 0 general path must branch on ZF=0 (Cc::Ne):\n{gen_umin_eq0:#?}");

        // Mismatched producer lane width: `I8x16` `VIcmp` reduced as `I32x4` MUST NOT take CF fast path!
        let mismatch = zero_test(
            "v128, v128",
            "",
            "  m = vicmp.i8x16 eq a, b\n  x = vreduce_umin.i32x4 m",
            "",
        );
        assert_eq!(ptests(&mismatch), (1, 0, false), "{mismatch:#?}");
        assert_eq!(count(&mismatch, sse::PCMPEQD), 1, "mismatched lane width must use general PCMPEQD:\n{mismatch:#?}");
        assert_eq!(vtest_and_cc(&mismatch).1, Some(Cc::E), "{mismatch:#?}");

        // AVX2 256-bit general path emits wide `VPTEST` + `VPCMPEQ`; AVX-only (no AVX2) must NOT emit wide VPCMPEQ!
        let avx2_gen = zero_test("v256", " target_features \"avx2\"", "  x = vreduce_umin.i8x32 a", "");
        assert_eq!(ptests(&avx2_gen), (0, 1, false), "{avx2_gen:#?}");
        assert_eq!(count(&avx2_gen, sse::PCMPEQB), 1, "{avx2_gen:#?}");

        let avx_only_src = "func @f(v256) -> i32 export target_features \"avx\" {\nblock0(a: v256):\n  x = vreduce_umin.i8x32 a\n  brif x, block1, block2\nblock1:\n  one = iconst.i32 1\n  return one\nblock2:\n  zero = iconst.i32 0\n  return zero\n}\n";
        let m_ao = forge_ir::parse::parse_module(avx_only_src).unwrap();
        let (_, f_ao) = m_ao.defined_funcs().next().unwrap();
        let mut c_ao = LowerCtx { avx: true, ymm: true, avx2: false, ..Default::default() };
        Lower { f: f_ao, decls: &m_ao.decls, c: &mut c_ao, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        assert!(!c_ao.insts.iter().any(|i| matches!(i, MInst::VexAlu256 { op: sse::PCMPEQB, .. })), "AVX-only must not emit 256-bit VPCMPEQB");

        // P0 regression: V512 `vreduce_umin.i32x16` (both general and with V512 splat-1 `vband`)
        // MUST NOT enter `ptest_umin_zero` (would silently discard upper 384 bits or panic in `splat_const`).
        // Follow each of the 16 input lanes through the halving folds: all of
        // them must reach the lane that is read out.
        for (lbl, body) in [
            ("v512_general", "  x = vreduce_umin.i32x16 a"),
            ("v512_band_splat1", "  c1 = iconst.i32 1\n  ones = splat.i32x16 c1\n  m = vband.i32x16 a, ones\n  x = vreduce_umin.i32x16 m"),
        ] {
            let src = format!(
                "func @f(v512) -> i32 export target_features \"avx512f\" {{\nblock0(a: v512):\n{body}\n  brif x, block1, block2\nblock1:\n  one = iconst.i32 1\n  return one\nblock2:\n  zero = iconst.i32 0\n  return zero\n}}\n"
            );
            let insts = lower(&src);
            assert_eq!(ptests(&insts), (0, 0, true), "{lbl}: V512 must not take V128/V256 PTEST:\n{insts:#?}");
            let mut lanes: Vec<(Reg, [u16; 16])> = Vec::new();
            let mut read = None;
            for i in &insts {
                let of = |r: Reg| lanes.iter().rev().find(|l| l.0 == r).map(|l| l.1);
                let min = |a: Reg, b: Reg, n: usize| {
                    let (a, b) = (of(a)?, of(b)?);
                    Some(std::array::from_fn(|k| if k < n { a[k] | b[k] } else { 0 }))
                };
                let (rd, v) = match *i {
                    MInst::Evex { op, rd, rn, imm: 1, .. } if op.name == evex::VEXTRACTI64X4.name => {
                        assert!(lanes.is_empty(), "{lbl}: one 512-bit source:\n{insts:#?}");
                        lanes.push((rn, std::array::from_fn(|k| 1 << k)));
                        (rd, Some(std::array::from_fn(|k| if k < 8 { 1 << (k + 8) } else { 0 })))
                    }
                    MInst::VexAlu256 { op: sse::PMINUD, rd, rn, rm } => (rd, min(rn, rm, 8)),
                    MInst::VAlu { op: sse::PMINUD, rd, rn, rm, .. } => (rd, min(rn, rm, 4)),
                    MInst::VHalfHi { rd, rn } => (rd, of(rn).map(|a| std::array::from_fn(|k| if k < 4 { a[k + 4] } else { 0 }))),
                    MInst::VUnImm { op: sse::PSHUFD, rd, rn, imm } => {
                        (rd, of(rn).map(|a| std::array::from_fn(|k| if k < 4 { a[usize::from(imm >> (2 * k) & 3)] } else { 0 })))
                    }
                    MInst::VExtr { size: 2, rn, lane, .. } => {
                        read = of(rn).map(|a| a[usize::from(lane)]);
                        continue;
                    }
                    MInst::XmmToGpr { rn, .. } => {
                        read = of(rn).map(|a| a[0]);
                        continue;
                    }
                    _ => continue,
                };
                if let Some(v) = v {
                    lanes.push((rd, v));
                }
            }
            assert_eq!(read, Some(u16::MAX), "{lbl}: every lane of the V512 must reach the result:\n{insts:#?}");
        }
    }

    /// Lowers `ir` without the IR verifier, for vector ops the verifier does
    /// not accept yet but the backend lowers (`vreduce_band`, ...).
    fn lower_unverified(ir: &str) -> Vec<MInst> {
        let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
        let (_, f) = m.defined_funcs().next().unwrap();
        let wide = f.uses_v256();
        let mut features = crate::X86Features::of(&m.decls, f);
        if wide {
            features.avx = true;
            features.avx2 = true;
        }
        let mut c = LowerCtx::default();
        c.set_features(features, wide, false);
        Lower { f, decls: &m.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        c.insts
    }

    /// `body` computing `r` from `a` and `b` (`v128`) under `features`.
    fn f128_with(features: &str, body: &str) -> Vec<MInst> {
        lower(&format!("func @f(v128, v128) -> v128 export{features} {{\nblock0(a: v128, b: v128):\n{body}\n  return r\n}}\n"))
    }

    fn scalar_popcnts(insts: &[MInst]) -> usize {
        n(insts, |i| matches!(i, MInst::Bit { op: BitOp::Popcnt, .. }))
    }

    #[test]
    fn byte_popcount_is_two_nibble_lookups() {
        for feat in ["", " target_features \"avx\"", " target_features \"avx2\""] {
            let insts = f128_with(feat, "  r = vpopcnt.i8x16 a");
            let what = format!("{feat}: {insts:#?}");
            assert_eq!(count(&insts, sse::PSHUFB), 2, "{what}");
            assert_eq!(count(&insts, sse::PAND), 2, "{what}");
            assert_eq!(count(&insts, sse::PADDB), 1, "{what}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::VShiftImm { op: sse::PSHIFTW, ext: 2, amt: 4, .. })), 1, "{what}");
            // The table and the nibble mask, from the literal pool.
            let lut = [0x0302_0201_0201_0100, 0x0403_0302_0302_0201];
            assert_eq!(n(&insts, |i| matches!(i, MInst::VConst { bits, .. } if *bits == lut)), 1, "{what}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::VConst { bits, .. } if *bits == [0x0f0f_0f0f_0f0f_0f0f; 2])), 1, "{what}");
            assert_eq!(scalar_popcnts(&insts), 0, "{what}");
            assert!(!scalarized(&insts), "{what}");
        }
    }

    #[test]
    fn byte_popcount_of_a_ymm_is_two_vpshufb_lookups() {
        // `vpopcnt.i8x32` is not valid IR yet: lower the op directly.
        let ir = "func @f(v256) -> v256 export target_features \"avx2\" {\nblock0(a: v256):\n  return a\n}\n";
        let m = forge_ir::parse::parse_module(ir).unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        let mut c = LowerCtx::default();
        c.set_features(crate::X86Features::of(&m.decls, f), true, false);
        let mut l = Lower { f, decls: &m.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 };
        let (rd, rn) = (l.new_vec(), l.new_vec());
        l.vunary(UnaryOp::Popcnt, VecShape::I8x32, rd, rn).unwrap();
        let insts = std::mem::take(&mut c.cur);
        let lut = [0x0302_0201_0201_0100, 0x0403_0302_0302_0201];
        assert_eq!(count(&insts, sse::PSHUFB), 2, "{insts:#?}");
        assert_eq!(n(&insts, |i| matches!(i, MInst::VexAlu256 { .. })), 5, "{insts:#?}");
        assert_eq!(n(&insts, |i| matches!(i, MInst::VConst256 { bits, .. } if *bits == [lut[0], lut[1], lut[0], lut[1]])), 1, "{insts:#?}");
        assert_eq!(n(&insts, |i| matches!(i, MInst::VHalfHi { .. } | MInst::VConcat { .. })), 0, "{insts:#?}");
        assert!(!scalarized(&insts), "{insts:#?}");
    }

    #[test]
    fn i64_lane_minmax_is_pcmpgtq_and_a_select() {
        for op in ["smin", "smax", "umin", "umax"] {
            let unsigned = op.starts_with('u');
            // SSE4.2: pcmpgtq + pblendvb; unsigned flips both sign bits first.
            let insts = f128_with("", &format!("  r = v{op}.i64x2 a, b"));
            let what = format!("{op} sse: {insts:#?}");
            assert_eq!(count(&insts, sse::PCMPGTQ), 1, "{what}");
            assert_eq!(count(&insts, sse::PXOR), if unsigned { 2 } else { 0 }, "{what}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::PBlendvb { .. })), 1, "{what}");
            assert!(!scalarized(&insts), "{what}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::Cmov { .. } | MInst::Cmp { .. })), 0, "{what}");
            // AVX: one vpblendvb instead of the three-op select.
            let insts = f128_with(" target_features \"avx\"", &format!("  r = v{op}.i64x2 a, b"));
            let what = format!("{op} avx: {insts:#?}");
            assert_eq!(count(&insts, sse::PCMPGTQ), 1, "{what}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::VexBlendv { op: sse::VPBLENDVB, wide: false, .. })), 1, "{what}");
            assert_eq!(count(&insts, sse::POR), 0, "{what}");
            assert!(!scalarized(&insts), "{what}");
            // AVX2 ymm: vpcmpgtq ymm + vpblendvb ymm, no halves.
            let insts = f256(&format!("  r = v{op}.i64x4 a, b"));
            let what = format!("{op} avx2: {insts:#?}");
            assert_eq!(count(&insts, sse::PCMPGTQ), 1, "{what}");
            assert_eq!(count(&insts, sse::PXOR), if unsigned { 2 } else { 0 }, "{what}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::VexBlendv256 { op: sse::VPBLENDVB, .. })), 1, "{what}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::VHalfHi { .. } | MInst::VConcat { .. })), 0, "{what}");
            assert!(!scalarized(&insts), "{what}");
            // AVX-512VL: one vpminsq/vpmaxsq/vpminuq/vpmaxuq.
            let want: &'static EvexOp = match op {
                "smin" => &evex::VPMINSQ,
                "smax" => &evex::VPMAXSQ,
                "umin" => &evex::VPMINUQ,
                _ => &evex::VPMAXUQ,
            };
            for (shape, vt, ll) in [("i64x2", "v128", VecLen::L128), ("i64x4", "v256", VecLen::L256)] {
                let insts = lower(&format!(
                    "func @f({vt}, {vt}) -> {vt} export target_features \"avx512vl\" {{\nblock0(a: {vt}, b: {vt}):\n  r = v{op}.{shape} a, b\n  return r\n}}\n"
                ));
                let what = format!("{op}.{shape} avx512vl: {insts:#?}");
                assert_eq!(n(&insts, |i| matches!(i, MInst::Evex { op, ll: l, .. } if op.name == want.name && *l == ll)), 1, "{what}");
                assert_eq!(count(&insts, sse::PCMPGTQ), 0, "{what}");
            }
        }
    }

    #[test]
    fn i64_minmax_reductions_fold_halves() {
        for (op, shape, unsigned) in [("umax", "i64x2", true), ("smin", "i64x2", false), ("umin", "i64x4", true), ("smax", "i64x4", false)] {
            let insts = reduce(op, shape);
            let what = format!("{op}.{shape}: {insts:#?}");
            let wide = shape == "i64x4";
            // The high half folded first (ymm), then the high qword.
            assert_eq!(count(&insts, sse::PCMPGTQ), if wide { 2 } else { 1 }, "{what}");
            assert_eq!(count(&insts, sse::PXOR), if unsigned { if wide { 4 } else { 2 } } else { 0 }, "{what}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::VUnImm { op: sse::PSHUFD, imm: 0xEE, .. })), 1, "{what}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::VExtr { .. } | MInst::XmmToGpr { .. })), 1, "{what}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::Cmov { .. })), 0, "{what}");
            assert!(!scalarized(&insts), "{what}");
        }
    }

    #[test]
    fn bitwise_and_product_reductions_fold_halves() {
        // (op, shape, vector op, its count, pshufd, shifts)
        for (op, shape, vop, ops, shufs, shifts) in [
            ("band", "i32x4", sse::PAND, 2, 2, 0),
            ("bor", "i64x2", sse::POR, 1, 1, 0),
            ("bxor", "i8x16", sse::PXOR, 4, 2, 2),
            ("bor", "i16x8", sse::POR, 3, 2, 1),
            ("imul", "i32x4", sse::PMULLD, 2, 2, 0),
            ("imul", "i16x8", sse::PMULLW, 3, 2, 1),
            ("band", "i32x8", sse::PAND, 3, 2, 0),
            ("bxor", "i64x4", sse::PXOR, 2, 1, 0),
        ] {
            let s = VecShape::from_name(shape).unwrap();
            let (vt, feat) = if s.bits() == 256 { ("v256", " target_features \"avx2\"") } else { ("v128", "") };
            let insts = lower_unverified(&format!(
                "func @f({vt}) -> {} export{feat} {{\nblock0(a: {vt}):\n  r = vreduce_{op}.{shape} a\n  return r\n}}\n",
                s.lane_ty()
            ));
            let what = format!("{op}.{shape}: {insts:#?}");
            assert_eq!(count(&insts, vop), ops, "{what}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::VUnImm { op: sse::PSHUFD, .. })), shufs, "{what}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::VShiftImm { .. })), shifts, "{what}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::VExtr { .. } | MInst::XmmToGpr { .. })), 1, "{what}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::Alu { .. })), 0, "{what}");
        }
        // No i64 lane multiply before AVX-512DQ: lane by lane.
        let insts = lower_unverified("func @f(v128) -> i64 export {\nblock0(a: v128):\n  r = vreduce_imul.i64x2 a\n  return r\n}\n");
        assert_eq!(n(&insts, |i| matches!(i, MInst::VExtr { .. } | MInst::XmmToGpr { .. })), 2, "{insts:#?}");
    }

    #[test]
    fn unsigned_saturating_add_is_paddus() {
        // a + umin(b, !a) in every operand order.
        for (shape, op) in [("i8x16", sse::PADDUSB), ("i16x8", sse::PADDUSW)] {
            for body in [
                format!("  n = vbnot.{shape} a\n  m = vumin.{shape} b, n\n  r = viadd.{shape} a, m"),
                format!("  n = vbnot.{shape} a\n  m = vumin.{shape} n, b\n  r = viadd.{shape} m, a"),
                format!("  n = vbnot.{shape} b\n  m = vumin.{shape} a, n\n  r = viadd.{shape} m, b"),
            ] {
                let insts = f128(&body);
                let what = format!("{body}: {insts:#?}");
                assert_eq!(count(&insts, op), 1, "{what}");
                assert_eq!(insts.iter().filter(|i| matches!(i, MInst::VAlu { .. } | MInst::Evex { .. })).count(), 1, "{what}");
                assert_eq!(n(&insts, |i| matches!(i, MInst::VConst { .. })), 0, "{what}");
            }
        }
        for (shape, op) in [("i8x32", sse::PADDUSB), ("i16x16", sse::PADDUSW)] {
            let body = format!("  n = vbnot.{shape} b\n  m = vumin.{shape} a, n\n  r = viadd.{shape} b, m");
            let insts = f256(&body);
            let what = format!("{body}: {insts:#?}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::VexAlu256 { op: o, .. } if *o == op)), 1, "{what}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::VexAlu256 { .. })), 1, "{what}");
        }
        // A `bnot` the sum still needs elsewhere stays, the add still fuses.
        let insts = lower(
            "func @f(v128, v128, i64) export {\nblock0(a: v128, b: v128, p: i64):\n  n = vbnot.i8x16 a\n  m = vumin.i8x16 b, n\n  r = viadd.i8x16 a, m\n  store r, p\n  store n, p+16\n  return\n}\n",
        );
        assert_eq!(count(&insts, sse::PADDUSB), 1, "{insts:#?}");
        assert_eq!(count(&insts, sse::PMINUB), 0, "{insts:#?}");
        // The headroom of another value is not a saturating add.
        let insts = f128("  n = vbnot.i8x16 b\n  m = vumin.i8x16 b, n\n  r = viadd.i8x16 a, m");
        assert_eq!(count(&insts, sse::PADDUSB), 0, "{insts:#?}");
        assert_eq!(count(&insts, sse::PMINUB), 1, "{insts:#?}");
        // 32-bit lanes have no saturating add.
        let insts = f128("  n = vbnot.i32x4 a\n  m = vumin.i32x4 b, n\n  r = viadd.i32x4 a, m");
        assert_eq!(count(&insts, sse::PMINUD), 1, "{insts:#?}");
    }

    #[test]
    fn unsigned_saturating_sub_of_a_ymm_is_vpsubus() {
        for (shape, op) in [("i8x32", sse::PSUBUSB), ("i16x16", sse::PSUBUSW)] {
            for body in [
                format!("  m = vumax.{shape} a, b\n  r = visub.{shape} m, b"),
                format!("  m = vumin.{shape} b, a\n  r = visub.{shape} a, m"),
            ] {
                let insts = f256(&body);
                let what = format!("{body}: {insts:#?}");
                assert_eq!(n(&insts, |i| matches!(i, MInst::VexAlu256 { op: o, .. } if *o == op)), 1, "{what}");
                assert_eq!(n(&insts, |i| matches!(i, MInst::VexAlu256 { .. })), 1, "{what}");
            }
        }
    }

    #[test]
    fn byte_sad_sum_is_one_psadbw_of_both_operands() {
        let widen = |s16: &str, s32: &str, s64: &str, c: &dyn Fn(&str, &str) -> String| {
            format!(
                "{}{}{}{}{}{}  e16 = vband.{s16} v, m8\n  o16 = vushr.{s16} v, s8\n  w16 = viadd.{s16} e16, o16\n\
                 e32 = vband.{s32} w16, m16\n  o32 = vushr.{s32} w16, s16\n  w32 = viadd.{s32} e32, o32\n\
                 e64 = vband.{s64} w32, m32\n  o64 = vushr.{s64} w32, s32\n  r = viadd.{s64} e64, o64\n",
                c("m8", "0x00ff00ff00ff00ff"),
                c("s8", "0x0008000800080008"),
                c("m16", "0x0000ffff0000ffff"),
                c("s16", "0x0000001000000010"),
                c("m32", "0x00000000ffffffff"),
                c("s32", "0x0000000000000020"),
            )
        };
        let c128 = |n: &str, v: &str| format!("  {n} = vconst {v}, {v}\n");
        let c256 = |n: &str, v: &str| format!("  {n}h = vconst {v}, {v}\n  {n} = vconcat {n}h, {n}h\n");
        for (umin_args, fused) in [("a, b", true), ("b, a", true), ("a, a", false)] {
            let body = format!(
                "  mx = vumax.i8x16 a, b\n  mn = vumin.i8x16 {umin_args}\n  v = visub.i8x16 mx, mn\n{}",
                widen("i16x8", "i32x4", "i64x2", &c128)
            );
            let insts = f128(&body);
            let what = format!("{umin_args}: {insts:#?}");
            assert_eq!(count(&insts, sse::PSADBW), usize::from(fused), "{what}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::VPsadbwZero { .. })), usize::from(!fused), "{what}");
            assert_eq!(count(&insts, sse::PMAXUB) + count(&insts, sse::PMINUB) + count(&insts, sse::PSUBB), if fused { 0 } else { 3 }, "{what}");
        }
        let body = format!(
            "  mx = vumax.i8x32 b, a\n  mn = vumin.i8x32 a, b\n  v = visub.i8x32 mx, mn\n{}",
            widen("i16x16", "i32x8", "i64x4", &c256)
        );
        let insts = f256(&body);
        assert_eq!(n(&insts, |i| matches!(i, MInst::VexAlu256 { op: sse::PSADBW, .. })), 1, "{insts:#?}");
        assert_eq!(n(&insts, |i| matches!(i, MInst::VexAlu256 { .. })), 1, "{insts:#?}");
    }

    #[test]
    fn lane_byte_swaps_are_one_pshufb() {
        // bswap of every 16-, 32- and 64-bit lane: the zero-IR-change form
        // of a vectorized `bswap`, one `pshufb` (a `vpshufb ymm` for the
        // halves of a `v256` shuffled alike).
        for w in [2usize, 4, 8] {
            let idx: Vec<String> = (0..16).map(|i| (i / w * w + (w - 1 - i % w)).to_string()).collect();
            let idx = idx.join(", ");
            let insts = f128(&format!("  r = shuffle a, a, [{idx}]"));
            let pshufb = n(&insts, |i| matches!(i, MInst::VAluPoolV { op: sse::PSHUFB, .. } | MInst::VAluPool { op: sse::PSHUFB, .. }))
                + count(&insts, sse::PSHUFB);
            assert_eq!(pshufb, 1, "w={w}: {insts:#?}");
            assert!(!scalarized(&insts), "w={w}: {insts:#?}");
            let insts = f256(&format!(
                "  lo = vhalf.lo a\n  hi = vhalf.hi a\n  sl = shuffle lo, lo, [{idx}]\n  sh = shuffle hi, hi, [{idx}]\n  r = vconcat sl, sh"
            ));
            let wide = n(&insts, |i| {
                matches!(i, MInst::VAluPoolV { op: sse::PSHUFB, wide: true, .. } | MInst::VexAluPool256 { op: sse::PSHUFB, .. } | MInst::VexAlu256 { op: sse::PSHUFB, .. })
            });
            assert_eq!(wide, 1, "w={w}: {insts:#?}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::VHalfHi { .. } | MInst::VConcat { .. })), 0, "w={w}: {insts:#?}");
        }
    }

    #[test]
    fn wave32_vswizzle_i8x16_i8x32_and_ushr_band_lowering() {
        // 1. General `vswizzle.i8x16` clamps `idx >= 16` via `paddusb 0x70` + `pshufb` (no scalarization).
        let gen128 = f128("  r = vswizzle.i8x16 a, b");
        assert!(!scalarized(&gen128), "{gen128:#?}");
        assert_eq!(count(&gen128, sse::PADDUSB), 1, "{gen128:#?}");
        assert_eq!(count(&gen128, sse::PSHUFB), 1, "{gen128:#?}");

        // 2. Fast 1-op `vswizzle.i8x16` when index is `vband(_, splat(0x0f))` or `vushr(_, splat(4))`.
        let fast_lo128 = f128("  k = iconst.i8 15\n  m = splat.i8x16 k\n  idx = vband.i8x16 b, m\n  r = vswizzle.i8x16 a, idx");
        assert!(!scalarized(&fast_lo128), "{fast_lo128:#?}");
        assert_eq!(count(&fast_lo128, sse::PADDUSB), 0, "{fast_lo128:#?}");
        assert_eq!(count(&fast_lo128, sse::PSHUFB), 1, "{fast_lo128:#?}");

        let fast_hi128 = f128("  k = iconst.i8 4\n  s = splat.i8x16 k\n  idx = vushr.i8x16 b, s\n  r = vswizzle.i8x16 a, idx");
        assert!(!scalarized(&fast_hi128), "{fast_hi128:#?}");
        assert_eq!(count(&fast_hi128, sse::PADDUSB), 0, "{fast_hi128:#?}");
        assert_eq!(count(&fast_hi128, sse::PSHUFB), 1, "{fast_hi128:#?}");

        // 3. `Band(Ushr(b, 4), 0x0f)` fuses to a single `psrlw 4` + single `pand 0x0f`.
        let fused128 = f128("  k4 = iconst.i8 4\n  s4 = splat.i8x16 k4\n  u = vushr.i8x16 b, s4\n  kf = iconst.i8 15\n  mf = splat.i8x16 kf\n  r = vband.i8x16 u, mf");
        assert_eq!(n(&fused128, |i| matches!(i, MInst::VShiftImm { op: sse::PSHIFTW, ext: 2, amt: 4, .. })), 1, "{fused128:#?}");
        assert_eq!(count(&fused128, sse::PAND), 1, "{fused128:#?}");

        // 4. AVX2 `vswizzle.i8x32`: general (2 ops) and fast 1-op (`vband 0x0f` / `vushr 4`), plus fused `Band(Ushr(b, 4), 0x0f)`.
        let gen256 = f256("  r = vswizzle.i8x32 a, b");
        assert!(!scalarized(&gen256), "{gen256:#?}");
        assert_eq!(n(&gen256, |i| matches!(i, MInst::VexAlu256 { op: sse::PADDUSB, .. })), 1, "{gen256:#?}");
        assert_eq!(n(&gen256, |i| matches!(i, MInst::VexAlu256 { op: sse::PSHUFB, .. })), 1, "{gen256:#?}");

        let fast_lo256 = f256("  k = iconst.i8 15\n  m = splat.i8x32 k\n  idx = vband.i8x32 b, m\n  r = vswizzle.i8x32 a, idx");
        assert_eq!(n(&fast_lo256, |i| matches!(i, MInst::VexAlu256 { op: sse::PADDUSB, .. })), 0, "{fast_lo256:#?}");
        assert_eq!(n(&fast_lo256, |i| matches!(i, MInst::VexAlu256 { op: sse::PSHUFB, .. })), 1, "{fast_lo256:#?}");

        let fused256 = f256("  k4 = iconst.i8 4\n  s4 = splat.i8x32 k4\n  u = vushr.i8x32 b, s4\n  kf = iconst.i8 15\n  mf = splat.i8x32 kf\n  idx = vband.i8x32 u, mf\n  r = vswizzle.i8x32 a, idx");
        assert_eq!(n(&fused256, |i| matches!(i, MInst::VexShiftImm256 { op: sse::PSHIFTW, ext: 2, amt: 4, .. })), 1, "{fused256:#?}");
        assert_eq!(n(&fused256, |i| matches!(i, MInst::VexAlu256 { op: sse::PAND, .. })), 1, "{fused256:#?}");
        assert_eq!(n(&fused256, |i| matches!(i, MInst::VexAlu256 { op: sse::PADDUSB, .. })), 0, "{fused256:#?}");
        assert_eq!(n(&fused256, |i| matches!(i, MInst::VexAlu256 { op: sse::PSHUFB, .. })), 1, "{fused256:#?}");
    }

    #[test]
    fn v512_i8x64_and_i16x32_shifts_never_scalarize() {
        for feat in ["avx512f", "avx512f,avx512bw"] {
            let bw = feat.contains("avx512bw");
            for op in ["vishl", "vushr", "vsshr"] {
                for k in [0u8, 1, 3, 7] {
                    let ir = format!(
                        "func @f(v512) -> v512 export target_features \"{feat}\" {{\n\
                         block0(a: v512):\n  k = iconst.i8 {k}\n  s = splat.i8x64 k\n  r = {op}.i8x64 a, s\n  return r\n}}\n"
                    );
                    let insts = lower(&ir);
                    assert!(!scalarized(&insts), "{feat} {op}.i8x64 {k}: {insts:#?}");
                    if bw && op == "vishl" && k == 1 {
                        assert_eq!(n(&insts, |i| matches!(i, MInst::Evex { op, .. } if op.name == "vpaddb")), 1, "{insts:#?}");
                    } else if bw && op == "vsshr" && k == 7 {
                        assert_eq!(n(&insts, |i| matches!(i, MInst::EvexCmpVec { .. })), 1, "{insts:#?}");
                    } else if bw && op == "vsshr" && k > 0 {
                        assert_eq!(n(&insts, |i| matches!(i, MInst::EvexTern { imm: 0x6A, .. })), 1, "{insts:#?}");
                        assert_eq!(n(&insts, |i| matches!(i, MInst::Evex { op, .. } if op.name == "vpsubb")), 1, "{insts:#?}");
                    }
                }
                // Uniform runtime splat on i8x64 and i16x32 (including without AVX512BW).
                for (lane, shape) in [("i8", "i8x64"), ("i16", "i16x32")] {
                    let ir = format!(
                        "func @f(v512, {lane}) -> v512 export target_features \"{feat}\" {{\n\
                         block0(a: v512, s: {lane}):\n  sv = splat.{shape} s\n  r = {op}.{shape} a, sv\n  return r\n}}\n"
                    );
                    let insts = lower(&ir);
                    assert!(!scalarized(&insts), "{feat} {op}.{shape} splat: {insts:#?}");
                }
            }
            // Constant i16x32 without AVX512BW splits to 2x 256-bit shifts, never lanewise.
            for op in ["vishl", "vushr", "vsshr"] {
                let ir = format!(
                    "func @f(v512) -> v512 export target_features \"{feat}\" {{\n\
                     block0(a: v512):\n  k = iconst.i16 5\n  s = splat.i16x32 k\n  r = {op}.i16x32 a, s\n  return r\n}}\n"
                );
                let insts = lower(&ir);
                assert!(!scalarized(&insts), "{feat} {op}.i16x32 const: {insts:#?}");
            }
        }
    }

    #[test]
    fn sshr_i8_and_i64_lower_natively_without_lanewise() {
        // i8x16 (SSE2) and i8x32 (AVX2) constant Sshr.
        for k in [0u8, 1, 3, 6, 7] {
            let insts128 = f128(&format!("  k = iconst.i8 {k}\n  s = splat.i8x16 k\n  r = vsshr.i8x16 a, s"));
            assert!(!scalarized(&insts128), "i8x16 sshr {k}: {insts128:#?}");
            if k == 7 {
                assert_eq!(count(&insts128, sse::PCMPGTB), 1, "{insts128:#?}");
            } else if k > 0 {
                assert_eq!(count(&insts128, sse::PSUBB), 1, "{insts128:#?}");
            }
            let insts256 = f256(&format!("  k = iconst.i8 {k}\n  s = splat.i8x32 k\n  r = vsshr.i8x32 a, s"));
            assert!(!scalarized(&insts256), "i8x32 sshr {k}: {insts256:#?}");
            if k == 7 {
                assert_eq!(n(&insts256, |i| matches!(i, MInst::VexAlu256 { op: sse::PCMPGTB, .. })), 1, "{insts256:#?}");
            } else if k > 0 {
                assert_eq!(n(&insts256, |i| matches!(i, MInst::VexAlu256 { op: sse::PSUBB, .. })), 1, "{insts256:#?}");
            }
        }

        // i64x2 and i64x4 constant Sshr under SSE2/AVX2 vs AVX-512VL.
        for (ty, shape, ll, base_feat) in [
            ("v128", "i64x2", VecLen::L128, ""),
            ("v128", "i64x2", VecLen::L128, " target_features \"avx2\""),
            ("v256", "i64x4", VecLen::L256, " target_features \"avx2\""),
        ] {
            for k in [0u8, 1, 32, 62, 63] {
                let ir = format!(
                    "func @f({ty}) -> {ty} export{base_feat} {{\n\
                     block0(a: {ty}):\n  k = iconst.i64 {k}\n  s = splat.{shape} k\n  r = vsshr.{shape} a, s\n  return r\n}}\n"
                );
                let insts = lower(&ir);
                assert!(!scalarized(&insts), "{base_feat} {shape} sshr {k}: {insts:#?}");
                if k == 63 {
                    assert_eq!(
                        n(&insts, |i| matches!(i, MInst::VUnImm { op: sse::PSHUFD, imm: 0xF5, .. } | MInst::VexUnImm256 { op: sse::PSHUFD, imm: 0xF5, .. })),
                        1,
                        "{insts:#?}"
                    );
                } else if k > 0 {
                    assert_eq!(count(&insts, sse::PSUBQ), 1, "{insts:#?}");
                }
            }
            // With AVX-512VL: single EVEX `vpsraq` immediate, `vpsraq` (uniform splat), and `vpsravq` (variable).
            let ir_const = format!(
                "func @f({ty}) -> {ty} export target_features \"avx512f,avx512vl\" {{\n\
                 block0(a: {ty}):\n  k = iconst.i64 13\n  s = splat.{shape} k\n  r = vsshr.{shape} a, s\n  return r\n}}\n"
            );
            let insts = lower(&ir_const);
            assert!(!scalarized(&insts), "{insts:#?}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::Evex { op, ll: l, imm: 13, .. } if op.name == "vpsraq" && *l == ll)), 1, "{insts:#?}");

            let ir_splat = format!(
                "func @f({ty}, i64) -> {ty} export target_features \"avx512f,avx512vl\" {{\n\
                 block0(a: {ty}, c: i64):\n  s = splat.{shape} c\n  r = vsshr.{shape} a, s\n  return r\n}}\n"
            );
            let insts = lower(&ir_splat);
            assert!(!scalarized(&insts), "{insts:#?}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::Evex { op, ll: l, .. } if op.name == "vpsraq" && *l == ll)), 1, "{insts:#?}");

            let ir_var = format!(
                "func @f({ty}, {ty}) -> {ty} export target_features \"avx512f,avx512vl\" {{\n\
                 block0(a: {ty}, b: {ty}):\n  r = vsshr.{shape} a, b\n  return r\n}}\n"
            );
            let insts = lower(&ir_var);
            assert!(!scalarized(&insts), "{insts:#?}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::Evex { op, ll: l, .. } if op.name == "vpsravq" && *l == ll)), 1, "{insts:#?}");
        }

        // Baseline SSE2 i64x2 uniform splat Sshr and AVX2 i64x2/i64x4 variable Sshr never scalarize.
        let sse_splat = lower(
            "func @f(v128, i64) -> v128 export {\nblock0(a: v128, c: i64):\n  s = splat.i64x2 c\n  r = vsshr.i64x2 a, s\n  return r\n}\n",
        );
        assert!(!scalarized(&sse_splat), "{sse_splat:#?}");
        assert_eq!(count(&sse_splat, sse::PSRLQ), 2, "{sse_splat:#?}");
        assert_eq!(count(&sse_splat, sse::PSUBQ), 1, "{sse_splat:#?}");

        let avx2_var = f256("  r = vsshr.i64x4 a, b");
        assert!(!scalarized(&avx2_var), "{avx2_var:#?}");
        assert_eq!(n(&avx2_var, |i| matches!(i, MInst::VexAlu256 { op: sse::VPSRLVQ, .. })), 2, "{avx2_var:#?}");
    }

    #[test]
    fn i16x16_uniform_splat_shifts_use_vpsllw_vpsrlw_vpsraw() {
        for (op, want) in [("vishl", sse::PSLLW), ("vushr", sse::PSRLW), ("vsshr", sse::PSRAW)] {
            // Single-use splat fuses broadcast and uses GPR mask + GprToXmm.
            let ir_single = format!(
                "func @f(v256, i16) -> v256 export target_features \"avx2\" {{\n\
                 block0(a: v256, s: i16):\n  sv = splat.i16x16 s\n  r = {op}.i16x16 a, sv\n  return r\n}}\n"
            );
            let insts = lower(&ir_single);
            assert!(!scalarized(&insts), "{op} single: {insts:#?}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::VexAlu256 { op: o, .. } if *o == want)), 1, "{insts:#?}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::AluImm { op: AluOp::And, imm: 15, .. })), 1, "{insts:#?}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::GprToXmm { .. })), 1, "{insts:#?}");

            // Multi-use splat also stays native without scalarization.
            let ir_shared = format!(
                "func @f(v256, v256, i16) -> v256 export target_features \"avx2\" {{\n\
                 block0(a: v256, b: v256, s: i16):\n  sv = splat.i16x16 s\n  x = {op}.i16x16 a, sv\n  y = {op}.i16x16 b, sv\n  r = vbxor.i16x16 x, y\n  return r\n}}\n"
            );
            let insts = lower(&ir_shared);
            assert!(!scalarized(&insts), "{op} shared: {insts:#?}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::VexAlu256 { op: o, .. } if *o == want)), 2, "{insts:#?}");
        }
    }

    #[test]
    fn vector_rotates_select_evex_vprol_vpror_and_native_fallbacks() {
        // `(x << k) | (x >> (w - k))` for arbitrary bit counts selects VPROLD/VPROLQ under AVX-512F/VL.
        for (ty, shape, lane, w, ll, feat, want) in [
            ("v128", "i32x4", "i32", 32, VecLen::L128, "avx512f,avx512vl", "vprold"),
            ("v128", "i64x2", "i64", 64, VecLen::L128, "avx512f,avx512vl", "vprolq"),
            ("v256", "i32x8", "i32", 32, VecLen::L256, "avx512f,avx512vl", "vprold"),
            ("v256", "i64x4", "i64", 64, VecLen::L256, "avx512f,avx512vl", "vprolq"),
            ("v512", "i32x16", "i32", 32, VecLen::L512, "avx512f", "vprold"),
            ("v512", "i64x8", "i64", 64, VecLen::L512, "avx512f", "vprolq"),
        ] {
            for join in ["vbor", "vbxor", "viadd"] {
                let left = 13u32;
                let right = w - left;
                let ir = format!(
                    "func @f({ty}) -> {ty} export target_features \"{feat}\" {{\n\
                     block0(x: {ty}):\n  kl = iconst.{lane} {left}\n  kr = iconst.{lane} {right}\n\
                     sl = splat.{shape} kl\n  sr = splat.{shape} kr\n  hi = vishl.{shape} x, sl\n\
                     lo = vushr.{shape} x, sr\n  r = {join}.{shape} hi, lo\n  return r\n}}\n"
                );
                let insts = lower(&ir);
                assert!(!scalarized(&insts), "{shape} {join}: {insts:#?}");
                assert_eq!(
                    n(&insts, |i| matches!(i, MInst::Evex { op, ll: l, imm: 13, .. } if op.name == want && *l == ll)),
                    1,
                    "{shape} {join}: {insts:#?}"
                );
            }
        }

        // Direct `vrotl`/`vrotr`: immediate & variable EVEX forms under AVX-512.
        for (ty, shape, lane, ll, feat, l_imm, r_imm, l_var, r_var) in [
            ("v128", "i32x4", "i32", VecLen::L128, "avx512f,avx512vl", "vprold", "vprord", "vprolvd", "vprorvd"),
            ("v128", "i64x2", "i64", VecLen::L128, "avx512f,avx512vl", "vprolq", "vprorq", "vprolvq", "vprorvq"),
            ("v256", "i32x8", "i32", VecLen::L256, "avx512f,avx512vl", "vprold", "vprord", "vprolvd", "vprorvd"),
            ("v256", "i64x4", "i64", VecLen::L256, "avx512f,avx512vl", "vprolq", "vprorq", "vprolvq", "vprorvq"),
            ("v512", "i32x16", "i32", VecLen::L512, "avx512f", "vprold", "vprord", "vprolvd", "vprorvd"),
            ("v512", "i64x8", "i64", VecLen::L512, "avx512f", "vprolq", "vprorq", "vprolvq", "vprorvq"),
        ] {
            for (op, want_imm, want_var) in [("vrotl", l_imm, l_var), ("vrotr", r_imm, r_var)] {
                let ir_c = format!(
                    "func @f({ty}) -> {ty} export target_features \"{feat}\" {{\n\
                     block0(x: {ty}):\n  k = iconst.{lane} 7\n  s = splat.{shape} k\n  r = {op}.{shape} x, s\n  return r\n}}\n"
                );
                let ic = lower(&ir_c);
                assert!(!scalarized(&ic), "{ic:#?}");
                assert_eq!(n(&ic, |i| matches!(i, MInst::Evex { op, ll: l, imm: 7, .. } if op.name == want_imm && *l == ll)), 1, "{ic:#?}");

                let ir_v = format!(
                    "func @f({ty}, {ty}) -> {ty} export target_features \"{feat}\" {{\n\
                     block0(x: {ty}, c: {ty}):\n  r = {op}.{shape} x, c\n  return r\n}}\n"
                );
                let iv = lower(&ir_v);
                assert!(!scalarized(&iv), "{iv:#?}");
                assert_eq!(n(&iv, |i| matches!(i, MInst::Evex { op, ll: l, .. } if op.name == want_var && *l == ll)), 1, "{iv:#?}");
            }
        }

        // SSE2 & AVX2 direct `vrotl`/`vrotr` (constant, uniform splat, and AVX2 variable) never scalarize.
        for op in ["vrotl", "vrotr"] {
            for (shape, lane, k) in [("i8x16", "i8", 3), ("i16x8", "i16", 5), ("i32x4", "i32", 7), ("i64x2", "i64", 19)] {
                let ic = f128(&format!("  k = iconst.{lane} {k}\n  s = splat.{shape} k\n  r = {op}.{shape} a, s"));
                assert!(!scalarized(&ic), "sse {op}.{shape} const: {ic:#?}");
                let is = lower(&format!(
                    "func @f(v128, {lane}) -> v128 export {{\nblock0(a: v128, c: {lane}):\n  s = splat.{shape} c\n  r = {op}.{shape} a, s\n  return r\n}}\n"
                ));
                assert!(!scalarized(&is), "sse {op}.{shape} splat: {is:#?}");
            }
            for (shape, lane, k) in [("i8x32", "i8", 3), ("i16x16", "i16", 5), ("i32x8", "i32", 7), ("i64x4", "i64", 19)] {
                let ic = f256(&format!("  k = iconst.{lane} {k}\n  s = splat.{shape} k\n  r = {op}.{shape} a, s"));
                assert!(!scalarized(&ic), "avx2 {op}.{shape} const: {ic:#?}");
                let is = lower(&format!(
                    "func @f(v256, {lane}) -> v256 export target_features \"avx2\" {{\nblock0(a: v256, c: {lane}):\n  s = splat.{shape} c\n  r = {op}.{shape} a, s\n  return r\n}}\n"
                ));
                assert!(!scalarized(&is), "avx2 {op}.{shape} splat: {is:#?}");
            }
            for shape in ["i32x8", "i64x4"] {
                let iv = f256(&format!("  r = {op}.{shape} a, b"));
                assert!(!scalarized(&iv), "avx2 {op}.{shape} var: {iv:#?}");
            }
        }
    }

    #[test]
    fn v512_reductions_tree_reduce_without_scalar_loop() {
        for (shape, ops) in [
            ("i8x64", &["iadd", "smin", "smax", "umin", "umax"][..]),
            ("i16x32", &["iadd", "smin", "smax", "umin", "umax"][..]),
            ("i32x16", &["iadd", "smin", "smax", "umin", "umax"][..]),
            ("i64x8", &["iadd", "smin", "smax", "umin", "umax"][..]),
            ("f32x16", &["fmin", "fmax"][..]),
            ("f64x8", &["fmin", "fmax"][..]),
        ] {
            let s = VecShape::from_name(shape).unwrap();
            for &op in ops {
                for feat in ["avx512f", "avx512f,avx512vl,avx512bw,avx512dq"] {
                    let ir = format!(
                        "func @f(v512) -> {} export target_features \"{feat}\" {{\nblock0(a: v512):\n  r = vreduce_{op}.{shape} a\n  return r\n}}\n",
                        s.lane_ty()
                    );
                    let insts = lower(&ir);
                    let what = format!("{op}.{shape} ({feat}): {insts:#?}");
                    assert!(!scalarized(&insts), "{what}");
                    assert_eq!(n(&insts, |i| matches!(i, MInst::Alu { .. } | MInst::Cmov { .. } | MInst::FMinMax { .. })), 0, "{what}");
                    let extrs = n(&insts, |i| matches!(i, MInst::VExtr { .. } | MInst::XmmToGpr { .. }));
                    assert_eq!(extrs, usize::from(!s.is_float()), "{what}");
                    assert_eq!(
                        n(&insts, |i| matches!(i, MInst::Evex { op, .. } if op.name == evex::VEXTRACTI64X4.name)),
                        1,
                        "{what}"
                    );
                    if shape == "i8x64" && op == "iadd" {
                        assert_eq!(n(&insts, |i| matches!(i, MInst::VPsadbwZero { wide256: false, .. })), 1, "{what}");
                    }
                    if shape == "i16x32" && op == "umin" {
                        assert_eq!(n(&insts, |i| matches!(i, MInst::VUn { op: sse::PHMINPOSUW, .. })), 1, "{what}");
                    }
                    if shape == "i64x8" && op != "iadd" {
                        assert_eq!(
                            n(&insts, |i| matches!(i, MInst::Evex { op: e, ll: VecLen::L512, .. } if matches!(e.name, "vpminsq" | "vpmaxsq" | "vpminuq" | "vpmaxuq"))),
                            3,
                            "{what}"
                        );
                    }
                }
            }
        }

        // Float addition stays in lane order (non-associative).
        for shape in ["f32x16", "f64x8"] {
            let s = VecShape::from_name(shape).unwrap();
            let ir = format!(
                "func @f(v512) -> {} export target_features \"avx512f\" {{\nblock0(a: v512):\n  r = vreduce_fadd.{shape} a\n  return r\n}}\n",
                s.lane_ty()
            );
            let insts = lower(&ir);
            assert_eq!(n(&insts, |i| matches!(i, MInst::Evex { op, .. } if op.name == evex::VEXTRACTI64X4.name)), 0, "{insts:#?}");
            assert_eq!(n(&insts, |i| matches!(i, MInst::Evex { op, .. } if op.name == evex::VEXTRACTI32X4.name)), 3, "{insts:#?}");
        }
    }

    #[test]
    fn vunary_eliminates_lanewise_spills_across_shapes_and_features() {
        let cases: &[(&str, &str, &str, &str)] = &[
            ("vftos_sat", "i32x4", "v128", ""),
            ("vftos_sat", "i32x4", "v128", "avx2"),
            ("vftos_sat", "i32x8", "v256", "avx"),
            ("vftos_sat", "i32x8", "v256", "avx2"),
            ("vftos_sat", "i32x16", "v512", "avx512f"),
            ("vftou_sat", "i32x4", "v128", ""),
            ("vftou_sat", "i32x4", "v128", "avx2"),
            ("vftou_sat", "i32x4", "v128", "avx512f,avx512vl"),
            ("vftou_sat", "i32x8", "v256", "avx"),
            ("vftou_sat", "i32x8", "v256", "avx2"),
            ("vftou_sat", "i32x8", "v256", "avx512f,avx512vl"),
            ("vftou_sat", "i32x16", "v512", "avx512f"),
            ("vftos_sat", "i64x2", "v128", ""),
            ("vftos_sat", "i64x2", "v128", "avx512dq,avx512vl"),
            ("vftos_sat", "i64x4", "v256", "avx2"),
            ("vftos_sat", "i64x4", "v256", "avx512dq,avx512vl"),
            ("vftos_sat", "i64x8", "v512", "avx512f"),
            ("vftos_sat", "i64x8", "v512", "avx512dq"),
            ("vftou_sat", "i64x2", "v128", ""),
            ("vftou_sat", "i64x2", "v128", "avx512dq,avx512vl"),
            ("vftou_sat", "i64x4", "v256", "avx2"),
            ("vftou_sat", "i64x4", "v256", "avx512dq,avx512vl"),
            ("vftou_sat", "i64x8", "v512", "avx512f"),
            ("vftou_sat", "i64x8", "v512", "avx512dq"),
            ("vstof", "f64x2", "v128", ""),
            ("vstof", "f64x2", "v128", "avx512dq,avx512vl"),
            ("vstof", "f64x4", "v256", "avx2"),
            ("vstof", "f64x4", "v256", "avx512dq,avx512vl"),
            ("vutof", "f64x2", "v128", ""),
            ("vutof", "f64x2", "v128", "avx512dq,avx512vl"),
            ("vutof", "f64x4", "v256", "avx2"),
            ("vutof", "f64x4", "v256", "avx512dq,avx512vl"),
            ("vutof", "f32x4", "v128", "avx512f,avx512vl"),
            ("vutof", "f32x8", "v256", "avx512f,avx512vl"),
            ("vpopcnt", "i8x16", "v128", ""),
            ("vpopcnt", "i8x16", "v128", "avx2"),
            ("vbitrev", "i8x16", "v128", ""),
            ("vclz", "i8x16", "v128", ""),
            ("vclz", "i16x8", "v128", ""),
            ("vclz", "i32x4", "v128", ""),
            ("vclz", "i32x4", "v128", "avx512cd,avx512vl"),
            ("vround", "f32x4", "v128", ""),
            ("vround", "f64x2", "v128", ""),
            ("vround", "f32x8", "v256", "avx"),
            ("vround", "f64x4", "v256", "avx"),
            ("vround", "f32x16", "v512", "avx512f"),
            ("vround", "f64x8", "v512", "avx512f"),
            ("vfloor", "f32x16", "v512", "avx512f"),
            ("vceil", "f64x8", "v512", "avx512f"),
        ];
        for &(op, shape, ty, feat) in cases {
            let attr = if feat.is_empty() { String::new() } else { format!(" target_features \"{feat}\"") };
            let ir = format!("func @f({ty}) -> {ty} export{attr} {{\nblock0(a: {ty}):\n  r = {op}.{shape} a\n  return r\n}}\n");
            let insts = lower(&ir);
            assert!(!scalarized(&insts), "{op}.{shape} ({feat}) spilled to scratch slots:\n{insts:#?}");
        }

        // Targeted checks for expected native instructions.
        let insts = lower("func @f(v128) -> v128 export target_features \"avx512cd,avx512vl\" {\nblock0(a: v128):\n  r = vclz.i32x4 a\n  return r\n}\n");
        assert_eq!(n(&insts, |i| matches!(i, MInst::Evex { op, ll: VecLen::L128, .. } if op.name == "vplzcntd")), 1, "{insts:#?}");

        for (op, name) in [("vstof", "vcvtqq2pd"), ("vutof", "vcvtuqq2pd")] {
            for (ty, shape, ll) in [("v128", "f64x2", VecLen::L128), ("v256", "f64x4", VecLen::L256)] {
                let ir = format!("func @f({ty}) -> {ty} export target_features \"avx512dq,avx512vl\" {{\nblock0(a: {ty}):\n  r = {op}.{shape} a\n  return r\n}}\n");
                let insts = lower(&ir);
                assert_eq!(n(&insts, |i| matches!(i, MInst::Evex { op: e, ll: l, .. } if e.name == name && *l == ll)), 1, "{insts:#?}");
            }
        }
        for (op, name) in [("vftos_sat", "vcvttpd2qq"), ("vftou_sat", "vcvttpd2uqq")] {
            for (ty, shape, ll) in [("v128", "i64x2", VecLen::L128), ("v256", "i64x4", VecLen::L256), ("v512", "i64x8", VecLen::L512)] {
                let feat = if ty == "v512" { "avx512dq" } else { "avx512dq,avx512vl" };
                let ir = format!("func @f({ty}) -> {ty} export target_features \"{feat}\" {{\nblock0(a: {ty}):\n  r = {op}.{shape} a\n  return r\n}}\n");
                let insts = lower(&ir);
                assert_eq!(n(&insts, |i| matches!(i, MInst::Evex { op: e, ll: l, .. } if e.name == name && *l == ll)), 1, "{insts:#?}");
            }
        }
        let insts = lower("func @f(v128) -> v128 export {\nblock0(a: v128):\n  r = vpopcnt.i8x16 a\n  return r\n}\n");
        assert_eq!(count(&insts, sse::PSHUFB), 2, "{insts:#?}");
        assert_eq!(count(&insts, sse::PADDB), 1, "{insts:#?}");

        let insts = lower("func @f(v128) -> v128 export {\nblock0(a: v128):\n  r = vclz.i8x16 a\n  return r\n}\n");
        assert_eq!(count(&insts, sse::PSHUFB), 2, "{insts:#?}");
        assert_eq!(count(&insts, sse::PMINUB), 1, "{insts:#?}");
    }

    #[test]
    fn vreduce_tree_supports_bitwise_and_mul_and_vunary_handles_wide_bitops() {
        // Directly exercise `vreduce_tree` for Band/Bor/Bxor/Imul and `vunary`/`vunary512`
        // for wider shapes (`Popcnt`, `Clz`, `Bswap`) so those paths remain verified and spill-free.
        let dummy = forge_ir::parse::parse_module("func @d() export {\nblock0:\n  return\n}\n").unwrap();
        let (_, f) = dummy.defined_funcs().next().unwrap();
        let all = crate::X86Features::from_names([
            "avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512cd", "avx512vpopcntdq",
        ]);

        for op in [BinaryOp::Band, BinaryOp::Bor, BinaryOp::Bxor, BinaryOp::Imul] {
            for shape in [
                VecShape::I8x16, VecShape::I16x8, VecShape::I32x4, VecShape::I64x2,
                VecShape::I8x32, VecShape::I16x16, VecShape::I32x8, VecShape::I64x4,
            ] {
                let mut c = LowerCtx::default();
                c.set_features(all, shape.bits() == 256, false);
                let mut l = Lower { f, decls: &dummy.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 };
                let (rd, rn) = (l.new_int(), l.new_vec());
                assert!(l.vreduce_tree(op, shape, rd, rn).unwrap(), "{op:?} {shape}");
                assert!(!c.cur.is_empty() && !scalarized(&c.cur), "{op:?} {shape}: {:?}", c.cur);
            }
        }

        for (op, shape, want_evex) in [
            (UnaryOp::Popcnt, VecShape::I8x32, None),
            (UnaryOp::Popcnt, VecShape::I32x4, Some("vpopcntd")),
            (UnaryOp::Popcnt, VecShape::I64x4, Some("vpopcntq")),
            (UnaryOp::Clz, VecShape::I8x32, None),
            (UnaryOp::Clz, VecShape::I32x8, Some("vplzcntd")),
            (UnaryOp::Clz, VecShape::I64x2, Some("vplzcntq")),
            (UnaryOp::Bswap, VecShape::I16x8, None),
            (UnaryOp::Bswap, VecShape::I32x4, None),
            (UnaryOp::Bswap, VecShape::I64x2, None),
        ] {
            let mut c = LowerCtx::default();
            c.set_features(all, shape.bits() == 256, false);
            let mut l = Lower { f, decls: &dummy.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 };
            let (rd, rn) = (l.new_vec(), l.new_vec());
            l.vunary(op, shape, rd, rn).unwrap();
            assert!(!c.cur.is_empty() && !scalarized(&c.cur), "{op:?} {shape}: {:?}", c.cur);
            if let Some(name) = want_evex {
                assert_eq!(n(&c.cur, |i| matches!(i, MInst::Evex { op, .. } if op.name == name)), 1, "{op:?} {shape}: {:?}", c.cur);
            }
        }

        for (op, shape, want_evex) in [
            (UnaryOp::Popcnt, VecShape::I8x64, "vpshufb"),
            (UnaryOp::Popcnt, VecShape::I32x16, "vpopcntd"),
            (UnaryOp::Popcnt, VecShape::I64x8, "vpopcntq"),
            (UnaryOp::Clz, VecShape::I32x16, "vplzcntd"),
            (UnaryOp::Clz, VecShape::I64x8, "vplzcntq"),
        ] {
            let mut c = LowerCtx::default();
            c.set_features(all, false, true);
            let mut l = Lower { f, decls: &dummy.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 };
            let (rd, rn) = (l.new_vec(), l.new_vec());
            l.vunary512(op, shape, rd, rn).unwrap();
            assert!(!c.cur.is_empty() && !scalarized(&c.cur), "{op:?} {shape}: {:?}", c.cur);
            assert!(c.cur.iter().any(|i| matches!(i, MInst::Evex { op, .. } if op.name == want_evex)), "{op:?} {shape}: {:?}", c.cur);
        }
    }
}
