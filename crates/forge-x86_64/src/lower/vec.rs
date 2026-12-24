//! Lowering of 128- and 256-bit vector instructions.

use super::*;
use crate::encode::VecLen;
use crate::evex::{self, EvexOp};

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
                    self.emit(MInst::VAluImm { wide: true, op, rd, rn, rm, imm });
                } else if self.c.avx2
                    && let Some((op, src, d_lo, d_hi, z_lo, z_hi, src_dup)) = self.vconcat_pmovzx(lo, hi, inst)
                {
                    self.fuse(d_lo);
                    self.fuse(d_hi);
                    self.consume(z_lo);
                    self.consume(z_hi);
                    self.consume(src_dup);
                    let rn = self.reg(src);
                    self.emit(MInst::VUn { wide: true, op, rd, rn });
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
                        self.emit(MInst::VAluImm { wide: false,  op: sse::SHUFPS, rd, rn, rm: rn, imm });
                    } else {
                        self.emit(MInst::VUnImm { wide: false,  op: sse::PSHUFD, rd, rn, imm });
                    }
                    return Ok(());
                }
                let single_use = self.c.uses[arg_r.index()] == 1;
                if shape == VecShape::F32x4 && (self.c.avx || single_use) {
                    let rn = self.reg(arg);
                    self.emit(MInst::VAluImm { wide: false,  op: sse::SHUFPS, rd, rn, rm: rn, imm: 0 });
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
                    self.emit(MInst::VAlu { wide: false,  op: sse::MOVLHPS, comm: false, rd, rn, rm });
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
                        self.emit(MInst::VUn { wide: true, op: sse::CVTDQ2PS, rd, rn });
                    } else {
                        self.emit(MInst::VUn { wide: false,  op: sse::CVTDQ2PS, rd, rn });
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
                if op == BinaryOp::Iadd && self.try_rounded_average(inst, shape, args, rd) {
                    return Ok(());
                }
                if let Some((x, bits)) = self.byte_rotate(inst, op, shape, args) {
                    let rn = self.reg(x);
                    self.emit(MInst::VAluPoolV { op: sse::PSHUFB, rd, rn, bits, wide: shape.bits() == 256 });
                    return Ok(());
                }
                if self.try_fuse_disjoint_shuffles(inst, op, shape, args, rd) {
                    return Ok(());
                }
                if let Some(src) = self.widen_u8_sum_psadbw(inst, op, shape, args) {
                    let wide = shape == VecShape::I64x4;
                    let bs = if wide { VecShape::I8x32 } else { VecShape::I8x16 };
                    let (rn, rm) = if let Some([a, b]) = self.fuse_byte_abs_diff(src, bs, inst) {
                        if wide {
                            for (r, m) in [(a, b), (b, a)] {
                                if let Some(mem) = self.mem_operand(m, inst, Type::V256) {
                                    let rn = self.reg(r);
                                    self.emit(MInst::VAluMem { wide: true, op: sse::PSADBW, rd, rn, mem });
                                    return Ok(());
                                }
                            }
                        }
                        (self.reg(a), self.reg(b))
                    } else {
                        let rn = self.reg(src);
                        let zero = if wide { self.vconst256([0; 4]) } else { self.vconst([0; 2]) };
                        (rn, zero)
                    };
                    if wide {
                        self.emit(MInst::VAlu { comm: false, wide: true, op: sse::PSADBW, rd, rn, rm });
                    } else {
                        self.emit(MInst::VAlu { wide: false,  op: sse::PSADBW, comm: true, rd, rn, rm });
                    }
                    return Ok(());
                }
                // Bitwise select `a ^ ((a ^ b) & m)` / `(b & m) | (a & ~m)` with AVX512VL: `vpternlogq`.
                if matches!(op, BinaryOp::Bxor | BinaryOp::Bor) && self.fuse_bitselect(inst, op, shape.bits(), args, rd) {
                    return Ok(());
                }
                // a ^ b ^ c with AVX512VL: `vpternlogq $0x96`.
                if op == BinaryOp::Bxor && self.fuse_xor3(inst, shape.bits(), args, rd) {
                    return Ok(());
                }
                if shape.bits() == 256 {
                    // Fuse `vaddpd/vsubpd(unpcklpd_256(a, b), unpckhpd_256(a, b))` -> `vhaddpd/vhsubpd(a, b)`
                    // (emitted by stdarch `_mm256_hadd_pd` / `_mm256_hsub_pd`).
                    if matches!(op, BinaryOp::Fadd | BinaryOp::Fsub)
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
                        let sop = if op == BinaryOp::Fadd { sse::HADDPD } else { sse::HSUBPD };
                        self.emit(MInst::VAlu { comm: false, wide: true, op: sop, rd, rn, rm });
                        return Ok(());
                    }
                    self.lower_vbinary256(inst, op, shape, args, rd)?;
                    return Ok(());
                }
                if op == BinaryOp::Imul && shape == VecShape::I64x2 && let Some(mul) = self.widening_mul(args) {
                    let rn = self.low_dwords_reg(args[0], inst);
                    let rm = self.low_dwords_reg(args[1], inst);
                    self.emit(MInst::VAlu { wide: false,  op: mul, comm: true, rd, rn, rm });
                    return Ok(());
                }
                // Shifts by a constant splat.
                if matches!(op, BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr)
                    && let Some(k) = self.splat_const(args[1], shape)
                {
                    let k = (k % shape.lane_bits() as u64) as u8;
                    if k == 0 {
                        self.consume(args[1]);
                        let rn = self.reg(args[0]);
                        self.emit(MInst::VMov { rd, rn });
                        return Ok(());
                    }
                    // `x << 1` is `x + x`, which more ports execute.
                    if op == BinaryOp::Ishl
                        && k == 1
                        && let Some(add) = Self::lane_add(shape)
                    {
                        self.consume(args[1]);
                        let rn = self.reg(args[0]);
                        self.emit(MInst::VAlu { wide: false,  op: add, comm: true, rd, rn, rm: rn });
                        return Ok(());
                    }
                    if shape == VecShape::I8x16 && matches!(op, BinaryOp::Ishl | BinaryOp::Ushr) {
                        let rn = self.reg(args[0]);
                        self.consume(args[1]);
                        let (ext, lane_mask) = if op == BinaryOp::Ishl {
                            (6, (0xffu8 << k) as u64)
                        } else {
                            (2, (0xffu8 >> k) as u64)
                        };
                        let t = self.new_vec();
                        self.emit(MInst::VShiftImm { wide: false,  op: sse::PSHIFTW, ext, rd: t, rn, amt: k });
                        let m = self.vconst(Self::lane_splat(VecShape::I8x16, lane_mask));
                        self.emit(MInst::VAlu { wide: false,  op: sse::PAND, comm: true, rd, rn: t, rm: m });
                        return Ok(());
                    }
                    let grp = match shape {
                        VecShape::I16x8 => Some(sse::PSHIFTW),
                        VecShape::I32x4 => Some(sse::PSHIFTD),
                        VecShape::I64x2 if op != BinaryOp::Sshr => Some(sse::PSHIFTQ),
                        _ => None,
                    };
                    if let Some(grp) = grp {
                        let rn = self.reg(args[0]);
                        self.consume(args[1]);
                        let ext = match op {
                            BinaryOp::Ishl => 6,
                            BinaryOp::Ushr => 2,
                            _ => 4,
                        };
                        self.emit(MInst::VShiftImm { wide: false,  op: grp, ext, rd, rn, amt: k });
                        return Ok(());
                    }
                }
                // AVX2 128-bit per-lane variable shifts on i32x4 / i64x2.
                if self.c.avx2 && matches!(op, BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr) {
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
                        self.emit(MInst::VAlu { wide: false,  op: sse::PAND, comm: true, rd: masked, rn: rm, rm: mconst });
                        self.emit(MInst::VAlu { wide: false,  op: vop, comm: false, rd, rn, rm: masked });
                        return Ok(());
                    }
                }
                // Uniform runtime shift count (from a splat) via psll*/psrl*/psra*.
                if matches!(op, BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr)
                    && let Some(&InstData::Splat { shape: sp_shape, arg: cnt_val }) = f.value_inst_data(f.resolve(args[1]))
                    && sp_shape == shape
                {
                    let sop = match (shape, op) {
                        (VecShape::I16x8, BinaryOp::Ishl) => Some((sse::PSLLW, 15i32)),
                        (VecShape::I16x8, BinaryOp::Ushr) => Some((sse::PSRLW, 15)),
                        (VecShape::I16x8, BinaryOp::Sshr) => Some((sse::PSRAW, 15)),
                        (VecShape::I32x4, BinaryOp::Ishl) => Some((sse::PSLLD, 31)),
                        (VecShape::I32x4, BinaryOp::Ushr) => Some((sse::PSRLD, 31)),
                        (VecShape::I32x4, BinaryOp::Sshr) => Some((sse::PSRAD, 31)),
                        (VecShape::I64x2, BinaryOp::Ishl) => Some((sse::PSLLQ, 63)),
                        (VecShape::I64x2, BinaryOp::Ushr) => Some((sse::PSRLQ, 63)),
                        _ => None,
                    };
                    if let Some((sop, mask_imm)) = sop {
                        let rn = self.reg(args[0]);
                        let rcnt = if let Some(d) = self.fusable(args[1], inst) {
                            self.fuse(d);
                            self.reg(cnt_val)
                        } else {
                            let vcnt = self.reg(args[1]);
                            let g = self.new_int();
                            self.extract_lane(shape, 0, g, vcnt);
                            g
                        };
                        let masked = self.new_int();
                        self.emit(MInst::AluImm { op: AluOp::And, sz: Sz::L, flags: false, rd: masked, rn: rcnt, imm: mask_imm });
                        let xcnt = self.new_vec();
                        self.emit(MInst::GprToXmm { sz: Sz::L, rd: xcnt, rn: masked });
                        self.emit(MInst::VAlu { wide: false,  op: sop, comm: false, rd, rn, rm: xcnt });
                        return Ok(());
                    }
                }
                // zip1(x, y) + zip2(x, y) = [x0 + x1, y0 + y1]: haddpd.
                if op == BinaryOp::Fadd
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
                    self.emit(MInst::VAlu { wide: false,  op: sse::HADDPD, comm: false, rd, rn, rm });
                    return Ok(());
                }
                // umax(x, b) - b -> psubusb (i8x16) / psubusw (i16x8): unsigned saturating subtraction.
                if op == BinaryOp::Isub
                    && matches!(shape, VecShape::I8x16 | VecShape::I16x8)
                    && let Some(d) = self.fusable(args[0], inst)
                    && let InstData::VBinary { op: BinaryOp::Umax, shape: s2, args: [x, y] } = *f.inst(d)
                    && s2 == shape
                {
                    let b_r = f.resolve(args[1]);
                    let (lhs, dup) = if f.resolve(y) == b_r {
                        (Some(x), y)
                    } else if f.resolve(x) == b_r {
                        (Some(y), x)
                    } else {
                        (None, y)
                    };
                    if let Some(lhs) = lhs {
                        self.fuse(d);
                        let rn = self.reg(lhs);
                        let rm = self.reg(args[1]);
                        self.consume(dup);
                        let op = if shape == VecShape::I8x16 { sse::PSUBUSB } else { sse::PSUBUSW };
                        self.emit(MInst::VAlu { wide: false,  op, comm: false, rd, rn, rm });
                        return Ok(());
                    }
                }
                // a - umin(a, b) -> psubusb (i8x16) / psubusw (i16x8): unsigned saturating subtraction.
                if op == BinaryOp::Isub
                    && matches!(shape, VecShape::I8x16 | VecShape::I16x8)
                    && let Some(d) = self.fusable(args[1], inst)
                    && let InstData::VBinary { op: BinaryOp::Umin, shape: s2, args: [x, y] } = *f.inst(d)
                    && s2 == shape
                {
                    let a_r = f.resolve(args[0]);
                    let (rhs, dup) = if f.resolve(x) == a_r {
                        (Some(y), x)
                    } else if f.resolve(y) == a_r {
                        (Some(x), y)
                    } else {
                        (None, x)
                    };
                    if let Some(rhs) = rhs {
                        self.fuse(d);
                        let rn = self.reg(args[0]);
                        let rm = self.reg(rhs);
                        self.consume(dup);
                        let op = if shape == VecShape::I8x16 { sse::PSUBUSB } else { sse::PSUBUSW };
                        self.emit(MInst::VAlu { wide: false,  op, comm: false, rd, rn, rm });
                        return Ok(());
                    }
                }
                let fp_comm = matches!(op, BinaryOp::Fadd | BinaryOp::Fmul)
                    && (self.decls.commute_float_nans
                        || self.is_known_non_nan_vec(args[0], shape)
                        || self.is_known_non_nan_vec(args[1], shape));
                if let Some((o, comm)) = self.native_vbinary128(op, shape, fp_comm) {
                    if let Some(mem) = self.v128_mem_operand(args[1], inst) {
                        let rn = self.reg(args[0]);
                        self.emit(MInst::VAluMem { wide: false,  op: o, rd, rn, mem });
                        return Ok(());
                    }
                    if comm && let Some(mem) = self.v128_mem_operand(args[0], inst) {
                        let rn = self.reg(args[1]);
                        self.emit(MInst::VAluMem { wide: false,  op: o, rd, rn, mem });
                        return Ok(());
                    }
                }
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.vbinary(op, shape, fp_comm, rd, rn, rm)?;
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
                            self.emit(MInst::VMovmsk { wide: true, op: sse::PMOVMSKB, rd, rn });
                            return Ok(());
                        }
                        VecShape::I32x8 | VecShape::F32x8 => {
                            let rn = self.reg(arg);
                            self.emit(MInst::VMovmsk { wide: true, op: sse::MOVMSKPS, rd, rn });
                            return Ok(());
                        }
                        VecShape::I64x4 | VecShape::F64x4 => {
                            let rn = self.reg(arg);
                            self.emit(MInst::VMovmsk { wide: true, op: sse::MOVMSKPD, rd, rn });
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
                        self.emit(MInst::VUnMem { wide: false,  op: sse::PHMINPOSUW, rd: min, mem });
                    } else {
                        let rn = self.reg(arg);
                        self.emit(MInst::VUn { wide: false,  op: sse::PHMINPOSUW, rd: min, rn });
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

    /// The reduction of a vector by an associative and commutative operation
    /// the lanes have natively (wrapping add, integer min and max, and float
    /// min/max), folded in halves: the high 128 bits onto the low ones, the
    /// high qword (`pshufd`), the high dword, then shifts within the low dword,
    /// and lane 0 read once. A byte sum ends in `psadbw`, which adds the eight
    /// low bytes exactly: its low byte is their wrapping sum. `log2(lanes)`
    /// vector operations instead of an extract and a scalar operation per
    /// lane, in one dependency chain. Float min/max use the left-biased
    /// vector op: a numeric lane always wins, and if every lane is NaN the
    /// leftmost one (quieted) is returned, matching the ordered scalar fold.
    /// Returns `false` (and emits nothing) for the other reductions.
    pub(super) fn vreduce_tree(&mut self, op: BinaryOp, shape: VecShape, rd: Reg, rn: Reg) -> R<bool> {
        let native = match op {
            BinaryOp::Iadd => true,
            BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax => {
                shape.lane_bits() < 64 || self.packed_qword_minmax(op, shape).is_some()
            }
            BinaryOp::Fmin | BinaryOp::Fmax => shape.is_float(),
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
        let lane_bits = shape.lane_bits();
        let fold = |me: &mut Self, acc: Reg, other: Reg| -> R<Reg> {
            let r = me.new_vec();
            me.vbinary(op, shape, false, r, acc, other)?;
            Ok(r)
        };
        let hi = self.new_vec();
        self.emit(MInst::VUnImm { wide: false,  op: sse::PSHUFD, rd: hi, rn: acc, imm: 0xEE });
        acc = fold(self, acc, hi)?;
        if op == BinaryOp::Iadd && lane_bits == 8 {
            let (zero, sum) = (self.vconst([0, 0]), self.new_vec());
            self.emit(MInst::VAlu { wide: false,  op: sse::PSADBW, comm: false, rd: sum, rn: acc, rm: zero });
            acc = sum;
        } else {
            if lane_bits <= 32 {
                let t = self.new_vec();
                self.emit(MInst::VUnImm { wide: false,  op: sse::PSHUFD, rd: t, rn: acc, imm: 0x55 });
                acc = fold(self, acc, t)?;
            }
            if lane_bits <= 16 {
                let t = self.new_vec();
                self.emit(MInst::VShiftImm { wide: false,  op: sse::PSHIFTD, ext: 2, rd: t, rn: acc, amt: 16 });
                acc = fold(self, acc, t)?;
            }
            if lane_bits == 8 {
                let t = self.new_vec();
                self.emit(MInst::VShiftImm { wide: false,  op: sse::PSHIFTW, ext: 2, rd: t, rn: acc, amt: 8 });
                acc = fold(self, acc, t)?;
            }
        }
        self.extract_lane(shape, 0, rd, acc);
        Ok(true)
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
                    self.emit(MInst::VAluMem { wide: true, op, rd, rn, mem });
                } else {
                    self.emit(MInst::VAluMem { wide: false,  op, rd, rn, mem });
                }
                return true;
            }
        }
        let (rn, rm) = (self.reg(a), self.reg(b));
        if wide {
            self.emit(MInst::VAlu { comm: false, wide: true, op, rd, rn, rm });
        } else {
            self.emit(MInst::VAlu { wide: false,  op, comm: true, rd, rn, rm });
        }
        true
    }

    /// A rotation of every lane by whole bytes is one `pshufb` (BLAKE3's
    /// `rot16` and `rot8`): the shifts of `(x << k) | (x >> (bits - k))`,
    /// also joined by `^` or `+` (their bits are apart). Fuses the shifts
    /// and returns `x` with the shuffle control of a 128-bit lane. A
    /// 256-bit rotation needs AVX2.
    fn byte_rotate(&mut self, inst: Inst, op: BinaryOp, shape: VecShape, args: [Value; 2]) -> Option<(Value, [u64; 2])> {
        let f = self.f;
        if !matches!(op, BinaryOp::Bor | BinaryOp::Bxor | BinaryOp::Iadd) || (shape.bits() == 256 && !self.c.avx2) {
            return None;
        }
        let (d0, d1) = (self.fusable(args[0], inst)?, self.fusable(args[1], inst)?);
        let (InstData::VBinary { op: o0, shape: lanes, args: a0 }, InstData::VBinary { op: o1, shape: s1, args: a1 }) = (*f.inst(d0), *f.inst(d1)) else {
            return None;
        };
        let (shl, shr) = match (o0, o1) {
            (BinaryOp::Ishl, BinaryOp::Ushr) => (a0, a1),
            (BinaryOp::Ushr, BinaryOp::Ishl) => (a1, a0),
            _ => return None,
        };
        if d0 == d1 || lanes != s1 || lanes.bits() != shape.bits() || lanes.is_float() || f.resolve(shl[0]) != f.resolve(shr[0]) {
            return None;
        }
        let count = |v: Value| if lanes.bits() == 256 { self.splat_const_256(v, lanes) } else { self.splat_const(v, lanes) };
        let (left, right) = (count(shl[1])?, count(shr[1])?);
        if left == 0 || right == 0 || left % 8 != 0 || left + right != u64::from(lanes.lane_bits()) {
            return None;
        }
        self.fuse(d0);
        self.fuse(d1);
        self.consume(shl[1]);
        self.consume(shr[0]);
        self.consume(shr[1]);
        // Byte `i` of a lane comes from byte `i - left / 8` of it.
        let (lane, by) = ((lanes.lane_bits() / 8) as usize, (left / 8) as usize);
        let mut m = [0u8; 16];
        for (i, b) in m.iter_mut().enumerate() {
            *b = (i - i % lane + (i % lane + lane - by) % lane) as u8;
        }
        Some((shl[0], [u64::from_le_bytes(m[..8].try_into().unwrap()), u64::from_le_bytes(m[8..].try_into().unwrap())]))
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

    fn native_vbinary128(&self, op: BinaryOp, shape: VecShape, fp_comm: bool) -> Option<(SseOp, bool)> {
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
            BinaryOp::Fadd => Some((if f32s { sse::ADDPS } else { sse::ADDPD }, fp_comm)),
            BinaryOp::Fsub => Some((if f32s { sse::SUBPS } else { sse::SUBPD }, false)),
            BinaryOp::Fmul => Some((if f32s { sse::MULPS } else { sse::MULPD }, fp_comm)),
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
            InstData::Shuffle { args, idx } => !signed && self.widens_low_dwords(args, idx),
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
            InstData::VConcat { args: [lo, hi] } => self.lanes_fit(lo, signed, depth) && self.lanes_fit(hi, signed, depth),
            InstData::Call { callee, .. } => {
                self.decls.func(callee).name == if signed { "__forge_x86_vpmovsxdq_256" } else { "__forge_x86_vpmovzxdq_256" }
            }
            _ => false,
        }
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
                self.emit(MInst::VShiftImm { wide: true, op: sse::PSHIFTQ, ext: 2, rd, rn, amt: 32 });
            } else {
                self.emit(MInst::VShiftImm { wide: false,  op: sse::PSHIFTQ, ext: 2, rd, rn, amt: 32 });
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
            self.emit(MInst::VUn { wide: false,  op: sse::PMOVZXDQ, rd, rn: packed });
            return;
        }
        let rn = self.reg(src);
        self.emit(MInst::VUn { wide: false,  op: sse::PMOVZXDQ, rd, rn });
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
                        self.emit(MInst::VUn { wide: true, op, rd, rn: t });
                        return;
                    }
                    VecShape::F32x8 => {
                        self.emit(MInst::VUn { wide: true, op: sse::BROADCASTSS, rd, rn });
                        return;
                    }
                    VecShape::F64x4 => {
                        self.emit(MInst::VUn { wide: true, op: sse::BROADCASTSD, rd, rn });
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
                    self.emit(MInst::VUn { wide: false,  op: sse::VPBROADCASTB, rd, rn: t });
                } else {
                    let z = self.new_vec();
                    self.emit(MInst::VConst { rd: z, bits: [0, 0] });
                    self.emit(MInst::VAlu { wide: false,  op: sse::PSHUFB, comm: false, rd, rn: t, rm: z });
                }
            }
            VecShape::I16x8 => {
                let t = self.new_vec();
                self.emit(MInst::GprToXmm { sz: Sz::L, rd: t, rn });
                if self.c.avx2 {
                    self.emit(MInst::VUn { wide: false,  op: sse::VPBROADCASTW, rd, rn: t });
                } else {
                    let u = self.new_vec();
                    self.emit(MInst::VUnImm { wide: false,  op: sse::PSHUFLW, rd: u, rn: t, imm: 0 });
                    self.emit(MInst::VUnImm { wide: false,  op: sse::PSHUFD, rd, rn: u, imm: 0 });
                }
            }
            VecShape::I32x4 => {
                let t = self.new_vec();
                self.emit(MInst::GprToXmm { sz: Sz::L, rd: t, rn });
                self.emit(MInst::VUnImm { wide: false,  op: sse::PSHUFD, rd, rn: t, imm: 0 });
            }
            VecShape::I64x2 => {
                let t = self.new_vec();
                self.emit(MInst::GprToXmm { sz: Sz::Q, rd: t, rn });
                self.emit(MInst::VUnImm { wide: false,  op: sse::PSHUFD, rd, rn: t, imm: 0x44 });
            }
            VecShape::F32x4 => self.emit(MInst::VUnImm { wide: false,  op: sse::PSHUFD, rd, rn, imm: 0 }),
            VecShape::F64x2 => self.emit(MInst::VUn { wide: false,  op: sse::MOVDDUP, rd, rn }),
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
                    self.emit(MInst::VUnImm { wide: false,  op: sse::PSHUFD, rd, rn, imm: lane });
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
            VecShape::F32x4 => self.emit(MInst::VAluImm { wide: false,  op: sse::INSERTPS, rd, rn, rm, imm: lane << 4 }),
            VecShape::F64x2 => {
                let op = if lane == 0 { sse::MOVSD } else { sse::MOVLHPS };
                self.emit(MInst::VAlu { wide: false,  op, comm: false, rd, rn, rm });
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
        self.emit(MInst::VAluImm { wide: false,  op, rd, rn, rm, imm });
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
        self.emit(MInst::VAluImm { wide: true, op, rd, rn, rm, imm });
    }

    pub(super) fn vbitmask128(&mut self, shape: VecShape, rd: Reg, rn: Reg) {
        match shape {
            VecShape::I8x16 => self.emit(MInst::VMovmsk { wide: false,  op: sse::PMOVMSKB, rd, rn }),
            VecShape::I32x4 | VecShape::F32x4 => self.emit(MInst::VMovmsk { wide: false,  op: sse::MOVMSKPS, rd, rn }),
            VecShape::I64x2 | VecShape::F64x2 => self.emit(MInst::VMovmsk { wide: false,  op: sse::MOVMSKPD, rd, rn }),
            VecShape::I16x8 => {
                // The high byte of every lane to the low 8 bytes, the rest zero.
                let t = self.new_vec();
                self.emit(MInst::VAluPoolV { op: sse::PSHUFB, rd: t, rn, bits: [0x0F0D_0B09_0705_0301, 0x8080_8080_8080_8080], wide: false });
                self.emit(MInst::VMovmsk { wide: false,  op: sse::PMOVMSKB, rd, rn: t });
            }
            _ => unreachable!("128-bit shape expected"),
        }
    }

    /// rd = (m & a) | (!m & b)
    fn vselect(&mut self, rd: Reg, m: Reg, a: Reg, b: Reg) {
        let (t1, t2) = (self.new_vec(), self.new_vec());
        self.emit(MInst::VAlu { wide: false,  op: sse::PAND, comm: true, rd: t1, rn: a, rm: m });
        self.emit(MInst::VAlu { wide: false,  op: sse::PANDN, comm: false, rd: t2, rn: m, rm: b });
        self.emit(MInst::VAlu { wide: false,  op: sse::POR, comm: true, rd, rn: t1, rm: t2 });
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
        let ones = self.vconst([u64::MAX, u64::MAX]);
        self.emit(MInst::VAlu { wide: false,  op: sse::PXOR, comm: true, rd, rn, rm: ones });
    }

    /// The add of `shape`'s lanes, for the integer lane widths x86 shifts:
    /// `x << 1` is `x + x`.
    fn lane_add(shape: VecShape) -> Option<SseOp> {
        match shape.lane_bits() {
            _ if shape.is_float() => None,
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
        // VEX 128-bit vpcmpeq*/vpcmpgt* accept unaligned memory operands.
        if self.c.avx {
            let s = size_of(shape) as usize;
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
                    self.emit(MInst::VAluMem { wide: false,  op, rd: t, rn, mem });
                    self.vnot(rd, t);
                } else {
                    self.emit(MInst::VAluMem { wide: false,  op, rd, rn, mem });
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
                self.emit(MInst::VAluMem { wide: true, op, rd: t, rn, mem });
                let ones = self.vconst256([u64::MAX; 4]);
                self.emit(MInst::VAlu { comm: false, wide: true, op: sse::PXOR, rd, rn: t, rm: ones });
            } else {
                self.emit(MInst::VAluMem { wide: true, op, rd, rn, mem });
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
        let (mut a, mut b) = (rn, rm);
        if !matches!(cc, IntCC::Eq | IntCC::Ne) && !cc.is_signed() {
            // Unsigned: flip the sign bits, then compare signed.
            let sign = self.vconst(Self::lane_splat(shape, 1 << (shape.lane_bits() - 1)));
            let (x, y) = (self.new_vec(), self.new_vec());
            self.emit(MInst::VAlu { wide: false,  op: sse::PXOR, comm: true, rd: x, rn: a, rm: sign });
            self.emit(MInst::VAlu { wide: false,  op: sse::PXOR, comm: true, rd: y, rn: b, rm: sign });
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
            self.emit(MInst::VAlu { wide: false,  op, comm: op == eq, rd: t, rn: x, rm: y });
            self.vnot(rd, t);
        } else {
            self.emit(MInst::VAlu { wide: false,  op, comm: op == eq, rd, rn: x, rm: y });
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
        let (mut a, mut b) = (rn, rm);
        if !matches!(cc, IntCC::Eq | IntCC::Ne) && !cc.is_signed() {
            let sign = self.vconst256(Self::lane_splat256(shape, 1 << (shape.lane_bits() - 1)));
            let (x, y) = (self.new_vec(), self.new_vec());
            self.emit(MInst::VAlu { comm: false, wide: true, op: sse::PXOR, rd: x, rn: a, rm: sign });
            self.emit(MInst::VAlu { comm: false, wide: true, op: sse::PXOR, rd: y, rn: b, rm: sign });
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
            self.emit(MInst::VAlu { comm: false, wide: true, op, rd: t, rn: x, rm: y });
            let ones = self.vconst256([u64::MAX; 4]);
            self.emit(MInst::VAlu { comm: false, wide: true, op: sse::PXOR, rd, rn: t, rm: ones });
        } else {
            self.emit(MInst::VAlu { comm: false, wide: true, op, rd, rn: x, rm: y });
        }
    }

    /// Lowers a `VSelect` whose mask is a single-use float comparison: the
    /// vector form of the scalar `select_min_max` and `select_fcmp_zero`
    /// peepholes in `lower.rs`. Returns whether it emitted the select.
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
                    self.emit(MInst::VAlu { comm: false, wide: true, op, rd, rn, rm });
                } else {
                    // `comm: false`: the source order decides which operand a
                    // NaN or a zero pair returns.
                    self.emit(MInst::VAlu { wide: false,  op, comm: false, rd, rn, rm });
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
                self.emit(MInst::VAluImm { wide: true, op: cmp_op, rd: mask, rn: rl, rm: rr, imm });
                self.emit(MInst::VAlu { comm: false, wide: true, op: sse::ANDPS, rd, rn: mask, rm: rv });
            } else {
                self.emit(MInst::VAluImm { wide: false,  op: cmp_op, rd: mask, rn: rl, rm: rr, imm });
                self.emit(MInst::VAlu { wide: false,  op: sse::ANDPS, comm: true, rd, rn: mask, rm: rv });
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
                        self.emit(MInst::VUn { wide: true, op, rd, rn });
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
                            self.emit(MInst::VAlu { comm: false, wide: true, op, rd, rn, rm });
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
                        self.emit(MInst::VexBlendv { op: sse::VPBLENDVB, wide: true, rd, rn: b, rm: a, mask });
                        return;
                    }
                }
            }
            // Any VIcmp produces all-0s/all-1s per lane, so byte bit 7 equals every bit.
            if matches!(self.f.value_inst_data(self.f.resolve(m_val)), Some(InstData::VIcmp { .. })) {
                let m = self.reg(m_val);
                let a = self.reg(a_val);
                let b = self.reg(b_val);
                self.emit(MInst::VexBlendv { op: sse::VPBLENDVB, wide: true, rd, rn: b, rm: a, mask: m });
                return;
            }
        }
        let m = self.reg(m_val);
        let a = self.reg(a_val);
        let b = self.reg(b_val);
        let (t1, t2) = (self.new_vec(), self.new_vec());
        let (and_op, andn_op, or_op) = if self.c.avx2 {
            (sse::PAND, sse::PANDN, sse::POR)
        } else {
            (sse::ANDPS, sse::ANDNPS, sse::ORPS)
        };
        self.emit(MInst::VAlu { comm: false, wide: true, op: and_op, rd: t1, rn: a, rm: m });
        self.emit(MInst::VAlu { comm: false, wide: true, op: andn_op, rd: t2, rn: m, rm: b });
        self.emit(MInst::VAlu { comm: false, wide: true, op: or_op, rd, rn: t1, rm: t2 });
    }

    fn lower_vbinary256(&mut self, inst: Inst, op: BinaryOp, shape: VecShape, args: [Value; 2], rd: Reg) -> R<()> {
        if self.try_lower_duplicated_u16_shift_256(inst, op, shape, args, rd) {
            return Ok(());
        }
        // vpandn / vandnps: (~a) & b or a & (~b).
        if op == BinaryOp::Band {
            if let Some(a) = self.fuse_bnot_256(args[0], shape, inst) {
                let rn = self.reg(a);
                let rm = self.reg(args[1]);
                let o = if self.c.avx2 { sse::PANDN } else { sse::ANDNPS };
                self.emit(MInst::VAlu { comm: false, wide: true, op: o, rd, rn, rm });
                return Ok(());
            }
            if let Some(b) = self.fuse_bnot_256(args[1], shape, inst) {
                let rn = self.reg(b);
                let rm = self.reg(args[0]);
                let o = if self.c.avx2 { sse::PANDN } else { sse::ANDNPS };
                self.emit(MInst::VAlu { comm: false, wide: true, op: o, rd, rn, rm });
                return Ok(());
            }
        }
        if self.c.avx2 {
            // 64-bit multiplies whose lanes fit in u32 or i32 -> vpmuludq / vpmuldq.
            if op == BinaryOp::Imul && shape == VecShape::I64x4 && let Some(mul) = self.widening_mul(args) {
                let rn = self.low_dwords_reg(args[0], inst);
                let rm = self.low_dwords_reg(args[1], inst);
                self.emit(MInst::VAlu { comm: false, wide: true, op: mul, rd, rn, rm });
                return Ok(());
            }
            // Shifts by a constant splat -> vpsll/vpsrl/vpsra immediate.
            if matches!(op, BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr)
                && let Some(k) = self.splat_const_256(args[1], shape)
            {
                let k = (k % shape.lane_bits() as u64) as u8;
                if k == 0 {
                    self.consume(args[1]);
                    let rn = self.reg(args[0]);
                    self.emit(MInst::VMov { rd, rn });
                    return Ok(());
                }
                if op == BinaryOp::Ishl
                    && k == 1
                    && let Some(add) = Self::lane_add(shape)
                {
                    self.consume(args[1]);
                    let rn = self.reg(args[0]);
                    self.emit(MInst::VAlu { comm: false, wide: true, op: add, rd, rn, rm: rn });
                    return Ok(());
                }
                if shape == VecShape::I8x32 && matches!(op, BinaryOp::Ishl | BinaryOp::Ushr) {
                    let rn = self.reg(args[0]);
                    self.consume(args[1]);
                    let (ext, lane_mask) = if op == BinaryOp::Ishl {
                        (6, (0xffu8 << k) as u64)
                    } else {
                        (2, (0xffu8 >> k) as u64)
                    };
                    let t = self.new_vec();
                    self.emit(MInst::VShiftImm { wide: true, op: sse::PSHIFTW, ext, rd: t, rn, amt: k });
                    let m = self.vconst256(Self::lane_splat256(VecShape::I8x32, lane_mask));
                    self.emit(MInst::VAlu { comm: false, wide: true, op: sse::PAND, rd, rn: t, rm: m });
                    return Ok(());
                }
                let grp = match shape {
                    VecShape::I16x16 => Some(sse::PSHIFTW),
                    VecShape::I32x8 => Some(sse::PSHIFTD),
                    VecShape::I64x4 if op != BinaryOp::Sshr => Some(sse::PSHIFTQ),
                    _ => None,
                };
                if let Some(grp) = grp {
                    let rn = self.reg(args[0]);
                    self.consume(args[1]);
                    let ext = match op {
                        BinaryOp::Ishl => 6,
                        BinaryOp::Ushr => 2,
                        _ => 4,
                    };
                    self.emit(MInst::VShiftImm { wide: true, op: grp, ext, rd, rn, amt: k });
                    return Ok(());
                }
            }
            // Per-lane variable shifts on i32x8 / i64x4 (wrapping count mod lane width).
            if matches!(op, BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr) {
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
                    self.emit(MInst::VAlu { comm: false, wide: true, op: sse::PAND, rd: masked, rn: rm, rm: mconst });
                    self.emit(MInst::VAlu { comm: false, wide: true, op: vop, rd, rn, rm: masked });
                    return Ok(());
                }
            }
        }
        if let Some(o) = self.native_vbinary256(op, shape) {
            let comm = match op {
                BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor | BinaryOp::Iadd | BinaryOp::Imul
                | BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax => true,
                BinaryOp::Fadd | BinaryOp::Fmul => {
                    self.decls.commute_float_nans
                        || self.is_known_non_nan_vec(args[0], shape)
                        || self.is_known_non_nan_vec(args[1], shape)
                }
                _ => false,
            };
            if let Some(mem) = self.mem_operand(args[1], inst, Type::V256) {
                let rn = self.reg(args[0]);
                self.emit(MInst::VAluMem { wide: true, op: o, rd, rn, mem });
                return Ok(());
            }
            if comm && let Some(mem) = self.mem_operand(args[0], inst, Type::V256) {
                let rn = self.reg(args[1]);
                self.emit(MInst::VAluMem { wide: true, op: o, rd, rn, mem });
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
        self.emit(MInst::VUnImm { wide: false,  op: sse::PSHUFD, rd, rn, imm: 0x50 });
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
            self.emit(MInst::VUnMem { wide: false,  op: sse::CVTDQ2PD, rd, mem });
            return true;
        }
        let rn = self.reg(src);
        self.emit(MInst::VUn { wide: false,  op: sse::CVTDQ2PD, rd, rn });
        true
    }

    pub(super) fn vunary(&mut self, op: UnaryOp, shape: VecShape, rd: Reg, rn: Reg) -> R<()> {
        if shape.bits() == 256 {
            let f32s = shape == VecShape::F32x8;
            match op {
                UnaryOp::Bnot => {
                    let ones = self.new_vec();
                    self.emit(MInst::VConst256 { rd: ones, bits: [u64::MAX; 4] });
                    let o = if self.c.avx2 { sse::PXOR } else { sse::XORPS };
                    self.emit(MInst::VAlu { comm: false, wide: true, op: o, rd, rn, rm: ones });
                    return Ok(());
                }
                UnaryOp::Ineg if self.c.avx2 && !shape.is_float() => {
                    let z = self.vconst256([0; 4]);
                    let sub = [sse::PSUBB, sse::PSUBW, sse::PSUBD, sse::PSUBQ][size_of(shape) as usize];
                    self.emit(MInst::VAlu { comm: false, wide: true, op: sub, rd, rn: z, rm: rn });
                    return Ok(());
                }
                UnaryOp::Fneg | UnaryOp::Fabs => {
                    let sign = 1u64 << (shape.lane_bits() - 1);
                    let (mask, o) = if op == UnaryOp::Fneg { (sign, sse::XORPS) } else { (!sign, sse::ANDPS) };
                    let [w0, w1] = Self::lane_splat(shape.half(), mask);
                    let c = self.new_vec();
                    self.emit(MInst::VConst256 { rd: c, bits: [w0, w1, w0, w1] });
                    self.emit(MInst::VAlu { comm: false, wide: true, op: o, rd, rn, rm: c });
                    return Ok(());
                }
                UnaryOp::Sqrt => {
                    let o = if f32s { sse::SQRTPS } else { sse::SQRTPD };
                    self.emit(MInst::VUn { wide: true, op: o, rd, rn });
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
                    self.emit(MInst::VUnImm { wide: true, op: o, rd, rn, imm });
                    return Ok(());
                }
                UnaryOp::SToF if f32s => {
                    self.emit(MInst::VUn { wide: true, op: sse::CVTDQ2PS, rd, rn });
                    return Ok(());
                }
                UnaryOp::UToF if f32s && self.c.avx2 => {
                    // Exact IEEE-754 u32 -> f32 with a single rounding step:
                    // lo = u & 0xFFFF (exact in f32), hi = (u >> 16) (exact in f32),
                    // hi * 65536.0 (exact power-of-2 scale), then one vaddps rounds lo + hi*2^16.
                    let mask = self.vconst256(Self::lane_splat256(VecShape::I32x8, 0xffff));
                    let scale = self.vconst256(Self::lane_splat256(VecShape::F32x8, 65536.0f32.to_bits() as u64));
                    let (lo, hi, lo_f, hi_f, hi_s) = (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
                    self.emit(MInst::VAlu { comm: false, wide: true, op: sse::PAND, rd: lo, rn, rm: mask });
                    self.emit(MInst::VShiftImm { wide: true, op: sse::PSHIFTD, ext: 2, rd: hi, rn, amt: 16 });
                    self.emit(MInst::VUn { wide: true, op: sse::CVTDQ2PS, rd: lo_f, rn: lo });
                    self.emit(MInst::VUn { wide: true, op: sse::CVTDQ2PS, rd: hi_f, rn: hi });
                    self.emit(MInst::VAlu { comm: false, wide: true, op: sse::MULPS, rd: hi_s, rn: hi_f, rm: scale });
                    self.emit(MInst::VAlu { comm: false, wide: true, op: sse::ADDPS, rd, rn: lo_f, rm: hi_s });
                    return Ok(());
                }
                _ => {
                    let hi = self.new_vec();
                    self.emit(MInst::VHalfHi { rd: hi, rn });
                    let (r_lo, r_hi) = (self.new_vec(), self.new_vec());
                    self.vunary(op, shape.half(), r_lo, rn)?;
                    self.vunary(op, shape.half(), r_hi, hi)?;
                    self.emit(MInst::VConcat { rd, lo: r_lo, hi: r_hi });
                    return Ok(());
                }
            }
        }
        let s = size_of(shape) as usize;
        let f32s = shape == VecShape::F32x4;
        match op {
            UnaryOp::Ineg if !shape.is_float() => {
                let z = self.vconst([0, 0]);
                let sub = [sse::PSUBB, sse::PSUBW, sse::PSUBD, sse::PSUBQ][s];
                self.emit(MInst::VAlu { wide: false,  op: sub, comm: false, rd, rn: z, rm: rn });
            }
            UnaryOp::Bnot => self.vnot(rd, rn),
            UnaryOp::Fneg | UnaryOp::Fabs => {
                let sign = 1u64 << (shape.lane_bits() - 1);
                let (mask, o) = if op == UnaryOp::Fneg { (sign, sse::XORPS) } else { (!sign, sse::ANDPS) };
                self.emit(MInst::VAluPoolV { op: o, rd, rn, bits: Self::lane_splat(shape, mask), wide: false });
            }
            UnaryOp::Sqrt => self.emit(MInst::VUn { op: if f32s { sse::SQRTPS } else { sse::SQRTPD }, wide: false, rd, rn }),
            UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::FTrunc | UnaryOp::Nearest => {
                let imm = match op {
                    UnaryOp::Floor => 9,
                    UnaryOp::Ceil => 10,
                    UnaryOp::FTrunc => 11,
                    _ => 8,
                };
                self.emit(MInst::VUnImm { op: if f32s { sse::ROUNDPS } else { sse::ROUNDPD }, wide: false, rd, rn, imm });
            }
            UnaryOp::SToF if f32s => self.emit(MInst::VUn { wide: false,  op: sse::CVTDQ2PS, rd, rn }),
            UnaryOp::UToF if f32s => {
                // Exact IEEE-754 u32 -> f32 with a single rounding step.
                let mask = self.vconst(Self::lane_splat(VecShape::I32x4, 0xffff));
                let scale = self.vconst(Self::lane_splat(VecShape::F32x4, 65536.0f32.to_bits() as u64));
                let (lo, hi, lo_f, hi_f, hi_s) = (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
                self.emit(MInst::VAlu { wide: false,  op: sse::PAND, comm: true, rd: lo, rn, rm: mask });
                self.emit(MInst::VShiftImm { wide: false,  op: sse::PSHIFTD, ext: 2, rd: hi, rn, amt: 16 });
                self.emit(MInst::VUn { wide: false,  op: sse::CVTDQ2PS, rd: lo_f, rn: lo });
                self.emit(MInst::VUn { wide: false,  op: sse::CVTDQ2PS, rd: hi_f, rn: hi });
                self.emit(MInst::VAlu { wide: false,  op: sse::MULPS, comm: true, rd: hi_s, rn: hi_f, rm: scale });
                self.emit(MInst::VAlu { wide: false,  op: sse::ADDPS, comm: true, rd, rn: lo_f, rm: hi_s });
            }
            UnaryOp::SToF | UnaryOp::UToF => {
                let from = shape.as_int();
                self.lanewise(shape, from, rd, rn, None, &mut |me, r, x, _| me.unary_rr(op, from.lane_ty(), shape.lane_ty(), r, x))?;
            }
            UnaryOp::FToSSat | UnaryOp::FToUSat => {
                let from = shape.as_float().unwrap();
                self.lanewise(shape, from, rd, rn, None, &mut |me, r, x, _| me.unary_rr(op, from.lane_ty(), shape.lane_ty(), r, x))?;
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
            BinaryOp::Fadd => Some(if f32s { sse::ADDPS } else { sse::ADDPD }),
            BinaryOp::Fsub => Some(if f32s { sse::SUBPS } else { sse::SUBPD }),
            BinaryOp::Fmul => Some(if f32s { sse::MULPS } else { sse::MULPD }),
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

    pub(super) fn vbinary256(&mut self, op: BinaryOp, shape: VecShape, rd: Reg, rn: Reg, rm: Reg) -> R<()> {
        if self.qword_evex(op, shape, rd, rn, rm) {
            return Ok(());
        }
        let f32s = shape == VecShape::F32x8;
        if let Some(o) = self.native_vbinary256(op, shape) {
            self.emit(MInst::VAlu { comm: false, wide: true, op: o, rd, rn, rm });
            return Ok(());
        }
        match op {
            BinaryOp::Imul if self.c.avx2 && shape == VecShape::I64x4 => {
                self.mul_qwords_avx2(rd, rn, rm, true);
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
                let (t1, t2, ma, mb, u, v) =
                    (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
                self.emit(MInst::VAlu { comm: false, wide: true, op: o, rd: t1, rn, rm });
                self.emit(MInst::VAlu { comm: false, wide: true, op: o, rd: t2, rn: rm, rm: rn });
                self.emit(MInst::VAluImm { wide: true, op: cmp, rd: ma, rn, rm: rn, imm: 3 });
                self.emit(MInst::VAluImm { wide: true, op: cmp, rd: mb, rn: rm, rm, imm: 3 });
                if op == BinaryOp::Fmin {
                    self.emit(MInst::VAlu { comm: false, wide: true, op: sse::ANDNPS, rd: v, rn: ma, rm: t2 });
                    self.emit(MInst::VAlu { comm: false, wide: true, op: sse::ORPS, rd: u, rn: t1, rm: v });
                } else {
                    self.emit(MInst::VAlu { comm: false, wide: true, op: sse::ORPS, rd: v, rn: ma, rm: t2 });
                    self.emit(MInst::VAlu { comm: false, wide: true, op: sse::ANDPS, rd: u, rn: t1, rm: v });
                }
                let (s1, s2, r, zero) = (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
                self.emit(MInst::VAlu { comm: false, wide: true, op: sse::ANDPS, rd: s1, rn: t2, rm: mb });
                self.emit(MInst::VAlu { comm: false, wide: true, op: sse::ANDNPS, rd: s2, rn: mb, rm: u });
                self.emit(MInst::VAlu { comm: false, wide: true, op: sse::ORPS, rd: r, rn: s1, rm: s2 });
                self.emit(MInst::VConst256 { rd: zero, bits: [0; 4] });
                self.emit(MInst::VAlu { op: if f32s { sse::SUBPS } else { sse::SUBPD }, comm: false, wide: true, rd, rn: r, rm: zero });
                return Ok(());
            }
            BinaryOp::Fcopysign => {
                let [w0, w1] = Self::lane_splat(shape.half(), 1 << (shape.lane_bits() - 1));
                let (sign, s1, s2) = (self.new_vec(), self.new_vec(), self.new_vec());
                self.emit(MInst::VConst256 { rd: sign, bits: [w0, w1, w0, w1] });
                self.emit(MInst::VAlu { comm: false, wide: true, op: sse::ANDPS, rd: s1, rn: rm, rm: sign });
                self.emit(MInst::VAlu { comm: false, wide: true, op: sse::ANDNPS, rd: s2, rn: sign, rm: rn });
                self.emit(MInst::VAlu { comm: false, wide: true, op: sse::ORPS, rd, rn: s1, rm: s2 });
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

    fn vbinary(&mut self, op: BinaryOp, shape: VecShape, fp_comm: bool, rd: Reg, rn: Reg, rm: Reg) -> R<()> {
        if self.qword_evex(op, shape, rd, rn, rm) {
            return Ok(());
        }
        let f32s = shape == VecShape::F32x4;
        if let Some((o, comm)) = self.native_vbinary128(op, shape, fp_comm) {
            self.emit(MInst::VAlu { wide: false,  op: o, comm, rd, rn, rm });
            return Ok(());
        }
        match op {
            BinaryOp::Imul if self.c.avx2 && shape == VecShape::I64x2 => {
                self.mul_qwords_avx2(rd, rn, rm, false);
            }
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
                let (t1, t2, ma, mb, u, v) =
                    (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
                self.emit(MInst::VAlu { wide: false,  op: o, comm: false, rd: t1, rn, rm });
                self.emit(MInst::VAlu { wide: false,  op: o, comm: false, rd: t2, rn: rm, rm: rn });
                self.emit(MInst::VAluImm { wide: false,  op: cmp, rd: ma, rn, rm: rn, imm: 3 });
                self.emit(MInst::VAluImm { wide: false,  op: cmp, rd: mb, rn: rm, rm, imm: 3 });
                if op == BinaryOp::Fmin {
                    // u = t1 | (!ma & t2)
                    self.emit(MInst::VAlu { wide: false,  op: sse::PANDN, comm: false, rd: v, rn: ma, rm: t2 });
                    self.emit(MInst::VAlu { wide: false,  op: sse::POR, comm: true, rd: u, rn: t1, rm: v });
                } else {
                    // u = t1 & (ma | t2)
                    self.emit(MInst::VAlu { wide: false,  op: sse::POR, comm: true, rd: v, rn: ma, rm: t2 });
                    self.emit(MInst::VAlu { wide: false,  op: sse::PAND, comm: true, rd: u, rn: t1, rm: v });
                }
                // r = mb ? t2 : u, and rd = r - 0: r, but for the lanes
                // where both are NaN, which get the first one (t2) quieted
                // as the reference has it.
                let (r, zero) = (self.new_vec(), self.vconst([0, 0]));
                self.vselect(r, mb, t2, u);
                self.emit(MInst::VAlu { op: if f32s { sse::SUBPS } else { sse::SUBPD }, comm: false, wide: false, rd, rn: r, rm: zero });
            }
            BinaryOp::Fcopysign => {
                let sign = self.vconst(Self::lane_splat(shape, 1 << (shape.lane_bits() - 1)));
                self.vselect(rd, sign, rm, rn);
            }
            _ => {
                let lt = shape.lane_ty();
                self.lanewise(shape, shape, rd, rn, Some(rm), &mut |me, r, x, y| me.binary_rrr(op, lt, r, x, y.unwrap()))?;
            }
        }
        Ok(())
    }

    /// Multiply modulo 2^64. A dword swap and `pmulld` put the low 32
    /// bits of the two cross products in each qword. Add those modulo 2^32,
    /// shift the sum into the high dword, and add the full low-by-low product.
    fn mul_qwords_avx2(&mut self, rd: Reg, a: Reg, b: Reg, wide: bool) {
        let (swapped, cross, hi, sum, shifted, low) =
            (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
        if wide {
            self.emit(MInst::VUnImm { wide: true, op: sse::PSHUFD, rd: swapped, rn: b, imm: 0xB1 });
            self.emit(MInst::VAlu { comm: false, wide: true, op: sse::PMULLD, rd: cross, rn: a, rm: swapped });
            self.emit(MInst::VShiftImm { wide: true, op: sse::PSHIFTQ, ext: 2, rd: hi, rn: cross, amt: 32 });
            self.emit(MInst::VAlu { comm: false, wide: true, op: sse::PADDD, rd: sum, rn: cross, rm: hi });
            self.emit(MInst::VShiftImm { wide: true, op: sse::PSHIFTQ, ext: 6, rd: shifted, rn: sum, amt: 32 });
            self.emit(MInst::VAlu { comm: false, wide: true, op: sse::PMULUDQ, rd: low, rn: a, rm: b });
            self.emit(MInst::VAlu { comm: false, wide: true, op: sse::PADDQ, rd, rn: low, rm: shifted });
        } else {
            self.emit(MInst::VUnImm { wide: false,  op: sse::PSHUFD, rd: swapped, rn: b, imm: 0xB1 });
            self.emit(MInst::VAlu { wide: false,  op: sse::PMULLD, comm: true, rd: cross, rn: a, rm: swapped });
            self.emit(MInst::VShiftImm { wide: false,  op: sse::PSHIFTQ, ext: 2, rd: hi, rn: cross, amt: 32 });
            self.emit(MInst::VAlu { wide: false,  op: sse::PADDD, comm: true, rd: sum, rn: cross, rm: hi });
            self.emit(MInst::VShiftImm { wide: false,  op: sse::PSHIFTQ, ext: 6, rd: shifted, rn: sum, amt: 32 });
            self.emit(MInst::VAlu { wide: false,  op: sse::PMULUDQ, comm: true, rd: low, rn: a, rm: b });
            self.emit(MInst::VAlu { wide: false,  op: sse::PADDQ, comm: true, rd, rn: low, rm: shifted });
        }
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
            self.emit(MInst::VAlu { comm: false, wide: true, op: sse::PMULLW, rd: even, rn, rm });
            self.emit(MInst::VAlu { comm: false, wide: true, op: sse::PAND, rd: low, rn: even, rm: mask });
            self.emit(MInst::VShiftImm { wide: true, op: sse::PSHIFTW, ext: 2, rd: a_odd, rn, amt: 8 });
            self.emit(MInst::VAlu { comm: false, wide: true, op: sse::PANDN, rd: b_odd, rn: mask, rm });
            self.emit(MInst::VAlu { comm: false, wide: true, op: sse::PMULLW, rd: odd, rn: a_odd, rm: b_odd });
            self.emit(MInst::VAlu { comm: false, wide: true, op: sse::POR, rd, rn: low, rm: odd });
        } else {
            self.emit(MInst::VConst { rd: mask, bits: [LOW_BYTES; 2] });
            self.emit(MInst::VAlu { wide: false,  op: sse::PMULLW, comm: true, rd: even, rn, rm });
            self.emit(MInst::VAlu { wide: false,  op: sse::PAND, comm: true, rd: low, rn: even, rm: mask });
            self.emit(MInst::VShiftImm { wide: false,  op: sse::PSHIFTW, ext: 2, rd: a_odd, rn, amt: 8 });
            self.emit(MInst::VAlu { wide: false,  op: sse::PANDN, comm: false, rd: b_odd, rn: mask, rm });
            self.emit(MInst::VAlu { wide: false,  op: sse::PMULLW, comm: true, rd: odd, rn: a_odd, rm: b_odd });
            self.emit(MInst::VAlu { wide: false,  op: sse::POR, comm: true, rd, rn: low, rm: odd });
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

#[cfg(test)]
mod tests {
    use super::*;

    const MASK: &str = "0xffffffff, 0xffffffff";

    fn lower_parts(ir: &str) -> (Vec<MInst>, Vec<MBlock>) {
        let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
        forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{ir}"));
        let (_, f) = m.defined_funcs().next().unwrap();
        let wide = f.uses_v256();
        let mut features = crate::X86Features::of(&m.decls, f);
        if wide { (features.avx, features.avx2) = (true, true); }
        let mut c = LowerCtx::default();
        c.set_features(features, wide, false);
        Lower { f, decls: &m.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        (c.insts, c.mblocks)
    }

    fn lower(ir: &str) -> Vec<MInst> { lower_parts(ir).0 }
    fn f128(body: &str) -> Vec<MInst> { lower(&format!("func @f(v128, v128) -> v128 export {{\nblock0(a: v128, b: v128):\n{body}\n  return r\n}}")) }
    fn f256(body: &str) -> Vec<MInst> {
        lower(&format!("decl @__forge_x86_vpmovsxdq_256(v128) -> v256 import\ndecl @__forge_x86_vpmovzxdq_256(v128) -> v256 import\nfunc @f(v256, v256) -> v256 export target_features \"avx2\" {{\nblock0(a: v256, b: v256):\n{body}\n  return r\n}}"))
    }
    fn n(insts: &[MInst], f: impl Fn(&MInst) -> bool) -> usize { insts.iter().filter(|i| f(i)).count() }
    fn count(insts: &[MInst], op: SseOp) -> usize { n(insts, |i| matches!(i, MInst::VAlu { op: o, .. } if *o == op)) }
    fn scalarized(insts: &[MInst]) -> bool {
        insts.iter().any(|i| matches!(i, MInst::Alu { op: AluOp::Imul, .. } | MInst::Load { mem: AMode::Slot { .. }, .. } | MInst::Store { mem: AMode::Slot { .. }, .. }))
    }

    #[track_caller]
    fn assert_only_mul(insts: &[MInst], op: SseOp, k: usize) {
        assert_eq!((count(insts, op), scalarized(insts)), (k, false), "{insts:#?}");
        assert_eq!(n(insts, |i| matches!(i, MInst::VAlu { .. } | MInst::VAluImm { .. } | MInst::VUn { .. } | MInst::VUnImm { .. } | MInst::VShiftImm { .. } | MInst::VConst { .. } | MInst::VConst256 { .. })), k, "{insts:#?}");
    }

    #[test]
    fn pmovzx_loop_inc_qword_minmax_and_dword_to_double() {
        // pmovzx preserves splat load before aliasing store.
        for (ty, widen) in [("v256", "call @__forge_x86_vpmovzxbd_256(ys)"), ("v128", "shuffle ys, z, [0, 1, 16, 17, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23]")] {
            let insts = lower(&format!("decl @__forge_x86_vpmovzxbd_256(v128) -> v256 import\nfunc @f(i64, i64) -> {ty} export target_features \"avx2\" {{\nblock0(p: i64, v: i64):\n  z = vconst 0, 0\n  yl = load.f64 p\n  ys = splat.f64x2 yl\n  store v, p\n  r = {widen}\n  return r\n}}"));
            let store = insts.iter().position(|mi| matches!(mi, MInst::Store { .. })).unwrap();
            assert!(insts[..store].iter().any(|mi| matches!(mi, MInst::Load { .. })));
        }
        // Loop increment follows last scaled vector read.
        let insts = lower("func @sum(i64, i64) -> v128 export {\nblock0(p: i64, n: i64):\n  zero = iconst.i64 0\n  z = vconst 0, 0\n  jump block1(zero, z)\nblock1(i: i64, acc: v128):\n  step = iconst.i64 2\n  next = iadd i, step\n  scale = iconst.i64 3\n  off = ishl i, scale\n  addr = iadd p, off\n  x = load.v128 addr\n  sum = viadd.i32x4 x, acc\n  again = icmp ult next, n\n  brif again, block1(next, sum), block2\nblock2:\n  return sum\n}");
        let load = insts.iter().position(|mi| matches!(mi, MInst::Load { mem: AMode::Index { shift: 3, .. }, .. })).unwrap();
        let inc = insts.iter().position(|mi| matches!(mi, MInst::AluImm { op: AluOp::Add, imm: 2, .. })).unwrap();
        assert!(load < inc);

        // Qword minmax load folding and reduction only with VL.
        for (ty, shape, ll) in [("v128", "i64x2", VecLen::L128), ("v256", "i64x4", VecLen::L256)] {
            for (op, evex_op) in [("smin", &evex::VPMINSQ), ("smax", &evex::VPMAXSQ), ("umin", &evex::VPMINUQ), ("umax", &evex::VPMAXUQ)] {
                for features in ["avx2", "avx512f", "avx512f,avx512vl"] {
                    for flag in ["notrap", "volatile"] {
                        let insts = lower(&format!("func @f(ptr, {ty}) -> i64 export target_features \"{features}\" {{\nblock0(p: ptr, seed: {ty}):\n  x = load.{ty} {flag} p\n  v = v{op}.{shape} seed, x\n  r = vreduce_{op}.{shape} v\n  return r\n}}"));
                        let native = features.contains("avx512vl");
                        assert_eq!(n(&insts, |i| matches!(i, MInst::EvexBinMem { op, ll: l, .. } if op.name == evex_op.name && *l == ll)), usize::from(native && flag != "volatile"));
                        assert_eq!(n(&insts, |i| matches!(i, MInst::Evex { op, .. } if op.name == evex_op.name)), if native { usize::from(ty == "v256") + 1 + usize::from(flag == "volatile") } else { 0 });
                    }
                }
            }
        }

        // Signed dword -> double packed cvtdq2pd, safe memory fold, and compare-mask pshufd 0x50.
        for sh in ["[0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 16, 17, 18, 19]", "[0, 1, 2, 3, 16, 16, 16, 16, 4, 5, 6, 7, 16, 16, 16, 16]", "[4, 5, 6, 7, 16, 16, 16, 16, 0, 1, 2, 3, 16, 16, 16, 16]"] {
            for sign in [0x8000_0000u64, 0x4000_0000] {
                let insts = f128(&format!("  z = vconst 0, 0\n  w = shuffle a, z, {sh}\n  k = vconst {sign}, {sign}\n  x = vbxor.i64x2 w, k\n  y = visub.i64x2 x, k\n  r = vstof.f64x2 y"));
                assert_eq!(n(&insts, |i| matches!(i, MInst::VUn { op: sse::CVTDQ2PD, .. })), usize::from(sign == 0x8000_0000 && sh.starts_with("[0,")));
            }
        }
        let (ld, vld, ins, wr) = ("  l = load.i64 p+8\n", "  l = load.i64 volatile p+8\n", "  v = insertlane.i64x2 z, l, 0\n", "  store q, p+8\n");
        for (src, after, folded) in [([ld, ins, ""], "", true), ([vld, ins, ""], "", false), ([ld, wr, ins], "", false), ([ld, ins, wr], "", false), ([ld, ins, ""], "  store l, q+16\n", false), ([ld, ins, ""], "  store v, q+16\n", false)] {
            for feat in ["sse2", "avx"] {
                let insts = lower(&format!("func @f(i64, i64) export target_features \"{feat}\" {{\nblock0(p: i64, q: i64):\n  z = vconst 0, 0\n{}  w = shuffle v, z, [0, 1, 2, 3, 16, 16, 16, 16, 4, 5, 6, 7, 16, 16, 16, 16]\n  k = vconst 0x80000000, 0x80000000\n  x = vbxor.i64x2 w, k\n  y = visub.i64x2 x, k\n  r = vstof.f64x2 y\n  store r, q\n{after}  return\n}}", src.concat()));
                assert_eq!((n(&insts, |i| matches!(i, MInst::VUnMem { op: sse::CVTDQ2PD, mem: AMode::Base { disp: 8, .. }, .. })), n(&insts, |i| matches!(i, MInst::VUn { op: sse::CVTDQ2PD, .. })), n(&insts, |i| matches!(i, MInst::Load { .. }))), if folded { (1, 0, 0) } else { (0, 1, 1) });
            }
        }
        for s in ["a", "m"] {
            let insts = f128(&format!("  m = vicmp.i32x4 eq a, b\n  z = vconst 0, 0\n  w = shuffle {s}, z, [0, 1, 2, 3, 16, 16, 16, 16, 4, 5, 6, 7, 16, 16, 16, 16]\n  k = vconst 0x80000000, 0x80000000\n  x = vbxor.i64x2 w, k\n  r = visub.i64x2 x, k"));
            assert_eq!(n(&insts, |i| matches!(i, MInst::VUnImm { op: sse::PSHUFD, imm: 0x50, .. })), usize::from(s == "m"));
        }

        // Delayed pointer updates respect dependencies and debug locations.
        let [p, q, d, other] = [0, 1, 2, 3].map(|i| Reg::vreg(VReg(i)));
        let add = MInst::AluImm { op: AluOp::Add, sz: Sz::Q, flags: false, rd: q, rn: p, imm: 64 };
        let read = |base| MInst::Load { op: LoadOp::V512, rd: d, mem: AMode::Base { base, disp: 0 } };
        let jump = MInst::Jump { target: 0 };
        let (mut is, mut locs) = ([add, read(p), jump], [1, 2, 3]);
        sink_vector_updates(&mut is, &mut locs);
        assert!(matches!(is[1], MInst::AluImm { .. }) && locs == [2, 1, 3]);
        for bar in [read(q), MInst::CmpImm { sz: Sz::Q, rn: p, imm: 0 }, MInst::Store { op: StoreOp::V256, rs: q, mem: AMode::Base { base: other, disp: 0 } }] {
            let mut is = [add, bar, read(p), jump];
            sink_vector_updates(&mut is, &mut []);
            assert!(matches!(is[0], MInst::AluImm { .. }));
        }
        let mut is = [add, MInst::VexAluPool256 { op: sse::PSHUFB, rd: d, rn: d, idx: 0 }, MInst::Store { op: StoreOp::V256, rs: other, mem: AMode::Base { base: other, disp: 0 } }, read(p), jump];
        sink_vector_updates(&mut is, &mut []);
        assert!(matches!(is[3], MInst::AluImm { .. }));
    }

    #[test]
    fn widening_multiplies_pavg_evex_qword_and_byte_mul() {
        // pmuludq 128 & 256, constants, narrower/multi-use masks, shifted high halves, xxh3 round.
        for body in [
            format!("  m = vconst {MASK}\n  x = vband.i64x2 a, m\n  y = vband.i64x2 b, m\n  r = vimul.i64x2 x, y"),
            format!("  m = vconst {MASK}\n  x = vband.i64x2 m, a\n  r = vimul.i64x2 x, x"),
            format!("  m = vconst {MASK}\n  ones = vconst 0xffffffffffffffff, 0xffffffffffffffff\n  x = vband.i64x2 a, m\n  y = vband.i64x2 b, m\n  z = vband.i64x2 y, ones\n  r = vimul.i64x2 x, z"),
        ] { assert_only_mul(&f128(&body), sse::PMULUDQ, 1); }
        for body in [
            format!("  h = vconst {MASK}\n  m = vconcat h, h\n  x = vband.i64x4 a, m\n  y = vband.i64x4 b, m\n  r = vimul.i64x4 x, y"),
            "  k = iconst.i64 0xffffffff\n  m = splat.i64x4 k\n  x = vband.i64x4 a, m\n  y = vband.i64x4 m, b\n  r = vimul.i64x4 x, y".into(),
        ] { assert_only_mul(&f256(&body), sse::PMULUDQ, 1); }
        for insts in [
            f128(&format!("  m = vconst {MASK}\n  x = vband.i64x2 a, m\n  k = vconst 0x9e3779b1, 0x9e3779b1\n  r = vimul.i64x2 x, k")),
            f128(&format!("  m = vconst {MASK}\n  x = vband.i64x2 a, m\n  s = iconst.i64 7\n  k = splat.i64x2 s\n  r = vimul.i64x2 k, x")),
            f256(&format!("  h = vconst {MASK}\n  m = vconcat h, h\n  x = vband.i64x4 a, m\n  lo = vconst 0x9e3779b1, 1\n  hi = vconst 0xffffffff, 0\n  k = vconcat lo, hi\n  r = vimul.i64x4 x, k")),
        ] { assert_eq!((count(&insts, sse::PMULUDQ), count(&insts, sse::PAND), scalarized(&insts)), (1, 0, false)); }
        for insts in [
            f128(&format!("  m = vconst {MASK}\n  n = vconst 0xffff, 0xffff\n  x = vband.i64x2 a, n\n  y = vband.i64x2 b, m\n  r = vimul.i64x2 x, y")),
            f256(&format!("  h = vconst {MASK}\n  m = vconcat h, h\n  l = vconst 0xffff, 0xff\n  n = vconcat l, h\n  x = vband.i64x4 a, n\n  y = vband.i64x4 b, m\n  r = vimul.i64x4 x, y")),
            f128(&format!("  m = vconst {MASK}\n  x = vband.i64x2 a, m\n  y = vband.i64x2 b, m\n  p = vimul.i64x2 x, y\n  r = viadd.i64x2 p, x")),
        ] { assert_eq!((count(&insts, sse::PMULUDQ), count(&insts, sse::PAND), scalarized(&insts)), (1, 1, false)); }
        for sh in [32, 33, 63, 96] {
            let insts = f128(&format!("  m = vconst {MASK}\n  n = vconst {sh}, {sh}\n  x = vushr.i64x2 a, n\n  y = vband.i64x2 b, m\n  r = vimul.i64x2 x, y"));
            assert_eq!((count(&insts, sse::PMULUDQ), count(&insts, sse::PAND), scalarized(&insts), n(&insts, |i| matches!(i, MInst::VShiftImm { op: sse::PSHIFTQ, ext: 2, .. }))), (1, 0, false, 1));
        }
        assert_eq!((count(&f256(&format!("  h = vconst {MASK}\n  m = vconcat h, h\n  s = iconst.i64 32\n  n = splat.i64x4 s\n  x = vushr.i64x4 a, n\n  y = vband.i64x4 b, m\n  r = vimul.i64x4 x, y")), sse::PMULUDQ), 0), (1, 0));
        let xxh = f128(&format!("  k = vbxor.i64x2 a, b\n  hi = shuffle k, k, [4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 0, 1, 2, 3]\n  m = vconst {MASK}\n  x = vband.i64x2 k, m\n  y = vband.i64x2 hi, m\n  r = vimul.i64x2 x, y"));
        assert_eq!((count(&xxh, sse::PMULUDQ), count(&xxh, sse::PAND), scalarized(&xxh), n(&xxh, |i| matches!(i, MInst::VUnImm { op: sse::PSHUFD, imm: 0x31, .. })), n(&xxh, |i| matches!(i, MInst::VConst { .. }))), (1, 0, false, 1, 0));

        // pmuldq 128 & 256, sign-extended lanes, negative/full-64b guards, AVX2 packed qword mul.
        assert_only_mul(&f128("  n = vconst 32, 32\n  a1 = shuffle a, a, [0, 1, 2, 3, 8, 9, 10, 11, 0, 1, 2, 3, 8, 9, 10, 11]\n  a2 = shuffle a1, a1, [0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7]\n  x = vsshr.i64x2 a2, n\n  b1 = shuffle b, b, [0, 1, 2, 3, 8, 9, 10, 11, 0, 1, 2, 3, 8, 9, 10, 11]\n  b2 = shuffle b1, b1, [0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7]\n  y = vsshr.i64x2 b2, n\n  r = vimul.i64x2 x, y"), sse::PMULDQ, 1);
        assert_only_mul(&f256("  al = vhalf.lo a\n  ah = vhalf.hi a\n  a1 = shuffle al, ah, [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27]\n  x = call @__forge_x86_vpmovsxdq_256(a1)\n  bl = vhalf.lo b\n  bh = vhalf.hi b\n  b1 = shuffle bl, bh, [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27]\n  y = call @__forge_x86_vpmovsxdq_256(b1)\n  r = vimul.i64x4 x, y"), sse::PMULDQ, 1);
        let sshr_m = f128("  n = vconst 32, 32\n  x = vsshr.i64x2 a, n\n  y = vsshr.i64x2 b, n\n  r = vimul.i64x2 x, y");
        assert_eq!((count(&sshr_m, sse::PMULDQ), scalarized(&sshr_m), n(&sshr_m, |i| matches!(i, MInst::VShiftImm { op: sse::PSHIFTQ, ext: 2, amt: 32, .. }))), (1, false, 2));
        for insts in [
            f128("  n = vconst 32, 32\n  x = vsshr.i64x2 a, n\n  k = vconst 0xffffffff80000000, 0x7fffffff\n  r = vimul.i64x2 x, k"),
            f256("  al = vhalf.lo a\n  x = call @__forge_x86_vpmovsxdq_256(al)\n  lo = vconst 0xffffffffffffffff, 5\n  hi = vconst 0xffffffff80000000, 0x7fffffff\n  k = vconcat lo, hi\n  r = vimul.i64x4 x, k"),
        ] { assert_eq!((count(&insts, sse::PMULDQ), scalarized(&insts)), (1, false)); }
        for bad in [
            format!("  m = vconst {MASK}\n  x = vband.i64x2 a, m\n  k = vconst 0x9e3779b1, 0x100000000\n  r = vimul.i64x2 x, k"),
            format!("  m = vconst {MASK}\n  n = vconst 31, 31\n  x = vushr.i64x2 a, n\n  y = vband.i64x2 b, m\n  r = vimul.i64x2 x, y"),
            format!("  m = vconst {MASK}\n  n = vconst 64, 64\n  x = vushr.i64x2 a, n\n  y = vband.i64x2 b, m\n  r = vimul.i64x2 x, y"),
            "  n = vconst 32, 32\n  x = vsshr.i64x2 a, n\n  k = vconst 0x80000000, 1\n  r = vimul.i64x2 x, k".into(),
            "  r = vimul.i64x2 a, b".into(),
            format!("  m = vconst {MASK}\n  x = vband.i64x2 a, m\n  r = vimul.i64x2 x, b"),
        ] {
            let insts = f128(&bad);
            assert_eq!((count(&insts, sse::PMULUDQ), count(&insts, sse::PMULDQ)), (0, 0));
        }
        for insts in [lower("func @f(v128, v128) -> v128 export target_features \"avx2\" {\nblock0(a: v128, b: v128):\n  r = vimul.i64x2 a, b\n  return r\n}"), f256("  r = vimul.i64x4 a, b")] {
            assert_eq!((count(&insts, sse::PMULUDQ), count(&insts, sse::PMULLD), scalarized(&insts)), (1, 1, false));
        }

        // Split rounded average -> pavgb/pavgw.
        for (shape, one, wide, op) in [("i8x16", 0x0101_0101_0101_0101u64, false, sse::PAVGB), ("i16x8", 0x0001_0001_0001_0001u64, false, sse::PAVGW), ("i8x32", 0x0101_0101_0101_0101u64, true, sse::PAVGB), ("i16x16", 0x0001_0001_0001_0001u64, true, sse::PAVGW)] {
            let lo = if wide { f256 as fn(&str) -> Vec<MInst> } else { f128 };
            let kc = |nm: &str, v: u64| if wide { format!("  {nm}h = vconst {v}, {v}\n  {nm} = vconcat {nm}h, {nm}h") } else { format!("  {nm} = vconst {v}, {v}") };
            let body = format!("{}\n{}\n  x = vbxor.{shape} b, a\n  c = vband.{shape} a, b\n  h = vushr.{shape} x, one\n  p = vband.{shape} one, x", kc("one", one), kc("two", one * 2));
            for (x, y, z) in [("h", "c", "p"), ("p", "h", "c"), ("c", "p", "h")] {
                let code = format!("{body}\n  s = viadd.{shape} {x}, {y}\n  r = viadd.{shape} {z}, s");
                let insts = lo(&code);
                assert_eq!((count(&insts, op), count(&insts, sse::PXOR), count(&insts, sse::PAND)), (1, 0, 0));
                assert_eq!(count(&lo(&code.replace("  h =", &format!("  k = vband.{shape} one, one\n  h =")).replace("x, one", "x, k")), op), 1);
                for w in [code.replace("x, one", "x, two"), code.replace("one, x", "two, x"), code.replace("a, b", "a, a"), code.replace("vushr", "vsshr")] {
                    assert_eq!(count(&lo(&w), op), 0);
                }
            }
        }

        // Narrow qword EVEX gating + byte multiply (2x pmullw, 4x under AVX1-only).
        for (w, lanes, len) in [(128, 2, VecLen::L128), (256, 4, VecLen::L256)] {
            for (ir, mnem, dq) in [("vimul", "vpmullq", true), ("vsmin", "vpminsq", false), ("vsmax", "vpmaxsq", false), ("vumin", "vpminuq", false), ("vumax", "vpmaxuq", false)] {
                for (feat, exp) in [("avx2,avx512f,avx512vl,avx512dq", true), ("avx2,avx512f,avx512vl", !dq), ("avx2,avx512f,avx512dq", false), ("avx2", false)] {
                    let insts = lower(&format!("func @f(v{w}, v{w}) -> v{w} export target_features \"{feat}\" {{\nblock0(a: v{w}, b: v{w}):\n  r = {ir}.i64x{lanes} a, b\n  return r\n}}"));
                    assert_eq!(n(&insts, |i| matches!(i, MInst::Evex { op, ll, .. } if op.name == mnem && *ll == len)), usize::from(exp));
                    if exp { assert!(!scalarized(&insts)); }
                }
            }
        }
        for insts in [f128("  r = vimul.i8x16 a, b"), f128("  r = vimul.i8x16 a, a"), f256("  r = vimul.i8x32 a, b")] {
            assert_eq!((count(&insts, sse::PMULLW), count(&insts, sse::PAND), count(&insts, sse::PANDN), count(&insts, sse::POR), scalarized(&insts)), (2, 1, 1, 1, false));
        }
        let m = forge_ir::parse::parse_module("func @f(v256, v256) -> v256 export target_features \"avx\" {\nblock0(a: v256, b: v256):\n  r = vimul.i8x32 a, b\n  return r\n}").unwrap();
        let mut c = LowerCtx { avx: true, ymm: true, ..Default::default() };
        Lower { f: m.defined_funcs().next().unwrap().1, decls: &m.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        assert_eq!((count(&c.insts, sse::PMULLW), scalarized(&c.insts)), (4, false));
    }

    #[test]
    fn ptest_reductions_and_pairwise_psadbw() {
        let ptests = |insts: &[MInst]| (
            n(insts, |i| matches!(i, MInst::VTest { op: sse::PTEST, wide: false, .. })),
            n(insts, |i| matches!(i, MInst::VTest { op: sse::PTEST, wide: true, .. })),
            insts.iter().any(|i| matches!(i, MInst::XmmToGpr { .. } | MInst::VExtr { .. } | MInst::VHalfHi { .. })),
        );
        let ztest = |params: &str, feat: &str, body: &str, cmp: &str| {
            let names = ["a", "b"];
            let args: Vec<_> = params.split(',').map(str::trim).zip(names).map(|(t, n)| format!("{n}: {t}")).collect();
            let tail = if cmp.is_empty() { "  brif x, block1, block2\nblock1:\n  o = iconst.i32 1\n  return o\nblock2:\n  z = iconst.i32 0\n  return z".into() }
                else { format!("  z = iconst.{} 0\n  c = icmp {cmp} x, z\n  r = uext.i32 c\n  return r", if body.contains("vreduce_umax.i8") { "i8" } else { "i64" }) };
            lower(&format!("func @f({params}) -> i32 export{feat} {{\nblock0({}):\n{body}\n{tail}\n}}", args.join(", ")))
        };
        let lanes = "  l0 = extractlane.i64x2 v, 0\n  l1 = extractlane.i64x2 v, 1\n  x = bor l1, l0";
        for cmp in ["eq", "ne", ""] {
            for pre in ["  v = vband.i64x2 a, b", "  n = vbnot.i64x2 a\n  v = vband.i64x2 b, n", "  v = vbxor.i32x4 a, b"] {
                let is = ztest("v128, v128", "", &format!("{pre}\n{lanes}"), cmp);
                assert_eq!((ptests(&is), count(&is, sse::PAND) + count(&is, sse::PXOR) + count(&is, sse::PANDN)), ((1, 0, false), usize::from(pre.contains("vbxor"))));
            }
            assert_eq!(ptests(&ztest("v128", "", "  x = vreduce_umax.i8x16 a", cmp)), (1, 0, false));
            let is2 = ztest("v256", " target_features \"avx2\"", &format!("  lo = vhalf.lo a\n  hi = vhalf.hi a\n  v = vbor.i64x2 hi, lo\n{lanes}"), cmp);
            assert_eq!((ptests(&is2), count(&is2, sse::POR)), ((0, 1, false), 0));
        }
        assert_eq!(ptests(&ztest("v128, v128", "", "  l0 = extractlane.i64x2 a, 0\n  l1 = extractlane.i64x2 b, 1\n  x = bor l0, l1", "eq")).0, 0);
        assert_eq!(ptests(&ztest("v128", "", "  l0 = extractlane.i64x2 a, 1\n  l1 = extractlane.i64x2 a, 1\n  x = bor l0, l1", "eq")).0, 0);

        for (feat, flags, folded) in [("avx2", "", true), ("avx2", "volatile ", false), ("sse2", "", false)] {
            let is = lower(&format!("func @w(i64) -> i16 export target_features \"{feat}\" {{\nblock0(p: i64):\n  v = load.v128 {flags}p\n  r = vreduce_umin.i16x8 v\n  return r\n}}"));
            assert_eq!((n(&is, |i| matches!(i, MInst::VUnMem { op: sse::PHMINPOSUW, .. })), n(&is, |i| matches!(i, MInst::VUn { op: sse::PHMINPOSUW, .. }))), (usize::from(folded), usize::from(feat == "avx2" && !folded)));
        }

        let reduce = |op: &str, shape: &str| {
            let s = VecShape::from_name(shape).unwrap();
            let (vt, feat) = if s.bits() == 256 { ("v256", " target_features \"avx2\"") } else { ("v128", "") };
            lower(&format!("func @f({vt}) -> {} export{feat} {{\nblock0(a: {vt}):\n  r = vreduce_{op}.{shape} a\n  return r\n}}", s.lane_ty()))
        };
        for (op, shape, vop, ops, shufs, shifts) in [
            ("iadd", "i32x4", sse::PADDD, 2, 2, 0), ("iadd", "i64x2", sse::PADDQ, 1, 1, 0), ("iadd", "i16x8", sse::PADDW, 3, 2, 1),
            ("umax", "i16x8", sse::PMAXUW, 3, 2, 1), ("smin", "i8x16", sse::PMINSB, 4, 2, 2), ("smax", "i32x4", sse::PMAXSD, 2, 2, 0),
            ("umin", "i8x16", sse::PMINUB, 4, 2, 2), ("iadd", "i32x8", sse::PADDD, 3, 2, 0), ("umax", "i8x32", sse::PMAXUB, 5, 2, 2),
        ] {
            let is = reduce(op, shape);
            assert_eq!((count(&is, vop), n(&is, |i| matches!(i, MInst::VUnImm { op: sse::PSHUFD, .. })), n(&is, |i| matches!(i, MInst::VShiftImm { .. }))), (ops, shufs, shifts));
            assert_eq!((n(&is, |i| matches!(i, MInst::VExtr { lane: 0, .. })), n(&is, |i| matches!(i, MInst::VExtr { .. } | MInst::XmmToGpr { .. })), n(&is, |i| matches!(i, MInst::Alu { .. } | MInst::Cmov { .. })), n(&is, |i| matches!(i, MInst::VHalfHi { .. }))), (1, 1, 0, usize::from(VecShape::from_name(shape).unwrap().bits() == 256)));
        }
        for shape in ["i8x16", "i8x32"] {
            let is = reduce("iadd", shape);
            assert_eq!((count(&is, sse::PSADBW), count(&is, sse::PADDB), n(&is, |i| matches!(i, MInst::VShiftImm { .. })), n(&is, |i| matches!(i, MInst::VExtr { lane: 0, size: 0, .. }))), (1, if shape == "i8x32" { 2 } else { 1 }, 0, 1));
        }
        for (op, shape, vop, ops, shufs) in [
            ("fmin", "f32x4", sse::MINPS, 4, 2), ("fmax", "f32x4", sse::MAXPS, 4, 2), ("fmin", "f64x2", sse::MINPD, 2, 1), ("fmax", "f64x2", sse::MAXPD, 2, 1),
            ("fmin", "f32x8", sse::MINPS, 6, 2), ("fmax", "f32x8", sse::MAXPS, 6, 2), ("fmin", "f64x4", sse::MINPD, 4, 1), ("fmax", "f64x4", sse::MAXPD, 4, 1),
        ] {
            let is = reduce(op, shape);
            assert_eq!((count(&is, vop), n(&is, |i| matches!(i, MInst::VUnImm { op: sse::PSHUFD, .. })), n(&is, |i| matches!(i, MInst::FMinMax { .. } | MInst::VExtr { .. } | MInst::XmmToGpr { .. } | MInst::Alu { .. } | MInst::Cmov { .. } | MInst::FCmov { .. })), n(&is, |i| matches!(i, MInst::FMov { .. })), n(&is, |i| matches!(i, MInst::VHalfHi { .. }))), (ops, shufs, 0, 2, usize::from(VecShape::from_name(shape).unwrap().bits() == 256)));
        }
        assert_eq!((n(&reduce("umax", "i64x2"), |i| matches!(i, MInst::VExtr { .. })), count(&reduce("fadd", "f32x4"), sse::ADDPS)), (2, 0));

        // Pairwise u8->u64 widening sum -> psadbw (128b & 256b).
        for wide in [false, true] {
            let (ty, feat, l16, l32, l64) = if wide { ("v256", " target_features \"avx2\"", "i16x16", "i32x8", "i64x4") } else { ("v128", "", "i16x8", "i32x4", "i64x2") };
            let vc = |nm: &str, val: &str| if wide { format!("  {nm}h = vconst {val}, {val}\n  {nm} = vconcat {nm}h, {nm}h") } else { format!("  {nm} = vconst {val}, {val}") };
            let is = lower(&format!("func @f({ty}) -> {ty} export{feat} {{\nblock0(v: {ty}):\n{}\n{}\n  e16 = vband.{l16} v, m8\n  o16 = vushr.{l16} v, s8\n  w16 = viadd.{l16} e16, o16\n{}\n{}\n  e32 = vband.{l32} w16, m16\n  o32 = vushr.{l32} w16, s16\n  w32 = viadd.{l32} e32, o32\n{}\n{}\n  e64 = vband.{l64} w32, m32\n  o64 = vushr.{l64} w32, s32\n  w64 = viadd.{l64} e64, o64\n  return w64\n}}",
                vc("m8", "0x00ff00ff00ff00ff"), vc("s8", "0x0008000800080008"), vc("m16", "0x0000ffff0000ffff"), vc("s16", "0x0000001000000010"), vc("m32", "0x00000000ffffffff"), vc("s32", "0x0000000000000020")));
            assert_eq!((n(&is, |i| matches!(i, MInst::VAlu { wide: w, op: sse::PSADBW, .. } if *w == wide)), count(&is, sse::PAND), n(&is, |i| matches!(i, MInst::VShiftImm { .. })), scalarized(&is)), (1, 0, 0, false));
        }
    }

    #[test]
    fn utof_shifts_shuffles_and_cross_target_compile() {
        let is1 = f128("  r = vutof.f32x4 a");
        assert_eq!((scalarized(&is1), n(&is1, |i| matches!(i, MInst::VUn { op: sse::CVTDQ2PS, .. })), count(&is1, sse::MULPS), count(&is1, sse::ADDPS)), (false, 2, 1, 1));
        let is2 = f256("  r = vutof.f32x8 a");
        assert_eq!((scalarized(&is2), n(&is2, |i| matches!(i, MInst::VUn { wide: true, op: sse::CVTDQ2PS, .. })), n(&is2, |i| matches!(i, MInst::VAlu { wide: true, op: sse::MULPS, .. })), n(&is2, |i| matches!(i, MInst::VAlu { wide: true, op: sse::ADDPS, .. }))), (false, 2, 1, 1));
        let nn1 = f128("  one = vconst 0x0000000100000001, 0x0000000100000001\n  x = vushr.i32x4 a, one\n  r = vutof.f32x4 x");
        assert_eq!((scalarized(&nn1), n(&nn1, |i| matches!(i, MInst::VUn { op: sse::CVTDQ2PS, .. })), count(&nn1, sse::MULPS)), (false, 1, 0));
        let nn2 = f256("  h = vconst 0x7fffffff7fffffff, 0x7fffffff7fffffff\n  m = vconcat h, h\n  x = vband.i32x8 a, m\n  r = vutof.f32x8 x");
        assert_eq!((scalarized(&nn2), n(&nn2, |i| matches!(i, MInst::VUn { wide: true, op: sse::CVTDQ2PS, .. })), n(&nn2, |i| matches!(i, MInst::VAlu { wide: true, op: sse::MULPS, .. }))), (false, 1, 0));

        // Variable, uniform splat, and constant byte shifts.
        for (op, s128, s256, want) in [("vishl", "i32x4", "i32x8", sse::VPSLLVD), ("vushr", "i32x4", "i32x8", sse::VPSRLVD), ("vsshr", "i32x4", "i32x8", sse::VPSRAVD), ("vishl", "i64x2", "i64x4", sse::VPSLLVQ), ("vushr", "i64x2", "i64x4", sse::VPSRLVQ)] {
            let i1 = lower(&format!("func @f(v128, v128) -> v128 export target_features \"avx2\" {{\nblock0(a: v128, b: v128):\n  r = {op}.{s128} a, b\n  return r\n}}"));
            let i2 = f256(&format!("  r = {op}.{s256} a, b"));
            assert_eq!((scalarized(&i1), count(&i1, want), scalarized(&i2), n(&i2, |i| matches!(i, MInst::VAlu { wide: true, op: o, .. } if *o == want))), (false, 1, false, 1));
        }
        for (op, want) in [("vishl", sse::PSLLD), ("vushr", sse::PSRLD), ("vsshr", sse::PSRAD)] {
            let is = lower(&format!("func @f(v128, i32) -> v128 export {{\nblock0(a: v128, s: i32):\n  sv = splat.i32x4 s\n  r = {op}.i32x4 a, sv\n  return r\n}}"));
            assert_eq!((scalarized(&is), count(&is, want), n(&is, |i| matches!(i, MInst::GprToXmm { .. }))), (false, 1, 1));
        }
        for op in ["vishl", "vushr"] {
            let i1 = f128(&format!("  c = vconst 0x0303030303030303, 0x0303030303030303\n  r = {op}.i8x16 a, c"));
            let i2 = f256(&format!("  h = vconst 0x0303030303030303, 0x0303030303030303\n  c = vconcat h, h\n  r = {op}.i8x32 a, c"));
            assert_eq!((scalarized(&i1), n(&i1, |i| matches!(i, MInst::VShiftImm { op: sse::PSHIFTW, amt: 3, .. })), count(&i1, sse::PAND)), (false, 1, 1));
            assert_eq!((scalarized(&i2), n(&i2, |i| matches!(i, MInst::VShiftImm { wide: true, op: sse::PSHIFTW, amt: 3, .. })), n(&i2, |i| matches!(i, MInst::VAlu { wide: true, op: sse::PAND, .. }))), (false, 1, 1));
        }

        // Stride-2 SHUFPS + 128/256 PMOVZX + cross-target compile.
        assert_eq!(n(&f128("  r = shuffle a, b, [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27]"), |i| matches!(i, MInst::VAluImm { op: sse::SHUFPS, imm: 0x88, .. })), 1);
        assert_eq!(n(&f128("  r = shuffle a, b, [4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31]"), |i| matches!(i, MInst::VAluImm { op: sse::SHUFPS, imm: 0xdd, .. })), 1);
        for (sh, op) in [("[0, 16, 16, 16, 1, 16, 16, 16, 2, 16, 16, 16, 3, 16, 16, 16]", sse::PMOVZXBD), ("[0, 1, 16, 16, 2, 3, 16, 16, 4, 5, 16, 16, 6, 7, 16, 16]", sse::PMOVZXWD), ("[0, 16, 1, 16, 2, 16, 3, 16, 4, 16, 5, 16, 6, 16, 7, 16]", sse::PMOVZXBW)] {
            assert_eq!(n(&f128(&format!("  z = vconst 0, 0\n  r = shuffle a, z, {sh}")), |i| matches!(i, MInst::VUn { op: o, .. } if *o == op)), 1);
        }
        for (lo, hi, op) in [
            ("[0, 16, 16, 16, 1, 16, 16, 16, 2, 16, 16, 16, 3, 16, 16, 16]", "[4, 16, 16, 16, 5, 16, 16, 16, 6, 16, 16, 16, 7, 16, 16, 16]", sse::PMOVZXBD),
            ("[0, 1, 16, 16, 2, 3, 16, 16, 4, 5, 16, 16, 6, 7, 16, 16]", "[8, 9, 16, 16, 10, 11, 16, 16, 12, 13, 16, 16, 14, 15, 16, 16]", sse::PMOVZXWD),
        ] {
            let is = lower(&format!("func @f(v128) -> v256 export target_features \"avx2\" {{\nblock0(a: v128):\n  z = vconst 0, 0\n  lo = shuffle a, z, {lo}\n  hi = shuffle a, z, {hi}\n  r = vconcat lo, hi\n  return r\n}}"));
            assert_eq!((n(&is, |i| matches!(i, MInst::VUn { wide: true, op: o, .. } if *o == op)), n(&is, |i| matches!(i, MInst::VConcat { .. }))), (1, 0));
        }
        use forge_codegen::{CodegenContext, TargetIsa, Triple};
        let tpl = "func @k(i64, i64, i64) export target_features \"{feat}\" {\nblock0(src_u8: i64, shifts: i64, dst_f32: i64):\n  raw64 = load.i64 src_u8\n  z = vconst 0, 0\n  v0 = insertlane.i64x2 z, raw64, 0\n  lo = shuffle v0, z, [0, 16, 16, 16, 1, 16, 16, 16, 2, 16, 16, 16, 3, 16, 16, 16]\n  hi = shuffle v0, z, [4, 16, 16, 16, 5, 16, 16, 16, 6, 16, 16, 16, 7, 16, 16, 16]\n  w = vconcat lo, hi\n  sh = load.v256 shifts\n  s = vishl.i32x8 w, sh\n  flt = vutof.f32x8 s\n  store flt, dst_f32\n  return\n}";
        for t in ["x86_64-unknown-linux-gnu", "x86_64-apple-darwin", "x86_64-pc-windows-msvc"] {
            let isa = crate::X64Isa::new(Triple::parse(t).unwrap());
            let mut ctx = CodegenContext::default();
            for feat in ["avx2", "avx512f,avx512vl,avx512bw,avx512dq"] {
                let m = forge_ir::parse::parse_module(&tpl.replace("{feat}", feat)).unwrap();
                let cf = isa.compile_function(&m.decls, m.defined_funcs().next().unwrap().1, &mut ctx).unwrap();
                assert!(cf.code.iter().any(|&b| matches!(b, 0xc4 | 0xc5 | 0x62)));
            }
        }
    }

    #[test]
    fn nv12_row_vpermd_and_mem_operand_idioms() {
        const MASK_QWORDS: [u64; 4] = [0x8004_0080_8004_0080, 0x800c_0880_800c_0880, 0x8004_0080_8004_0080, 0x800c_0880_800c_0880];
        const NV12_ROW: &str = "decl @__forge_x86_vpmovzxbd_256(v128) -> v256 import\ndecl @__forge_x86_vpermd_256(v256, v256) -> v256 import\nfunc @row(i64, i64, i64, i64) export target_features \"avx2\" {\nblock0(y: i64, uv: i64, out: i64, wd2: i64):\n  two = iconst.i64 2\n  blocks = ushr wd2, two\n  zero = iconst.i64 0\n  i0 = vconst 0x0, 0x100000001\n  i1 = vconst 0x200000002, 0x300000003\n  dup = vconcat i0, i1\n  sh0 = vconst 0x800000008, 0x800000008\n  sh8 = vconcat sh0, sh0\n  jump block1(zero)\nblock1(i: i64):\n  c = icmp ugt blocks, i\n  brif c, block2, block3\nblock2:\n  one = iconst.i64 1\n  next = iadd i, one\n  three = iconst.i64 3\n  off = ishl i, three\n  yp = iadd y, off\n  yl = load.f64 notrap yp\n  ys = splat.f64x2 yl\n  l = call @__forge_x86_vpmovzxbd_256(ys)\n  uvp = iadd uv, off\n  uvl = load.f64 notrap uvp\n  uvs = splat.f64x2 uvl\n  z = vconst 0, 0\n  w = shuffle uvs, z, [0, 1, 16, 17, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23]\n  wc = vconcat w, w\n  p = call @__forge_x86_vpermd_256(wc, dup)\n  sh = vishl.i32x8 p, sh8\n  r = vbor.i32x8 l, sh\n  five = iconst.i64 5\n  o32 = ishl i, five\n  op = iadd out, o32\n  store r, op\n  jump block1(next)\nblock3:\n  return\n}";
        let (insts, blocks) = lower_parts(NV12_ROW);
        assert_eq!((n(&insts, |i| matches!(i, MInst::VUnMem { wide: true, op: sse::PMOVZXBD, .. })), n(&insts, |i| matches!(i, MInst::VexAluPool256 { op: sse::PSHUFB, .. })), n(&insts, |i| matches!(i, MInst::VAlu { wide: true, op: sse::PSHUFB, .. }))), (2, 0, 1));
        let masks: Vec<_> = insts.iter().enumerate().filter_map(|(i, mi)| match mi { MInst::VConst256 { rd, bits } if *bits == MASK_QWORDS => Some((i, *rd)), _ => None }).collect();
        let entry = blocks.iter().find(|mb| mb.id == 0).unwrap();
        assert!(masks.len() == 1 && (entry.start as usize..entry.end as usize).contains(&masks[0].0));
        assert!(insts.iter().any(|mi| matches!(*mi, MInst::VAlu { comm: false, wide: true, op: sse::PSHUFB, rm, .. } if rm == masks[0].1)));
        assert_eq!(n(&insts, |i| matches!(i, MInst::Load { .. } | MInst::VUn { wide: true, .. } | MInst::VUnMem { wide: false, .. } | MInst::VAluImm { wide: true, op: sse::VINSERTI128, .. } | MInst::VAlu { wide: true, op: sse::VPERMD, .. })), 0);
        for m in &insts { if let MInst::VUnMem { wide: true, mem, .. } = m { assert!(matches!(mem, AMode::Index { .. } | AMode::Base { .. })); } }

        // Catch landing keeps mask at shuffle; unrelated shift & multi-use splat do not fold.
        let m = forge_ir::parse::parse_module(NV12_ROW).unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        let mut c = LowerCtx::default();
        c.set_features(crate::X86Features::of(&m.decls, f), true, false);
        Lower { f, decls: &m.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run_with_landings(&[f.layout[1]]).unwrap();
        assert!(c.pshufb_mask.is_none() && c.insts.iter().any(|i| matches!(i, MInst::VexAluPool256 { op: sse::PSHUFB, .. })));

        let un = lower("func @f(v256) -> v256 export target_features \"avx2\" {\nblock0(a: v256):\n  sh0 = vconst 0x800000008, 0x800000008\n  sh8 = vconcat sh0, sh0\n  r = vishl.i32x8 a, sh8\n  return r\n}");
        assert!(!un.iter().any(|mi| matches!(*mi, MInst::VConst256 { bits, .. } if bits == MASK_QWORDS) || matches!(mi, MInst::VAlu { wide: true, op: sse::PSHUFB, .. })));
        let mu = lower("decl @__forge_x86_vpmovzxbd_256(v128) -> v256 import\nfunc @f(i64) -> v256 export target_features \"avx2\" {\nblock0(p: i64):\n  yl = load.f64 notrap p\n  ys = splat.f64x2 yl\n  a = call @__forge_x86_vpmovzxbd_256(ys)\n  b = call @__forge_x86_vpmovzxbd_256(ys)\n  r = vbor.i32x8 a, b\n  return r\n}");
        assert_eq!((n(&mu, |i| matches!(i, MInst::VUnMem { wide: true, .. })), n(&mu, |i| matches!(i, MInst::VUn { wide: true, op: sse::PMOVZXBD, .. }))), (0, 2));

        // vpermd skips concat only for low-half indices.
        for (idx, want_concat) in [
            ("a0 = vconst 0x0, 0x100000001\n  a1 = vconst 0x200000002, 0x300000003\n  idx = vconcat a0, a1", false),
            ("h0 = vconst 0x400000004, 0x500000005\n  h1 = vconst 0x600000006, 0x700000007\n  idx = vconcat h0, h1", true),
        ] {
            let is = lower(&format!("decl @__forge_x86_vpermd_256(v256, v256) -> v256 import\nfunc @f(v256, v256) -> v256 export target_features \"avx2\" {{\nblock0(a: v256, b: v256):\n  lo = vhalf.lo a\n  w = vconcat lo, lo\n  {idx}\n  r = call @__forge_x86_vpermd_256(w, idx)\n  return r\n}}"));
            assert_eq!((n(&is, |i| matches!(i, MInst::VAlu { wide: true, op: sse::VPERMD, .. })), n(&is, |i| matches!(i, MInst::VConcat { .. })) > 0), (1, want_concat));
        }

        // v128 mem-operand alignment (SSE2 requires align16, AVX allows unaligned) & AVX2 idioms.
        for (feat, flags, op_ir, sop, fold) in [
            ("", "notrap aligned align16", "vfmul.f32x4", sse::MULPS, true),
            ("", "notrap", "vfmul.f32x4", sse::MULPS, false),
            (" target_features \"avx\"", "notrap", "vfmul.f32x4", sse::MULPS, true),
            ("", "notrap aligned", "vfadd.f32x4", sse::ADDPS, false),
            ("", "notrap aligned align16", "vfadd.f32x4", sse::ADDPS, true),
            ("", "notrap aligned", "vimul.i16x8", sse::PMULLW, false),
            ("", "notrap aligned align16", "vimul.i16x8", sse::PMULLW, true),
        ] {
            let is = lower(&format!("func @f(v128, i64) -> v128 export{feat} {{\nblock0(a: v128, p: i64):\n  b = load.v128 {flags} p\n  r = {op_ir} a, b\n  return r\n}}"));
            assert_eq!((n(&is, |i| matches!(i, MInst::VAluMem { op, .. } if *op == sop)), n(&is, |i| matches!(i, MInst::Load { op: LoadOp::V128, .. }))), (usize::from(fold), usize::from(!fold)));
        }
        let iq = lower("decl @__forge_x86_vpermd_256(v256, v256) -> v256 import\nfunc @f(v256) -> v256 export target_features \"avx2\" {\nblock0(a: v256):\n  lo = vconst 0x0000000100000000, 0x0000000500000004\n  hi = vconst 0x0000000300000002, 0x0000000700000006\n  idx = vconcat lo, hi\n  r = call @__forge_x86_vpermd_256(a, idx)\n  return r\n}");
        assert_eq!((n(&iq, |i| matches!(i, MInst::VUnImm { wide: true, op: sse::VPERMQ, imm: 0xd8, .. })), n(&iq, |i| matches!(i, MInst::VAlu { wide: true, op: sse::VPERMD, .. }))), (1, 0));
        let ip = lower("decl @__forge_x86_vpsrldq_256_1(v256) -> v256 import\nfunc @f(v256) -> v256 export target_features \"avx2\" {\nblock0(a: v256):\n  m = vconst 0x00ff00ff00ff00ff, 0x00ff00ff00ff00ff\n  m256 = vconcat m, m\n  k = vband.i8x32 a, m256\n  r = call @__forge_x86_vpsrldq_256_1(k)\n  return r\n}");
        assert_eq!((n(&ip, |i| matches!(i, MInst::VAluPoolV { op: sse::PSHUFB, wide: true, .. })), n(&ip, |i| matches!(i, MInst::VShiftImm { wide: true, .. }))), (1, 0));
        let ist = lower("func @f(v128, i64) export {\nblock0(v: v128, p: i64):\n  lo = extractlane.i64x2 v, 0\n  store notrap lo, p\n  return\n}");
        assert_eq!((n(&ist, |i| matches!(i, MInst::Store { op: StoreOp::F64, .. })), n(&ist, |i| matches!(i, MInst::XmmToGpr { .. }))), (1, 0));
        let iw = lower("decl @__forge_x86_vpmovzxbw_256(v128) -> v256 import\nfunc @f(i64) -> v256 export target_features \"avx2\" {\nblock0(p: i64):\n  z = vconst 0, 0\n  q = load.i64 notrap p\n  v = insertlane.i64x2 z, q, 0\n  r = call @__forge_x86_vpmovzxbw_256(v)\n  return r\n}");
        assert_eq!((n(&iw, |i| matches!(i, MInst::VUnMem { op: sse::PMOVZXBW, .. })), n(&iw, |i| matches!(i, MInst::Load { .. }))), (1, 0));
    }
}
