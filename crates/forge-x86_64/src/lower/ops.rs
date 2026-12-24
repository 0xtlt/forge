//! Lowering of non-terminator instructions.

use forge_codegen::{LibCall, TlsModel};

use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
enum CopyBase {
    Slot(u32),
    Reg(Value),
}

impl<'a> Lower<'a> {
    pub(super) fn lower_inst(&mut self, inst: Inst) -> R<()> {
        let f = self.f;
        match *f.inst(inst) {
            InstData::LandingPad => {
                // The unwinder enters the block with the exception pointer in rax.
                let r = f.first_result(inst);
                if self.c.uses[r.index()] > 0 {
                    let rd = self.vreg(r);
                    self.emit(MInst::Mov { rd, rm: rr(RAX) });
                }
            }
            InstData::Iconst { ty, imm } => {
                let rd = self.vreg(f.first_result(inst));
                self.emit(MInst::MovImm { sz: op_sz(ty), rd, value: imm as u64 & ty.mask() });
            }
            InstData::Fconst { ty, bits } => {
                let rd = self.vreg(f.first_result(inst));
                self.emit(MInst::FConst { sz: fsz(ty), rd, bits });
            }
            InstData::Unary { op, ty, arg } => self.lower_unary(inst, op, ty, arg)?,
            InstData::Binary { op, args } => self.lower_binary(inst, op, args[0], args[1])?,
            InstData::Overflow { op, args } => {
                let flag = f.result(inst, 1);
                let flag_used = self.c.uses[flag.index()] > 0;
                let cc = self.emit_overflow(inst, op, args[0], args[1]);
                if flag_used {
                    let rd = self.vreg(flag);
                    self.emit(MInst::Setcc { cc, rd });
                }
            }
            InstData::Icmp { cc, args } => {
                let rd = self.vreg(f.first_result(inst));
                let c = self.emit_icmp(cc, args[0], args[1], Some(inst), inst);
                self.emit(MInst::Setcc { cc: c, rd });
            }
            InstData::Fcmp { cc, args } => {
                let rd = self.vreg(f.first_result(inst));
                let c = self.emit_fcmp(cc, args[0], args[1], Some(inst), inst);
                self.emit(MInst::Setcc { cc: c, rd });
            }
            InstData::Select { cond, args } => self.lower_select(inst, cond, args[0], args[1])?,
            InstData::Load { ty, addr, offset, .. } => {
                let rd = self.vreg(f.first_result(inst));
                self.lower_load(rd, ty, addr, offset, inst)?;
            }
            InstData::Store { .. } if self.pair_copy(inst) => {}
            InstData::Store { flags, value, addr, offset }
                if !flags.contains(MemFlags::VOLATILE) && self.store_update(inst, value, addr, offset) => {}
            InstData::Store { flags, value, addr, offset } => {
                let ty = self.ty(value);
                // Keep volatile constants on the register-store path.
                // Like atomic stores they then stop zero-store merging
                // at this instruction, rather than for the whole function.
                if !flags.contains(MemFlags::VOLATILE)
                    && ty.is_int()
                    && let Some(imm) = self.imm(value)
                {
                    self.consume(value);
                    let mem = self.amode(addr, offset as i64, inst);
                    self.emit(MInst::StoreImm { sz: nat_sz(ty), imm, mem });
                } else if !flags.contains(MemFlags::VOLATILE)
                    && let Some((bits, bytes)) = self.fconst_bits(value)
                    && (bytes == 4 || bits == 0)
                {
                    self.consume(value);
                    let mem = self.amode(addr, offset as i64, inst);
                    let sz = if bytes == 4 { Sz::L } else { Sz::Q };
                    self.emit(MInst::StoreImm { sz, imm: bits as u32 as i32, mem });
                } else if !flags.contains(MemFlags::VOLATILE)
                    && let Some(d) = self.fusable(value, inst)
                    && let InstData::Unary { op: UnaryOp::Bitcast, arg, .. } = *self.f.inst(d)
                    && matches!((self.ty(arg), ty), (Type::F32, Type::I32) | (Type::F64, Type::I64) | (Type::I32, Type::F32) | (Type::I64, Type::F64))
                {
                    // A bitcast changes only the register class, not the
                    // stored bytes. Use the original register's store and
                    // avoid a move between the XMM and integer files.
                    self.fuse(d);
                    let rs = self.reg(arg);
                    let mem = self.amode(addr, offset as i64, inst);
                    self.emit(MInst::Store { op: store_op(self.ty(arg)), rs, mem });
                } else if self.foldable_tls_addr(addr, inst)
                    && let InstData::TlsAddr { data } = *self.f.inst(self.f.value_inst(self.f.resolve(addr)).unwrap())
                    && store_op(ty) == StoreOp::Q64
                {
                    self.consume(addr);
                    let rs = self.reg(value);
                    self.emit(MInst::TlsStore { rs, target: RelocTarget::Data(data), offset });
                } else if self.c.avx
                    && !flags.contains(MemFlags::VOLATILE)
                    && ty == Type::V128
                    && let Some((d, wide)) = self.sinkable_high_half(self.f.resolve(value))
                {
                    self.fuse(d);
                    let rn = self.reg(wide);
                    let mem = self.amode(addr, offset as i64, inst);
                    self.emit(MInst::VHalfHiStore { rn, mem });
                } else if !flags.contains(MemFlags::VOLATILE)
                    && matches!(ty, Type::I64 | Type::I32)
                    && let Some(d_ext) = self.fusable(value, inst)
                    && let InstData::ExtractLane { shape, lane: 0, arg: vec_v } = *self.f.inst(d_ext)
                    && ((ty == Type::I64 && matches!(shape, VecShape::I64x2 | VecShape::I64x4))
                        || (ty == Type::I32 && matches!(shape, VecShape::I32x4 | VecShape::I32x8)))
                {
                    self.fuse(d_ext);
                    let rs = self.reg(vec_v);
                    let mem = self.amode(addr, offset as i64, inst);
                    let op = if ty == Type::I64 { StoreOp::F64 } else { StoreOp::F32 };
                    self.emit(MInst::Store { op, rs, mem });
                } else {
                    let rs = self.reg(value);
                    let mem = self.amode(addr, offset as i64, inst);
                    self.emit(MInst::Store { op: store_op(ty), rs, mem });
                }
            }
            InstData::VariadicStart if crate::abi::uses_win64(&self.f.sig, self.c.win64) => {
                if self.f.sig.variadic_from.is_none() {
                    return Err(CodegenError::Abi("va_start outside variadic function".into()));
                }
                // The cursor starts at the first variadic argument's home slot:
                // argument positions, where an i128 takes two slots.
                let (home, _) = crate::abi::variadic_home(&self.f.sig, self.c.win64)?;
                let rd = self.vreg(f.first_result(inst));
                self.emit(MInst::Lea { sz: Sz::Q, rd, mem: AMode::InArg { off: home as i32 } });
            }
            // System V: the `va_list` that `lower_params` initialized next
            // to the register save area.
            InstData::VariadicStart => {
                let Some(slot) = self.c.va_area else {
                    return Err(CodegenError::Abi("va_start outside variadic function".into()));
                };
                let rd = self.vreg(f.first_result(inst));
                self.emit(MInst::StackAddr { rd, slot, off: crate::abi::VA_LIST_OFFSET });
            }
            InstData::StackAddr { slot, offset } => {
                let rd = self.vreg(f.first_result(inst));
                self.stack_addr(rd, slot, offset);
            }
            InstData::SymbolAddr { sym, offset } => {
                let rd = self.vreg(f.first_result(inst));
                let (target, got) = self.symbol_target(sym)?;
                if !got
                    && self.c.keep_sym_inst.get(inst.index()).copied().unwrap_or(false)
                    && let Some(v) = rd.as_vreg()
                {
                    self.c.remat_keep_across_call.push(v.0);
                }
                self.emit(MInst::SymbolAddr { rd, target, offset, got });
            }
            InstData::TlsAddr { data } if let Some(initial) = self.static_tls_block(data) => {
                let rd = self.vreg(f.first_result(inst));
                self.emit(MInst::TlsExec { rd, target: RelocTarget::Data(data), initial });
            }
            InstData::TlsAddr { data } => {
                let rd = self.vreg(f.first_result(inst));
                // PE TLS reads the TEB using RAX and RCX. Other targets call
                // a TLS accessor and need the usual call-clobber set.
                let clobbers = if self.c.win64 {
                    PRegSet::EMPTY.with(RAX).with(RCX)
                } else {
                    self.c.has_calls = true;
                    call_clobbers(false)
                };
                let info = self.add_info(CallInfo { uses: PRegSet::EMPTY, defs: PRegSet::EMPTY.with(RAX), clobbers, ..Default::default() });
                self.emit(MInst::TlsAddr { target: RelocTarget::Data(data), info });
                self.emit(MInst::Mov { rd, rm: rr(RAX) });
            }
            InstData::Call { callee, args } => {
                let args: SmallVec<[Value; 8]> = f.list(args).iter().copied().collect();
                if callee == forge_codegen::legalize::libcall_func_id(forge_codegen::stack_protect::GUARD_CALL) {
                    self.lower_stack_guard(inst);
                } else if forge_codegen::legalize::func_id_libcall(callee).is_none()
                    && self.decls.func(callee).name.starts_with("__forge_is_constant")
                {
                    // `is_val_statically_known` not decided by the optimizer: false.
                    for a in &args {
                        self.consume(*a);
                    }
                    let rd = self.vreg(f.first_result(inst));
                    self.emit(MInst::MovImm { sz: Sz::L, rd, value: 0 });
                } else if let Some(lc) = forge_codegen::legalize::func_id_libcall(callee) {
                    let sig = forge_codegen::legalize::libcall_signature(lc);
                    if self.c.win64 && sig.params.iter().chain(&sig.returns).any(|p| p.ty == Type::I128) {
                        self.win64_wide_libcall(inst, lc, &sig, &args);
                    } else {
                        self.lower_call(inst, &sig, Ok(RelocTarget::LibCall(lc)), &args)?;
                    }
                } else if let Some(desc) = self.decls.func(callee).name.strip_prefix(crate::X86_ASM_PREFIX) {
                    self.lower_asm(inst, desc, &args)?;
                } else {
                    let sig = &self.decls.func(callee).sig;
                    self.lower_call(inst, sig, Ok(RelocTarget::Func(callee)), &args)?;
                }
            }
            InstData::CallIndirect { sig, callee, args } => {
                let sig = &f.sigs[sig.index()];
                let args: SmallVec<[Value; 8]> = f.list(args).iter().copied().collect();
                self.lower_call(inst, sig, Err(callee), &args)?;
            }
            InstData::MemOp { kind, args } => self.lower_memop(inst, kind, args)?,
            InstData::AtomicLoad { ty, addr, .. } => {
                if !ty.is_int() || ty == Type::I128 {
                    return unsupported(format!("atomic load of {ty}"));
                }
                // x86 loads are acquire loads (TSO).
                let rd = self.vreg(f.first_result(inst));
                self.lower_load(rd, ty, addr, 0, inst)?;
            }
            InstData::AtomicStore { order, value, addr } => {
                let ty = self.ty(value);
                if !ty.is_int() || ty == Type::I128 {
                    return unsupported(format!("atomic store of {ty}"));
                }
                let rs = self.reg(value);
                let mem = self.amode(addr, 0, inst);
                if order == AtomicOrdering::SeqCst {
                    let rd = self.new_int();
                    self.emit(MInst::Xchg { sz: nat_sz(ty), rd, rs, mem });
                } else {
                    self.emit(MInst::Store { op: store_op(ty), rs, mem });
                }
            }
            InstData::AtomicRmw { op, ty, addr, value, .. } => {
                if !ty.is_int() || ty == Type::I128 {
                    return unsupported(format!("atomic rmw of {ty}"));
                }
                let rd = self.vreg(f.first_result(inst));
                let sz = nat_sz(ty);
                if self.c.uses[f.first_result(inst).index()] == 0
                    && let Some(imm) = self.imm(value)
                    && let Some(op) = match op {
                        AtomicRmwOp::Add => Some(AluOp::Add),
                        AtomicRmwOp::Sub => Some(AluOp::Sub),
                        AtomicRmwOp::And => Some(AluOp::And),
                        AtomicRmwOp::Or => Some(AluOp::Or),
                        AtomicRmwOp::Xor => Some(AluOp::Xor),
                        _ => None,
                    }
                {
                    self.consume(value);
                    let mem = self.amode(addr, 0, inst);
                    self.emit(MInst::AluMemImm { sz, op, mem, imm, locked: true });
                    return Ok(());
                }
                let rs = self.reg(value);
                let mem = self.amode(addr, 0, inst);
                let lop = match op {
                    AtomicRmwOp::Xchg => {
                        self.emit(MInst::Xchg { sz, rd, rs, mem });
                        return Ok(());
                    }
                    AtomicRmwOp::Add | AtomicRmwOp::Sub => {
                        self.emit(MInst::LockXadd { sz, sub: op == AtomicRmwOp::Sub, rd, rs, mem });
                        return Ok(());
                    }
                    AtomicRmwOp::And => RmwOp::And,
                    AtomicRmwOp::Nand => RmwOp::Nand,
                    AtomicRmwOp::Or => RmwOp::Or,
                    AtomicRmwOp::Xor => RmwOp::Xor,
                    AtomicRmwOp::Smin => RmwOp::Smin,
                    AtomicRmwOp::Smax => RmwOp::Smax,
                    AtomicRmwOp::Umin => RmwOp::Umin,
                    AtomicRmwOp::Umax => RmwOp::Umax,
                };
                self.emit(MInst::AtomicRmwLoop { op: lop, sz, mem, rs });
                self.emit(MInst::Mov { rd, rm: rr(RAX) });
            }
            InstData::AtomicCas { ty, addr, expected, replacement, .. } => {
                if !ty.is_int() || ty == Type::I128 {
                    return unsupported(format!("atomic cas of {ty}"));
                }
                let rd = self.vreg(f.first_result(inst));
                let rexp = self.reg(expected);
                let rnew = self.reg(replacement);
                let mem = self.amode(addr, 0, inst);
                self.emit(MInst::Mov { rd: rr(RAX), rm: rexp });
                self.emit(MInst::LockCmpxchg { sz: nat_sz(ty), mem, rnew });
                self.emit(MInst::Mov { rd, rm: rr(RAX) });
            }
            InstData::Fence { order } => {
                if order == AtomicOrdering::SeqCst {
                    self.emit(MInst::Fence(FenceKind::SeqCst));
                }
            }
            // Used by the frame layout (stack slot coloring) only.
            InstData::Lifetime { .. } => {}
            InstData::Vconst { .. }
            | InstData::Splat { .. }
            | InstData::ExtractLane { .. }
            | InstData::InsertLane { .. }
            | InstData::VUnary { .. }
            | InstData::VBinary { .. }
            | InstData::VIcmp { .. }
            | InstData::VFcmp { .. }
            | InstData::VSelect { .. }
            | InstData::Shuffle { .. }
            | InstData::VReduce { .. }
            | InstData::VBitmask { .. }
            | InstData::VConcat { .. }
            | InstData::VHalf { .. } => self.lower_vector(inst)?,
            InstData::Jump { .. }
            | InstData::Invoke { .. }
            | InstData::Brif { .. }
            | InstData::Switch { .. }
            | InstData::Return { .. }
            | InstData::Trap { .. } => {
                return Err(CodegenError::Invalid("terminator in the middle of a block".into()));
            }
        }
        Ok(())
    }

    /// Use the flags of an in-place increment/decrement when the updated
    /// word is used only by the store and its zero-tested branch.
    pub(super) fn lower_store_zero_branch(&mut self, cond: Value, branch: Inst) -> Option<Cc> {
        let f = self.f;
        let cmp = self.fusable(cond, branch).and_then(|i| {
            if let InstData::Icmp { cc: test @ (IntCC::Eq | IntCC::Ne), args: [mut value, mut zero] } = *f.inst(i) {
                if self.iconst(value) == Some(0) {
                    std::mem::swap(&mut value, &mut zero);
                }
                if self.iconst(zero) == Some(0) {
                    return Some((i, test, value, zero));
                }
            }
            None
        });
        let (test, value) = cmp.map_or((IntCC::Ne, cond), |(_, test, value, _)| (test, value));
        let value = f.resolve(value);
        let ty = self.ty(value);
        if !matches!(ty, Type::I32 | Type::I64) || self.c.uses[value.index()] != 2 {
            return None;
        }
        let insts = &f.block_insts(Block(self.cur_block))[..self.cur_pos];
        let &[.., penultimate, last] = insts else { return None };
        let (pos, store) = if cmp.is_some_and(|(cmp, ..)| last == cmp) {
            (insts.len() - 2, penultimate)
        } else {
            (insts.len() - 1, last)
        };
        let InstData::Store { flags, value: stored, addr, offset } = *f.inst(store) else { return None };
        if flags.contains(MemFlags::VOLATILE) || f.resolve(stored) != value {
            return None;
        }
        let update = f.value_inst(value)?;
        if self.c.inst_block[update.index()] != self.cur_block
            || self.c.fused[update.index()]
            || self.c.hoist_to[update.index()] != NONE
        {
            return None;
        }
        let InstData::Binary { op, args: [mut lhs, mut rhs] } = *f.inst(update) else { return None };
        if op == BinaryOp::Iadd && self.iconst(lhs).is_some() {
            std::mem::swap(&mut lhs, &mut rhs);
        }
        let op = match (op, self.iconst(rhs)) {
            (BinaryOp::Iadd, Some(1)) => AluOp::Add,
            (BinaryOp::Isub, Some(1)) => AluOp::Sub,
            (BinaryOp::Iadd, Some(n)) if n == ty.mask() => AluOp::Sub,
            _ => return None,
        };
        let load = self.fusable(lhs, update)?;
        if insts[..pos].iter().rfind(|&&i| !f.inst(i).is_pure()).copied() != Some(load) {
            return None;
        }
        let InstData::Load { flags: load_flags, ty: from_ty, addr: from, offset: from_offset } = *f.inst(load) else {
            return None;
        };
        if load_flags.contains(MemFlags::VOLATILE) || from_ty != ty || from_offset != offset || f.resolve(from) != f.resolve(addr) {
            return None;
        }
        if let Some((cmp, _, _, zero)) = cmp {
            self.fuse(cmp);
            self.consume(zero);
        }
        self.fuse(store);
        self.fuse(update);
        self.fuse(load);
        self.consume(rhs);
        self.consume(from);
        let mem = self.amode(addr, i64::from(offset), store);
        self.emit(MInst::AluMemImm { sz: nat_sz(ty), op, mem, imm: 1, locked: false });
        Some(if test == IntCC::Eq { Cc::E } else { Cc::Ne })
    }

    fn store_update(&mut self, store: Inst, value: Value, addr: Value, offset: i32) -> bool {
        let f = self.f;
        let ty = self.ty(value);
        if !matches!(ty, Type::I8 | Type::I16 | Type::I32 | Type::I64) {
            return false;
        }
        let Some(update) = self.fusable(value, store) else { return false };
        let InstData::Binary { op, args: [a, b] } = *f.inst(update) else { return false };
        let op = match op {
            BinaryOp::Iadd => AluOp::Add,
            BinaryOp::Isub => AluOp::Sub,
            BinaryOp::Band => AluOp::And,
            BinaryOp::Bor => AluOp::Or,
            BinaryOp::Bxor => AluOp::Xor,
            _ => return false,
        };
        if op == AluOp::Add
            && (self.deferred_scale_mul(a, update).is_some() || self.deferred_scale_mul(b, update).is_some())
        {
            return false;
        }
        let last_impure = f.block_insts(Block(self.cur_block))[..self.cur_pos]
            .iter()
            .rev()
            .find(|&&i| !f.inst(i).is_pure())
            .copied();
        let matching_load = |v: Value| -> Option<(Inst, Value)> {
            let load = self.fusable(v, update)?;
            if Some(load) != last_impure {
                return None;
            }
            let InstData::Load { flags: lflags, ty: lty, addr: from, offset: off } = *f.inst(load) else { return None };
            (!lflags.contains(MemFlags::VOLATILE) && lty == ty && f.resolve(from) == f.resolve(addr) && off == offset)
                .then_some((load, from))
        };
        let Some((load, from, rhs)) = matching_load(a)
            .map(|(l, from)| (l, from, b))
            .or_else(|| op.commutes().then(|| matching_load(b).map(|(l, from)| (l, from, a))).flatten())
        else {
            return false;
        };
        // For a wide mask changing one bit, use a qword BTR/BTS/BTC
        // rather than materializing the mask in a register. Keep the full
        // access width: a byte store followed by a qword load can incur a
        // costly store-forwarding stall. The bit index is always <64, so
        // the memory operand cannot address a neighboring qword.
        let bit_update = if ty == Type::I64
            && self.imm(rhs).is_none()
            && matches!(*f.inst(load), InstData::Load { flags, .. } if flags.contains(MemFlags::NOTRAP))
            && matches!(*f.inst(store), InstData::Store { flags, .. } if flags.contains(MemFlags::NOTRAP))
        {
            self.iconst(rhs).and_then(|k| {
                let (op, changed) = match op {
                    AluOp::And => (BitMemOp::Reset, !k),
                    AluOp::Or => (BitMemOp::Set, k),
                    AluOp::Xor => (BitMemOp::Complement, k),
                    _ => return None,
                };
                changed.is_power_of_two().then(|| (op, changed.trailing_zeros() as u8))
            })
        } else {
            None
        };
        self.fuse(update);
        self.fuse(load);
        self.consume(from);
        if let Some((op, bit)) = bit_update {
            self.consume(rhs);
            let mem = self.amode(addr, i64::from(offset), store);
            self.emit(MInst::BitMemImm { op, mem, bit });
        } else if let Some(imm) = self.imm(rhs) {
            self.consume(rhs);
            let mem = self.amode(addr, offset as i64, store);
            self.emit(MInst::AluMemImm { sz: nat_sz(ty), op, mem, imm, locked: false });
        } else {
            let rs = self.reg(rhs);
            let mem = self.amode(addr, offset as i64, store);
            self.emit(MInst::AluMemReg { sz: nat_sz(ty), op, mem, rs });
        }
        true
    }

    fn lower_load(&mut self, rd: Reg, ty: Type, addr: Value, offset: i32, inst: Inst) -> R<()> {
        let op = load_op(ty);
        // Any non-GOT symbol address is RIP-relative (`[rip + sym + offset]`):
        // fold it directly into the load instead of emitting a separate `lea`.
        if let Some(&InstData::SymbolAddr { sym, offset: base }) = self.f.value_inst_data(self.f.resolve(addr))
            && let Some(offset) = offset.checked_add(base)
            && let (target, false) = self.symbol_target(sym)?
        {
            self.consume(addr);
            self.emit(MInst::LoadSymbol { op, rd, target, offset });
        } else if self.foldable_tls_addr(addr, inst)
            && let InstData::TlsAddr { data } = *self.f.inst(self.f.value_inst(self.f.resolve(addr)).unwrap())
            && op == LoadOp::Q64
        {
            // The one use of a local-exec TLS address is this 64-bit load:
            // read it straight from the segment instead of materializing
            // the address with `mov r, fs:0; lea r, [r + disp32]`.
            self.consume(addr);
            self.emit(MInst::TlsLoad { rd, target: RelocTarget::Data(data), offset });
        } else {
            let mem = self.amode(addr, i64::from(offset), inst);
            self.emit(MInst::Load { op, rd, mem });
        }
        Ok(())
    }

    /// Is the address of a symbol with linkage `l` loaded from the GOT?
    /// On ELF a default-visibility definition can be preempted when it ends
    /// up in a shared object, so it goes through the GOT too (the linker
    /// relaxes the load to a `lea` when the symbol binds locally).
    fn through_got(&self, l: Linkage) -> bool {
        if self.c.win64 { return false; }
        matches!(l, Linkage::Import | Linkage::Weak) || (!self.darwin && matches!(l, Linkage::Export | Linkage::WeakImport))
    }

    /// Whether an imported ELF symbol name belongs to a statically linked Rust
    /// or runtime-shim function rather than a dynamic shared library.
    fn is_rust_local_symbol(name: &str) -> bool {
        name.starts_with("_R")
            || name.starts_with("_ZN")
            || name.starts_with("__rust_")
            || name.starts_with("__rdl_")
            || name.starts_with("__rg_")
            || matches!(
                name,
                "rust_eh_personality" | "rust_begin_unwind" | "rust_oom" | "rust_panic" | "_Unwind_Resume"
            )
    }

    /// Is a direct call of `t` made through its GOT entry (see
    /// [`CallInfo::got`])? On ELF, only for hot calls to external C/FFI
    /// imports and libc memory routines that are likely resolved through a
    /// dynamic shared library.
    fn call_via_got(&self, t: RelocTarget) -> bool {
        if self.c.win64 || self.darwin || self.c.opt_size {
            return false;
        }
        if self.f.blocks.get(self.cur_block as usize).is_some_and(|b| b.cold) {
            return false;
        }
        if self.decls.func_by_name(&self.f.name).is_some_and(|id| self.decls.func(id).cold) {
            return false;
        }
        match t {
            RelocTarget::Func(id) => {
                let d = self.decls.func(id);
                d.linkage == Linkage::Import
                    && !d.cold
                    && !d.noreturn
                    && !d.drop_glue
                    && !d.name.starts_with(crate::X86_INTRINSIC_PREFIX)
                    && !Self::is_rust_local_symbol(&d.name)
            }
            // Only libc memory routines come from a dynamic shared library;
            // compiler-builtins (`__udivti3`, etc.) bind locally and
            // `__stack_chk_fail` is cold/noreturn.
            RelocTarget::LibCall(lc) => matches!(lc, LibCall::Memcpy | LibCall::Memmove | LibCall::Memset),
            _ => false,
        }
    }

    /// The stack-protector guard value (`forge_codegen::stack_protect`):
    /// `%fs:0x28` on Linux (the TCB's `stack_guard`, glibc and musl),
    /// `___stack_chk_guard` through the GOT on Darwin, `__security_cookie`
    /// (MSVC) or `__stack_chk_guard` (MinGW) on Windows.
    fn lower_stack_guard(&mut self, inst: Inst) {
        let rd = self.vreg(self.f.first_result(inst));
        if self.c.win64 {
            let target = if self.c.msvc { LibCall::SecurityCookie } else { LibCall::StackChkGuard };
            self.emit(MInst::LoadSymbol { op: LoadOp::Q64, rd, target: RelocTarget::LibCall(target), offset: 0 });
        } else if self.darwin {
            let addr = self.new_int();
            self.emit(MInst::SymbolAddr { rd: addr, target: RelocTarget::LibCall(LibCall::StackChkGuard), offset: 0, got: true });
            self.emit(MInst::Load { op: LoadOp::Q64, rd, mem: AMode::Base { base: addr, disp: 0 } });
        } else {
            self.emit(MInst::LoadFs { rd, disp: 0x28 });
        }
    }

    /// Some(initial exec?) for an ELF thread-local in the static TLS block, `None` for `__tls_get_addr`.
    fn static_tls_block(&self, data: DataId) -> Option<bool> {
        match self.c.tls?.model_for(self.decls.data(data).linkage) {
            TlsModel::LocalExec => Some(false),
            TlsModel::InitialExec => Some(true),
            TlsModel::GeneralDynamic | TlsModel::LocalDynamic => None,
        }
    }

    /// `v` is a local-exec TLS address defined once, in this block, used
    /// only here: the access can carry the TLS offset itself.
    fn foldable_tls_addr(&self, v: Value, user: Inst) -> bool {
        let v = self.f.resolve(v);
        let Some(d) = self.f.value_inst(v) else { return false };
        self.c.inst_block[d.index()] == self.c.inst_block[user.index()]
            && self.c.uses[v.index()] == 1
            && !self.c.fused[d.index()]
            && self.c.hoist_to[d.index()] == NONE
            && matches!(*self.f.inst(d), InstData::TlsAddr { data } if self.static_tls_block(data) == Some(false))
    }

    pub(super) fn symbol_target(&self, sym: Symbol) -> R<(RelocTarget, bool)> {
        Ok(match sym {
            Symbol::Func(id) => {
                let l = self.decls.func(id).linkage;
                (RelocTarget::Func(id), self.through_got(l))
            }
            Symbol::Data(id) => {
                let d = self.decls.data(id);
                if d.kind == DataKind::ThreadLocal {
                    return Err(CodegenError::Invalid(format!("symbol_addr of thread-local @{}; use tls_addr", d.name)));
                }
                (RelocTarget::Data(id), self.through_got(d.linkage))
            }
        })
    }

    // ------------------------------------------------------------ helpers

    /// Compare the addresses that would be selected, without consuming a
    /// use or fusing a definition. Distinct stack_addr instructions can
    /// name consecutive fields of the same slot.
    fn copy_addr(&self, mut addr: Value, mut off: i32) -> (CopyBase, i32) {
        for _ in 0..4 {
            match self.f.value_inst_data(addr) {
                Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) => addr = self.f.resolve(arg),
                Some(&InstData::Binary { op: BinaryOp::Iadd, args }) if self.ty(addr) == Type::I64 => {
                    let (x, k) = if self.iconst(args[1]).is_some() { (args[0], args[1]) } else { (args[1], args[0]) };
                    let Some(delta) = self.iconst(k).and_then(|c| i32::try_from(c as i64).ok()) else { break };
                    let Some(sum) = off.checked_add(delta) else { break };
                    addr = self.f.resolve(x);
                    off = sum;
                }
                _ => break,
            }
        }
        match self.frame_slot(addr, off) {
            Some((slot, off)) => (CopyBase::Slot(slot), off),
            None => (CopyBase::Reg(addr), off),
        }
    }

    /// 8-byte loads from `[s + o]`, `[s + o + 8]` stored only to `[d + p]`,
    /// `[d + p + 8]`: one 16-byte `movups` load and store (8 bytes of code
    /// instead of 16), as a copy of 16 bytes or more is.
    fn pair_copy(&mut self, last: Inst) -> bool {
        let f = self.f;
        let k = self.cur_pos;
        let insts = f.block_insts(Block(self.cur_block));
        if k == 0 || insts.get(k) != Some(&last) {
            return false;
        }
        let store = |me: &Self, i: Inst| match *f.inst(i) {
            InstData::Store { flags, value, addr, offset }
                if !flags.contains(MemFlags::VOLATILE) && !me.c.fused[i.index()] && me.c.hoist_to[i.index()] == NONE =>
            {
                Some((f.resolve(value), f.resolve(addr), offset))
            }
            _ => None,
        };
        let load = |me: &Self, v: Value| -> Option<(Inst, Type, Value, i32)> {
            let i = f.value_inst(v)?;
            match *f.inst(i) {
                InstData::Load { ty: ty @ (Type::I64 | Type::F64), flags, addr, offset }
                    if !flags.contains(MemFlags::VOLATILE)
                        && me.c.uses[v.index()] == 1
                        && me.c.inst_block[i.index()] == me.cur_block
                        && !me.c.fused[i.index()]
                        && me.c.hoist_to[i.index()] == NONE =>
                {
                    Some((i, ty, f.resolve(addr), offset))
                }
                _ => None,
            }
        };
        let color = |me: &Self, i: Inst| me.c.inst_color[i.index()];
        let entry = f.entry_block();
        let can_use_noalias = entry.is_some_and(|e| f.block_params(e).len() == f.sig.params.len());
        let disjoint_bases = |a: CopyBase, b: CopyBase| -> bool {
            match (a, b) {
                // Distinct IR stack slots may be colored to the same frame
                // memory when their live ranges do not overlap, so never treat
                // `(Slot(s1), Slot(s2))` as disjoint here.
                (CopyBase::Slot(_), CopyBase::Reg(v)) | (CopyBase::Reg(v), CopyBase::Slot(_)) => {
                    matches!(f.value_def(v), ValueDef::Param(pb, _) if Some(pb) == entry)
                }
                (CopyBase::Reg(v1), CopyBase::Reg(v2)) if v1 != v2 && can_use_noalias => {
                    match (f.value_def(v1), f.value_def(v2)) {
                        (ValueDef::Param(b1, p1), ValueDef::Param(b2, p2))
                            if Some(b1) == entry && Some(b2) == entry && p1 != p2 =>
                        {
                            f.noalias_args.contains(&u32::from(p1)) || f.noalias_args.contains(&u32::from(p2))
                        }
                        _ => false,
                    }
                }
                _ => false,
            }
        };
        let Some((v_last, d, o)) = store(self, last) else { return false };
        let Some((l2, ty2, la2, lo2)) = load(self, v_last) else { return false };
        let (dst, o2) = self.copy_addr(d, o);
        let (src, lo2) = self.copy_addr(la2, lo2);
        // Address arithmetic and lifetime markers between stores emit no code
        // and do not advance `inst_color`, so skipping them here is sound
        // (and `disjoint_bases` never assumes distinct stack slots do not
        // share colored frame memory). Never skip an access, a call or a barrier.
        let mut prev = insts[..k].iter().rev().take(96).copied().filter(|&i| !matches!(f.inst(i),
            InstData::StackAddr { .. } | InstData::Iconst { .. } | InstData::Lifetime { .. }
            | InstData::Unary { op: UnaryOp::NonNull, .. } | InstData::Binary { op: BinaryOp::Iadd, .. }));
        let pair = |a: i32, b: i32, c: i32, d: i32| {
            let delta = i64::from(c) - i64::from(a);
            delta.abs() == 8 && i64::from(d) - i64::from(b) == delta
        };
        #[derive(Clone, Copy)]
        struct CopyItem {
            st: Inst,
            ld: Inst,
            ty: Type,
            dst_off: i32,
            src_off: i32,
        }
        let mut run: SmallVec<[CopyItem; 8]> = SmallVec::new();
        run.push(CopyItem { st: last, ld: l2, ty: ty2, dst_off: o2, src_off: lo2 });
        for si in prev.clone().take(15) {
            let Some((v, sd, so)) = store(self, si) else { break };
            let Some((li, lty, ls, lo)) = load(self, v) else { break };
            let (db, so) = self.copy_addr(sd, so);
            let (sb, lo) = self.copy_addr(ls, lo);
            if db != dst || sb != src {
                break;
            }
            run.push(CopyItem { st: si, ld: li, ty: lty, dst_off: so, src_off: lo });
        }
        run.reverse();
        let slot_has_narrow_store = |me: &Self, slot: u32, lo_off: i32| -> bool {
            let Some(&m) = me.c.slot_narrow_mask.get(slot as usize) else { return false };
            if m == 0 {
                return false;
            }
            let lo = i64::from(lo_off);
            let hi = lo + 16;
            if (lo < 0 || hi > 63 * 8) && (m & (1u64 << 63)) != 0 {
                return true;
            }
            if lo < 63 * 8 && hi > 0 {
                let g0 = (lo.max(0) / 8).min(62) as u32;
                let g1 = ((hi - 1).max(0) / 8).min(62) as u32;
                let mut q = 0u64;
                for g in g0..=g1 {
                    q |= 1u64 << g;
                }
                if (m & q) != 0 {
                    return true;
                }
            }
            false
        };
        // Refuse to widen two 8-byte loads into a 16-byte `movups` when a
        // preceding narrower (<= 8B) store to the same base overlaps
        // `[src + lo_off .. +16)` (earlier in this block, or in another block
        // to the same stack slot), preventing Zen 4 store-to-load forwarding
        // stalls without disabling pairing after unrelated narrow stores.
        let has_narrow_store_hazard = |me: &Self, lo_off: i32, ld1: Inst, ld2: Inst| -> bool {
            let Some(p1) = insts[..=k].iter().rposition(|&i| i == ld1) else { return true };
            let Some(p2) = insts[..=k].iter().rposition(|&i| i == ld2) else { return true };
            let min_ld_pos = p1.min(p2);
            let l0 = i64::from(lo_off);
            let l1 = l0 + 16;
            for &prev_inst in insts[..min_ld_pos].iter().rev().take(256) {
                match *f.inst(prev_inst) {
                    InstData::Call { .. }
                    | InstData::CallIndirect { .. }
                    | InstData::Invoke { .. }
                    | InstData::Fence { .. } => return false,
                    InstData::Store { value, addr, offset, .. } => {
                        let sbytes = i64::from(f.value_type(value).bytes());
                        let (sb, soff) = me.copy_addr(f.resolve(addr), offset);
                        if sb != src {
                            continue;
                        }
                        let s0 = i64::from(soff);
                        let s1 = s0 + sbytes;
                        if sbytes >= 16 {
                            if s0 <= l0 && s1 >= l1 {
                                return false;
                            }
                            continue;
                        }
                        if s1 <= l0 || l1 <= s0 {
                            continue;
                        }
                        return true;
                    }
                    InstData::AtomicStore { value, addr, .. }
                    | InstData::AtomicRmw { value, addr, .. }
                    | InstData::AtomicCas { replacement: value, addr, .. } => {
                        let sbytes = i64::from(f.value_type(value).bytes());
                        if sbytes < 16 {
                            let (sb, soff) = me.copy_addr(f.resolve(addr), 0);
                            if sb != src {
                                continue;
                            }
                            let s0 = i64::from(soff);
                            if s0 + sbytes <= l0 || l1 <= s0 {
                                continue;
                            }
                            return true;
                        }
                    }
                    InstData::MemOp { kind, args: [mdst, _, mlen] } => {
                        let Some(n) = me.iconst(mlen) else { return false };
                        if n == 0 {
                            continue;
                        }
                        let (sb, soff) = me.copy_addr(f.resolve(mdst), 0);
                        if sb != src {
                            continue;
                        }
                        let s0 = i64::from(soff);
                        let s1 = s0.saturating_add(n as i64);
                        if n >= 16 && n % 16 == 0 {
                            if s0 <= l0 && s1 >= l1 {
                                return false;
                            }
                            continue;
                        }
                        if n >= 16
                            && matches!(kind, MemOpKind::Copy | MemOpKind::Move)
                            && matches!(n % 16, 1 | 2 | 4 | 8)
                        {
                            let tail_start = s0.saturating_add((n - n % 16) as i64);
                            if s1 <= l0 || l1 <= tail_start {
                                if s0 <= l0 && tail_start >= l1 {
                                    return false;
                                }
                                continue;
                            }
                            return true;
                        }
                        if s1 <= l0 || l1 <= s0 {
                            continue;
                        }
                        return true;
                    }
                    _ => {}
                }
            }
            if let CopyBase::Slot(slot) = src
                && slot_has_narrow_store(me, slot, lo_off)
            {
                return true;
            }
            false
        };
        let pairs = |me: &Self, run: &[CopyItem]| {
            let mut out: SmallVec<[(usize, Option<usize>); 8]> = SmallVec::new();
            let mut i = 0;
            while i < run.len() {
                if i + 1 < run.len()
                    && pair(run[i].dst_off, run[i].src_off, run[i + 1].dst_off, run[i + 1].src_off)
                {
                    let (low, high) = if run[i].dst_off < run[i + 1].dst_off { (i, i + 1) } else { (i + 1, i) };
                    if !has_narrow_store_hazard(me, run[low].src_off, run[low].ld, run[high].ld) {
                        out.push((low, Some(high)));
                        i += 2;
                        continue;
                    }
                }
                out.push((i, None));
                i += 1;
            }
            out
        };
        if run.len() >= 2 {
            // Check whether every load in `run` can safely sink to `run[0].st`:
            // either no memory write occurred between any load and `run[0].st`,
            // or every intervening write is a non-volatile store provably
            // disjoint from all loads in `run` (e.g., a leading narrow tag store).
            let loads_sinkable = |me: &Self, run: &[CopyItem]| -> bool {
                let first_st = run[0].st;
                let st_col = color(me, first_st);
                if run.iter().all(|r| color(me, r.ld) + 1 == st_col) {
                    return true;
                }
                // Sinking loads past an intervening store requires every load
                // in the run to be non-trapping (either a stack slot or `notrap`).
                if !matches!(src, CopyBase::Slot(_))
                    && !run.iter().all(|r| matches!(*f.inst(r.ld), InstData::Load { flags, .. } if flags.contains(MemFlags::NOTRAP)))
                {
                    return false;
                }
                let Some(st_pos) = insts[..=k].iter().rposition(|&i| i == first_st) else { return false };
                let mut min_ld_pos = st_pos;
                for r in run {
                    let Some(p) = insts[..st_pos].iter().rposition(|&i| i == r.ld) else { return false };
                    if p < min_ld_pos {
                        min_ld_pos = p;
                    }
                }
                let mut prev_col = color(me, insts[min_ld_pos]);
                for &mid in &insts[min_ld_pos + 1..st_pos] {
                    let mc = color(me, mid);
                    if mc == prev_col {
                        continue;
                    }
                    prev_col = mc;
                    let InstData::Store { flags, value, addr, offset } = *f.inst(mid) else { return false };
                    if flags.contains(MemFlags::VOLATILE) {
                        return false;
                    }
                    let (sb, soff) = me.copy_addr(f.resolve(addr), offset);
                    if disjoint_bases(sb, src) {
                        continue;
                    }
                    if sb == src {
                        let sbytes = i64::from(f.value_type(value).bytes());
                        let s0 = i64::from(soff);
                        let s1 = s0 + sbytes;
                        if run.iter().all(|r| {
                            let l0 = i64::from(r.src_off);
                            s1 <= l0 || l0 + 8 <= s0
                        }) {
                            continue;
                        }
                    }
                    return false;
                }
                true
            };
            // Drop leading stores whose loads cannot sink to the start of the run.
            while run.len() >= 2 && !loads_sinkable(self, &run) {
                run.remove(0);
            }
            let groups = pairs(self, &run);
            if groups.iter().any(|g| g.1.is_some()) {
                for r in &run {
                    self.fuse(r.ld);
                }
                for r in &run[..run.len() - 1] {
                    self.c.fused[r.st.index()] = true;
                }
                let address = |i: Inst| match *f.inst(i) {
                    InstData::Store { addr, offset, .. } | InstData::Load { addr, offset, .. } => (addr, i64::from(offset)),
                    _ => unreachable!(),
                };
                // Interleave load/store pairs when source and destination are
                // provably disjoint so only one xmm register is live at a time.
                let interleave = disjoint_bases(src, dst)
                    || (src == dst
                        && run.iter().all(|r1| {
                            let d0 = i64::from(r1.dst_off);
                            run.iter().all(|r2| {
                                let l0 = i64::from(r2.src_off);
                                d0 + 8 <= l0 || l0 + 8 <= d0
                            })
                        }));
                for &(_, high) in &groups {
                    if let Some(h) = high {
                        self.consume(address(run[h].st).0);
                        self.consume(address(run[h].ld).0);
                    }
                }
                if interleave {
                    for &(i, high) in &groups {
                        let (lop, sop, reg) = if high.is_some() {
                            (LoadOp::V128, StoreOp::V128, self.new_vec())
                        } else {
                            let ty = run[i].ty;
                            let r = if ty == Type::F64 { self.new_vec() } else { self.new_int() };
                            (load_op(ty), store_op(ty), r)
                        };
                        let (la, loff) = address(run[i].ld);
                        let lmem = self.amode(la, loff, run[i].ld);
                        self.emit(MInst::Load { op: lop, rd: reg, mem: lmem });
                        let (sa, soff) = address(run[i].st);
                        let smem = self.amode(sa, soff, run[i].st);
                        self.emit(MInst::Store { op: sop, rs: reg, mem: smem });
                    }
                } else {
                    let mut regs: SmallVec<[Reg; 8]> = SmallVec::new();
                    for &(i, high) in &groups {
                        let (op, rd) = if high.is_some() {
                            (LoadOp::V128, self.new_vec())
                        } else {
                            let ty = run[i].ty;
                            let r = if ty == Type::F64 { self.new_vec() } else { self.new_int() };
                            (load_op(ty), r)
                        };
                        let (a, off) = address(run[i].ld);
                        let mem = self.amode(a, off, run[i].ld);
                        self.emit(MInst::Load { op, rd, mem });
                        regs.push(rd);
                    }
                    for (&(i, high), &rs) in groups.iter().zip(&regs) {
                        let op = if high.is_some() { StoreOp::V128 } else { store_op(run[i].ty) };
                        let (a, off) = address(run[i].st);
                        let mem = self.amode(a, off, run[i].st);
                        self.emit(MInst::Store { op, rs, mem });
                    }
                }
                return true;
            }
        }
        // Alternating: load, store `s1`, load (right before `last`), `last`.
        if prev.next() != Some(l2) {
            return false;
        }
        let Some(s1) = prev.next() else { return false };
        let Some((v1, a1, o1)) = store(self, s1) else { return false };
        let Some((l1, _, la1, lo1)) = load(self, v1) else { return false };
        let (db, do1) = self.copy_addr(a1, o1);
        let (sb, so1) = self.copy_addr(la1, lo1);
        if db != dst || sb != src || !pair(do1, so1, o2, lo2) {
            return false;
        }
        // The second load moves above the first store.
        if color(self, l1) + 1 != color(self, s1) || color(self, l2) != color(self, s1) {
            return false;
        }
        let disjoint = (src == dst && lo2.abs_diff(do1) >= 8) || disjoint_bases(src, dst);
        if !disjoint {
            return false;
        }
        let low_src_off = if do1 < o2 { so1 } else { lo2 };
        if has_narrow_store_hazard(self, low_src_off, l1, l2) {
            return false;
        }
        self.fuse(l1);
        self.fuse(l2);
        self.c.fused[s1.index()] = true;
        self.consume(la2);
        self.consume(d);
        let x = self.new_vec();
        let delta = if do1 < o2 { 0 } else { -8 };
        let lm = self.amode(la1, i64::from(lo1) + delta, l1);
        self.emit(MInst::Load { op: LoadOp::V128, rd: x, mem: lm });
        let sm = self.amode(a1, i64::from(o1) + delta, s1);
        self.emit(MInst::Store { op: StoreOp::V128, rs: x, mem: sm });
        true
    }

    /// Address mode for an access at `addr + offset`:
    /// `[base + index << shift + disp]`, folding constant offsets, stack
    /// slots, and one add with an optionally scaled index.
    pub(super) fn amode(&mut self, addr: Value, offset: i64, user: Inst) -> AMode {
        let mut a = self.f.resolve(addr);
        let mut disp = offset;
        let mut user = user;
        // a = x + const
        while let Some(d) = self.fusable(a, user)
            && let InstData::Binary { op: BinaryOp::Iadd, args } = *self.f.inst(d)
        {
            let (x, k) = if self.iconst(args[1]).is_some() { (args[0], args[1]) } else { (args[1], args[0]) };
            let Some(c) = self.iconst(k) else { break };
            let Some(nd) = disp.checked_add(c as i64).filter(|&nd| i32::try_from(nd).is_ok()) else { break };
            if self.iconst(x).is_some() {
                break;
            }
            self.fuse(d);
            self.consume(k);
            disp = nd;
            a = self.f.resolve(x);
            user = d;
        }
        if disp != disp as i32 as i64 {
            let rn = self.reg(a);
            let c = self.load_const(Sz::Q, disp as u64);
            return AMode::Index { base: rn, index: c, shift: 0, disp: 0 };
        }
        let disp = disp as i32;
        if let Some((slot, off)) = self.frame_slot(a, disp) {
            self.consume(a);
            return AMode::Slot { slot, off };
        }
        if let Some(d) = self.fusable(a, user)
            && let InstData::Binary { op: BinaryOp::Iadd, args } = *self.f.inst(d)
            // A constant beyond disp32 can be materialized as the SIB base.
            // Preserve the previous path for small immediates whose offset
            // sum overflowed, and for two constants.
            && (self.iconst(args[0]).is_none() || self.iconst(args[1]).is_none())
            && self.imm(args[0]).is_none()
            && self.imm(args[1]).is_none()
        {
            self.fuse(d);
            return self.add_amode(d, args[0], args[1], disp);
        }
        // `x + y` / `x + (y << k)` only used as the address of loads and
        // stores of its block: every one of them takes the indexed SIB mode
        // `[base + index*scale + disp]` and the add dies (its operands get
        // one more reader each).
        if self.ty(a) == Type::I64
            && self.c.other_uses[a.index()] == 0
            && let Some(d) = self.f.value_inst(a)
            && self.c.inst_block[d.index()] == self.c.inst_block[user.index()]
            && !self.c.fused[d.index()]
            && self.c.hoist_to[d.index()] == NONE
            && let InstData::Binary { op: BinaryOp::Iadd, args } = *self.f.inst(d)
            // A constant beyond disp32 can be materialized as the SIB base.
            // Preserve the previous path for small immediates whose offset
            // sum overflowed, and for two constants.
            && (self.iconst(args[0]).is_none() || self.iconst(args[1]).is_none())
            && self.imm(args[0]).is_none()
            && self.imm(args[1]).is_none()
        {
            self.consume(a);
            let (x, y) = (self.f.resolve(args[0]), self.f.resolve(args[1]));
            for (b, i) in [(x, y), (y, x)] {
                if b != i && let Some((_, src, _, shift, _)) = self.scaled_index(i, d) {
                    let s = self.f.resolve(src);
                    self.c.uses[b.index()] += 1;
                    self.c.uses[s.index()] += 1;
                    return self.indexed_amode(b, s, shift, disp);
                }
                if b != i && let Some(shift) = self.deferred_scale_mul(i, d) {
                    self.c.uses[b.index()] += 1;
                    self.c.uses[i.index()] += 1;
                    return self.indexed_amode(b, i, shift, disp);
                }
            }
            self.c.uses[x.index()] += 1;
            self.c.uses[y.index()] += 1;
            return self.indexed_amode(x, y, 0, disp);
        }
        let base = self.reg(a);
        AMode::Base { base, disp }
    }

    fn frame_slot(&self, addr: Value, disp: i32) -> Option<(u32, i32)> {
        let mut a = self.f.resolve(addr);
        while let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = self.f.value_inst_data(a) {
            a = self.f.resolve(arg);
        }
        let InstData::StackAddr { slot, offset } = *self.f.value_inst_data(a)? else { return None };
        if self.c.win64 && self.f.slots[slot.index()].align > 16 {
            return None;
        }
        let off = offset.checked_add(disp)?;
        Self::fits_slot_disp(off).then_some((slot.0, off))
    }

    fn indexed_amode(&mut self, base: Value, index: Value, shift: u8, disp: i32) -> AMode {
        if let Some((slot, off)) = self.frame_slot(base, disp) {
            self.consume(base);
            AMode::SlotIndex { slot, off, index: self.reg(index), shift }
        } else if shift == 0 && let Some((slot, off)) = self.frame_slot(index, disp) {
            self.consume(index);
            AMode::SlotIndex { slot, off, index: self.reg(base), shift: 0 }
        } else {
            AMode::Index { base: self.reg(base), index: self.reg(index), shift, disp }
        }
    }

    /// A value computed as a SIB scale times an index (`idx << 1..=3` or
    /// `idx * (2|4|8)`). Returns `(def, index, scale, shift, single_use)`.
    fn scaled_index(&self, v: Value, user: Inst) -> Option<(Inst, Value, Value, u8, bool)> {
        let rv = self.f.resolve(v);
        let (d, single) = if let Some(d) = self.fusable(rv, user) {
            (d, true)
        } else if self.ty(rv) == Type::I64
            && self.c.non_scale_uses[rv.index()] == 0
            && let Some(d) = self.f.value_inst(rv)
            && !self.c.fused[d.index()]
            && self.c.hoist_to[d.index()] == NONE
        {
            (d, false)
        } else {
            return None;
        };
        let InstData::Binary { op, args: [a, b] } = *self.f.inst(d) else { return None };
        let (index, scale, shift) = match op {
            BinaryOp::Ishl => (a, b, self.iconst(b)? % u64::from(self.ty(rv).bits())),
            BinaryOp::Imul => {
                let (index, scale) = if self.iconst(a).is_some() { (b, a) } else { (a, b) };
                let k = self.iconst(scale)?;
                if !k.is_power_of_two() { return None; }
                (index, scale, u64::from(k.trailing_zeros()))
            }
            _ => return None,
        };
        if self.iconst(index).is_some() {
            return None;
        }
        (1..=3).contains(&shift).then_some((d, index, scale, shift as u8, single))
    }

    /// True if `v = imul(idx, (3|5|9) << s)` (`s in 1..=3`) is lowered as
    /// `lea (idx, idx, m-1)` alone (deferring `<< s` into every SIB user).
    fn deferred_scale_mul(&self, v: Value, user: Inst) -> Option<u8> {
        let rv = self.f.resolve(v);
        if self.c.non_scale_uses[rv.index()] != 0 {
            return None;
        }
        let d = self.f.value_inst(rv)?;
        if self.c.inst_block[d.index()] != self.c.inst_block[user.index()]
            || self.c.fused[d.index()]
            || self.c.hoist_to[d.index()] != NONE
        {
            return None;
        }
        let (_, _, shift) = super::odd_shift_scale_def(self.f, rv)?;
        Some(shift)
    }

    fn scaled_add(&mut self, d: Inst, x: Value, y: Value, disp: i32) -> Option<AMode> {
        let (rx, ry) = (self.f.resolve(x), self.f.resolve(y));
        if rx == ry {
            return None;
        }
        for (base, scaled) in [(x, y), (y, x)] {
            if let Some((di, index, scale, shift, single)) = self.scaled_index(scaled, d) {
                if single {
                    self.fuse(di);
                    self.consume(scale);
                } else {
                    self.consume(scaled);
                    let s = self.f.resolve(index);
                    self.c.uses[s.index()] += 1;
                }
                return Some(self.indexed_amode(base, index, shift, disp));
            }
            // Fold `base + idx * ((3|5|9) << s)` for `s in 1..=3` (e.g. 6, 10, 12,
            // 18, 20, 24, 36, 40, 72) into a 1-cycle `lea (idx, idx, m-1), tmp`
            // plus free SIB scale `<< s` in `[base + tmp*2^s + disp]`.
            if self.ty(scaled) == Type::I64
                && let Some(di) = self.fusable(scaled, d)
                && let InstData::Binary { op: BinaryOp::Imul, args: [a, b] } = *self.f.inst(di)
            {
                let (index, scale) = if self.iconst(a).is_some() { (b, a) } else { (a, b) };
                if self.iconst(index).is_none()
                    && let Some(k) = self.iconst(scale)
                    && k > 0
                {
                    let shift = k.trailing_zeros();
                    let odd = k >> shift;
                    if (1..=3).contains(&shift) && matches!(odd, 3 | 5 | 9) {
                        self.fuse(di);
                        self.consume(scale);
                        let idx_r = self.reg(index);
                        let tmp = self.new_int();
                        let m_shift = (odd - 1).trailing_zeros() as u8;
                        self.emit(MInst::Lea {
                            sz: Sz::Q,
                            rd: tmp,
                            mem: AMode::Index { base: idx_r, index: idx_r, shift: m_shift, disp: 0 },
                        });
                        if let Some((slot, off)) = self.frame_slot(base, disp) {
                            self.consume(base);
                            return Some(AMode::SlotIndex { slot, off, index: tmp, shift: shift as u8 });
                        }
                        return Some(AMode::Index { base: self.reg(base), index: tmp, shift: shift as u8, disp });
                    }
                }
            }
            if let Some(shift) = self.deferred_scale_mul(scaled, d) {
                return Some(self.indexed_amode(base, scaled, shift, disp));
            }
        }
        None
    }

    fn add_amode(&mut self, d: Inst, x: Value, y: Value, disp: i32) -> AMode {
        if let Some(mem) = self.scaled_add(d, x, y, disp) {
            return mem;
        }
        self.indexed_amode(x, y, 0, disp)
    }

    /// The address of the load that reads `callee` (through `nonnull`),
    /// folded into the indirect call `call`: the load's one use, in its
    /// block, with no write to memory between them but the call's own.
    fn loaded_target(&mut self, callee: Value, call: Inst) -> Option<AMode> {
        // The jump reads its target after the epilogue frees the frame. A
        // slot's address held in a plain register (a block parameter, a
        // select, a Win64 slot aligned above 16) is no register the
        // emitter knows to read before it: such a function loads first.
        if self.c.has_stack_addr {
            return None;
        }
        let f = self.f;
        let mut v = f.resolve(callee);
        let mut marker = None;
        if let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(v) {
            if self.c.uses[v.index()] != 1 {
                return None;
            }
            marker = Some(v);
            v = f.resolve(arg);
        }
        let d = f.value_inst(v)?;
        let InstData::Load { ty: Type::I64, flags, addr, offset } = *f.inst(d) else { return None };
        // A call starts a color of its own: the load's is the one before.
        let color = self.c.inst_color[call.index()] - u32::from(f.inst(call).writes_memory());
        if flags.contains(MemFlags::VOLATILE)
            || self.c.uses[v.index()] != 1
            || self.c.inst_block[d.index()] != self.c.inst_block[call.index()]
            || self.c.inst_color[d.index()] != color
            || self.c.fused[d.index()]
            || self.c.hoist_to[d.index()] != NONE
        {
            return None;
        }
        self.fuse(d);
        if let Some(m) = marker {
            self.consume(m);
        }
        Some(self.amode(addr, offset as i64, d))
    }

    /// A single-use load of type `ty` that can be folded into `user` as a
    /// memory operand.
    pub(super) fn mem_operand(&mut self, v: Value, user: Inst, ty: Type) -> Option<AMode> {
        let d = self.fusable(v, user)?;
        let InstData::Load { ty: lty, addr, offset, .. } = *self.f.inst(d) else { return None };
        if lty != ty {
            return None;
        }
        self.fuse(d);
        Some(self.amode(addr, offset as i64, d))
    }

    /// `uext(lo) | (uext(hi) << 32)` of two i32 loads of adjacent words
    /// (`a | b`, computed by `inst`) with no store since: the address of
    /// the 64-bit word they make up (forwarding rebuilt an 8-byte copy
    /// from its two fields; a load is one instruction, the shift and the
    /// or are two).
    fn halves_word(&mut self, inst: Inst, a: Value, b: Value) -> Option<AMode> {
        let f = self.f;
        let color = self.c.inst_color[inst.index()];
        let blk = self.c.inst_block[inst.index()];
        let load32 = |me: &Self, v: Value| -> Option<(Value, i32)> {
            let InstData::Unary { op: UnaryOp::Uext, arg, .. } = *f.value_inst_data(f.resolve(v))? else { return None };
            let d = f.value_inst(f.resolve(arg))?;
            let InstData::Load { ty: Type::I32, flags, addr, offset } = *f.inst(d) else { return None };
            (!flags.contains(MemFlags::VOLATILE) && me.c.inst_block[d.index()] == blk && me.c.inst_color[d.index()] == color)
                .then(|| (f.resolve(addr), offset))
        };
        for (lo, hi) in [(a, b), (b, a)] {
            let Some((p, o)) = load32(self, lo) else { continue };
            let Some(&InstData::Binary { op: BinaryOp::Ishl, args: sa }) = f.value_inst_data(f.resolve(hi)) else { continue };
            if self.iconst(sa[1]) != Some(32) {
                continue;
            }
            let Some((p2, o2)) = load32(self, sa[0]) else { continue };
            if p2 != p || o.checked_add(4) != Some(o2) {
                continue;
            }
            self.consume(a);
            self.consume(b);
            self.c.uses[p.index()] += 1;
            return Some(self.amode(p, o as i64, inst));
        }
        None
    }

    // ------------------------------------------------------------- unary

    fn lower_unary(&mut self, inst: Inst, op: UnaryOp, ty: Type, arg: Value) -> R<()> {
        let f = self.f;
        let res = f.first_result(inst);
        let aty = self.ty(arg);
        if op == UnaryOp::Trunc || op == UnaryOp::NonNull || (op == UnaryOp::Uext && self.c.alias[res.index()] != NONE) {
            return Ok(()); // register alias, see `alias`
        }
        if forge_codegen::legalize::is_v128_split(f, inst) {
            // v128 -> (lo, hi) i64 halves (legalized `bitcast.i128`).
            let rn = self.reg(arg);
            let (lo, hi) = (f.result(inst, 0), f.result(inst, 1));
            if self.c.uses[lo.index()] > 0 {
                let rd = self.vreg(lo);
                self.emit(MInst::XmmToGpr { sz: Sz::Q, rd, rn });
            }
            if self.c.uses[hi.index()] > 0 {
                let rd = self.vreg(hi);
                self.emit(MInst::VExtr { size: 3, rd, rn, lane: 1 });
            }
            return Ok(());
        }
        if aty.is_vector() || ty.is_vector() {
            return unsupported(format!("{} from {aty} to {ty}", op.name()));
        }
        let rd = self.vreg(res);
        // The bits of a value read from memory (`f64::to_bits` of a field,
        // in every `total_cmp`): read them into the other kind of register,
        // instead of a load and a move between the two.
        if op == UnaryOp::Bitcast
            && ty.is_int() != aty.is_int()
            && matches!(ty, Type::I16 | Type::I32 | Type::I64 | Type::F16 | Type::F32 | Type::F64)
            && ty.bytes() == aty.bytes()
            && let Some(mem) = self.mem_operand(arg, inst, aty)
        {
            self.emit(MInst::Load { op: load_op(ty), rd, mem });
            return Ok(());
        }
        match op {
            UnaryOp::Sext | UnaryOp::Uext => {
                let signed = op == UnaryOp::Sext;
                let wide = ty.bits() == 64;
                // Extending loads.
                if let Some(d) = self.fusable(arg, inst)
                    && let InstData::Load { ty: lty, addr, offset, .. } = *f.inst(d)
                {
                    let lop = match (lty, signed, wide) {
                        (Type::I8, false, _) => Some(LoadOp::U8),
                        (Type::I16, false, _) => Some(LoadOp::U16),
                        (Type::I32, false, _) => Some(LoadOp::U32),
                        (Type::I8, true, true) => Some(LoadOp::S8Q),
                        (Type::I8, true, false) => Some(LoadOp::S8L),
                        (Type::I16, true, true) => Some(LoadOp::S16Q),
                        (Type::I16, true, false) => Some(LoadOp::S16L),
                        (Type::I32, true, _) => Some(LoadOp::S32Q),
                        _ => None,
                    };
                    if let Some(lop) = lop {
                        self.fuse(d);
                        let mem = self.amode(addr, offset as i64, d);
                        self.emit(MInst::Load { op: lop, rd, mem });
                        return Ok(());
                    }
                }
                if !signed && self.known_zext(arg) {
                    let rn = self.reg(arg);
                    self.emit(MInst::Mov { rd, rm: rn });
                } else {
                    let rn = self.reg(arg);
                    self.emit(MInst::Ext { signed, from: nat_sz(aty), to: if wide && signed { Sz::Q } else { Sz::L }, rd, rn });
                }
            }
            // The lowest set bit of a nonzero operand is among its own
            // bits, whatever the bits above them hold: a narrow `ctz`
            // scans the 32-bit register as it is.
            UnaryOp::Ctz | UnaryOp::Clz if (aty.bits() >= 32 || op == UnaryOp::Ctz) && self.nonzero_at(inst, arg) => {
                let rn = self.reg(arg);
                let op = if op == UnaryOp::Ctz { self.ctz_op(true) } else { self.clz_op(true) };
                let sz = if aty.bits() >= 32 { op_sz(aty) } else { Sz::L };
                self.emit(MInst::Bit { op, sz, rd, rn });
            }
            UnaryOp::SToF | UnaryOp::UToF => {
                let signed = op == UnaryOp::SToF;
                let fb = aty.bits();
                let half = ty == Type::F16;
                let dst = if half { self.new_float() } else { rd };
                let fs = if half { FSz::S } else { fsz(ty) };
                if signed {
                    let rn = if fb < 32 { self.ext32(arg, true) } else { self.reg(arg) };
                    self.emit(MInst::IntToF { isz: Sz::op(fb), fsz: fs, rd: dst, rn });
                } else if fb < 32 {
                    let rn = self.ext32(arg, false);
                    self.emit(MInst::IntToF { isz: Sz::L, fsz: fs, rd: dst, rn });
                } else if fb == 32 {
                    let rn = self.ext64(arg, false);
                    self.emit(MInst::IntToF { isz: Sz::Q, fsz: fs, rd: dst, rn });
                } else {
                    let rn = self.reg(arg);
                    self.emit(MInst::U64ToF { fsz: fs, rd: dst, rn });
                }
                if half {
                    self.emit(MInst::F16Cvt { kind: F16CvtKind::SToH, rd, rn: dst });
                }
            }
            _ => {
                let rn = self.reg(arg);
                self.unary_rr(op, aty, ty, rd, rn)?;
            }
        }
        Ok(())
    }

    /// A `NonNull` marker, an `or` with a nonzero constant, or a unique
    /// incoming branch proved the input to this bit scan nonzero.
    fn nonzero_at(&self, inst: Inst, arg: Value) -> bool {
        let f = self.f;
        let arg = f.resolve(arg);
        match f.value_inst_data(arg) {
            Some(InstData::Unary { op: UnaryOp::NonNull, .. }) => return true,
            Some(&InstData::Binary { op: BinaryOp::Bor, args: [x, y] }) if self.iconst(x).or(self.iconst(y)).is_some_and(|c| c != 0) => {
                return true;
            }
            _ => {}
        }
        let b = Block(self.c.inst_block[inst.index()]);
        if Some(b) == f.entry_block() || self.c.in_edges[b.index()] != 1 { return false }
        let Some(t) = f.terminator(self.c.last_pred[b.index()]) else { return false };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) else { return false };
        let cond = f.resolve(cond);
        if cond == arg { return then_dest.block == b }
        let Some(&InstData::Icmp { cc, args: [x, y] }) = f.value_inst_data(cond) else { return false };
        // Normalize to the predicate true on this edge, with arg on the
        // left. In particular, falling through `x < 128` proves x != 0.
        let cc = if else_dest.block == b { cc.inverse() } else { cc };
        let (cc, bound) = if f.resolve(x) == arg {
            (cc, y)
        } else if f.resolve(y) == arg {
            (cc.swap(), x)
        } else {
            return false;
        };
        match cc {
            IntCC::Ugt => true,
            IntCC::Uge | IntCC::Eq => self.iconst(bound).is_some_and(|k| k != 0),
            IntCC::Ne => self.iconst(bound) == Some(0),
            _ => false,
        }
    }

    fn clz_op(&self, nonzero: bool) -> BitOp {
        if self.c.features.lzcnt { BitOp::Lzcnt } else if nonzero { BitOp::ClzNonZero } else { BitOp::Clz }
    }

    fn ctz_op(&self, nonzero: bool) -> BitOp {
        // REP BSF decodes as TZCNT on BMI1 and BSF otherwise. A proven
        // nonzero scalar input has the same value in both cases. Do not
        // change raw CtzNonZero in the emitter: power-of-two switch
        // dispatch explicitly consumes BSF's zero-input ZF semantics.
        if self.c.features.bmi1 || nonzero { BitOp::Tzcnt } else { BitOp::Ctz }
    }

    /// `rd = op(rn)` on registers; `rn` holds a value of type `aty` (upper
    /// bits undefined), `rd` receives one of type `ty`.
    pub(super) fn unary_rr(&mut self, op: UnaryOp, aty: Type, ty: Type, rd: Reg, rn: Reg) -> R<()> {
        let bits = ty.bits();
        let sz = op_sz(ty);
        // The operand zero-extended to 32 bits when it is narrower.
        let zext32 = |me: &mut Self| {
            if aty.bits() >= 32 {
                rn
            } else {
                let t = me.new_int();
                me.emit(MInst::Ext { signed: false, from: nat_sz(aty), to: Sz::L, rd: t, rn });
                t
            }
        };
        match op {
            UnaryOp::Ineg => self.emit(MInst::Un { op: UnOp::Neg, sz, rd, rn }),
            UnaryOp::Bnot => self.emit(MInst::Un { op: UnOp::Not, sz, rd, rn }),
            UnaryOp::Clz => {
                if bits >= 32 {
                    self.emit(MInst::Bit { op: self.clz_op(false), sz, rd, rn });
                } else {
                    let t = zext32(self);
                    let c = self.new_int();
                    self.emit(MInst::Bit { op: self.clz_op(false), sz: Sz::L, rd: c, rn: t });
                    self.emit(MInst::AluImm { op: AluOp::Sub, sz: Sz::L, flags: false, rd, rn: c, imm: 32 - bits as i32 });
                }
            }
            UnaryOp::Ctz => {
                if bits >= 32 {
                    self.emit(MInst::Bit { op: self.ctz_op(false), sz, rd, rn });
                } else {
                    // The bit above the operand stops the scan at `bits` for
                    // a zero input, so `bsf` never sees zero: no fix-up.
                    let t = self.new_int();
                    self.emit(MInst::AluImm { op: AluOp::Or, sz: Sz::L, flags: false, rd: t, rn, imm: 1 << bits });
                    self.emit(MInst::Bit { op: self.ctz_op(true), sz: Sz::L, rd, rn: t });
                }
            }
            UnaryOp::Popcnt => {
                let t = zext32(self);
                self.emit(MInst::Bit { op: BitOp::Popcnt, sz, rd, rn: t });
            }
            UnaryOp::Bswap => match bits {
                64 | 32 => self.emit(MInst::Un { op: UnOp::Bswap, sz, rd, rn }),
                16 => self.emit(MInst::ShiftImm { op: ShOp::Rol, sz: Sz::W, rd, rn, amt: 8 }),
                _ => self.emit(MInst::Mov { rd, rm: rn }),
            },
            UnaryOp::Bitrev => {
                // Byte swap, then swap nibbles, bit pairs and bits.
                let wide = bits == 64;
                let mut t = self.new_int();
                self.emit(MInst::Un { op: UnOp::Bswap, sz, rd: t, rn });
                for (sh, mask) in [(4u8, 0x0F0F_0F0F_0F0F_0F0Fu64), (2, 0x3333_3333_3333_3333), (1, 0x5555_5555_5555_5555)] {
                    let (a, a2, b, b2, r) = (self.new_int(), self.new_int(), self.new_int(), self.new_int(), self.new_int());
                    self.emit(MInst::ShiftImm { op: ShOp::Shr, sz, rd: a, rn: t, amt: sh });
                    if wide {
                        let m = self.load_const(Sz::Q, mask);
                        self.emit(MInst::Alu { op: AluOp::And, sz, flags: false, rd: a2, rn: a, rm: m });
                        self.emit(MInst::Alu { op: AluOp::And, sz, flags: false, rd: b, rn: t, rm: m });
                    } else {
                        self.emit(MInst::AluImm { op: AluOp::And, sz, flags: false, rd: a2, rn: a, imm: mask as u32 as i32 });
                        self.emit(MInst::AluImm { op: AluOp::And, sz, flags: false, rd: b, rn: t, imm: mask as u32 as i32 });
                    }
                    self.emit(MInst::ShiftImm { op: ShOp::Shl, sz, rd: b2, rn: b, amt: sh });
                    self.emit(MInst::Alu { op: AluOp::Or, sz, flags: false, rd: r, rn: a2, rm: b2 });
                    t = r;
                }
                if bits < 32 {
                    self.emit(MInst::ShiftImm { op: ShOp::Shr, sz: Sz::L, rd, rn: t, amt: (32 - bits) as u8 });
                } else {
                    self.emit(MInst::Mov { rd, rm: t });
                }
            }
            UnaryOp::Sext | UnaryOp::Uext => {
                let signed = op == UnaryOp::Sext;
                self.emit(MInst::Ext { signed, from: nat_sz(aty), to: if bits == 64 && signed { Sz::Q } else { Sz::L }, rd, rn });
            }
            UnaryOp::Trunc | UnaryOp::NonNull => self.emit(MInst::Mov { rd, rm: rn }),
            UnaryOp::Fneg | UnaryOp::Fabs => self.emit(MInst::FNegAbs { abs: op == UnaryOp::Fabs, sz: fsz(ty), rd, rn }),
            UnaryOp::Sqrt => {
                if ty == Type::F16 {
                    let src = self.promote_f16(rn);
                    let t = self.new_float();
                    self.emit(MInst::VUn { op: sse::SQRTSS, wide: false, rd: t, rn: src });
                    self.emit(MInst::F16Cvt { kind: F16CvtKind::SToH, rd, rn: t });
                } else {
                    let o = if ty == Type::F32 { sse::SQRTSS } else { sse::SQRTSD };
                    self.emit(MInst::VUn { op: o, wide: false, rd, rn });
                }
            }
            UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::FTrunc | UnaryOp::Nearest => {
                let imm = match op {
                    UnaryOp::Floor => 9,
                    UnaryOp::Ceil => 10,
                    UnaryOp::FTrunc => 11,
                    _ => 8,
                };
                if ty == Type::F16 {
                    let src = self.promote_f16(rn);
                    let t = self.new_float();
                    self.emit(MInst::VUnImm { op: sse::ROUNDSS, wide: false, rd: t, rn: src, imm });
                    self.emit(MInst::F16Cvt { kind: F16CvtKind::SToH, rd, rn: t });
                } else {
                    let o = if ty == Type::F32 { sse::ROUNDSS } else { sse::ROUNDSD };
                    self.emit(MInst::VUnImm { op: o, wide: false, rd, rn, imm });
                }
            }
            UnaryOp::Round => {
                if ty == Type::F16 {
                    let src = self.promote_f16(rn);
                    let t = self.new_float();
                    self.emit(MInst::FRoundAway { sz: FSz::S, rd: t, rn: src });
                    self.emit(MInst::F16Cvt { kind: F16CvtKind::SToH, rd, rn: t });
                } else {
                    self.emit(MInst::FRoundAway { sz: fsz(ty), rd, rn });
                }
            }
            UnaryOp::SToF | UnaryOp::UToF => {
                let signed = op == UnaryOp::SToF;
                let fb = aty.bits();
                let half = ty == Type::F16;
                let dst = if half { self.new_float() } else { rd };
                let fs = if half { FSz::S } else { fsz(ty) };
                if fb == 64 && !signed {
                    self.emit(MInst::U64ToF { fsz: fs, rd: dst, rn });
                } else if signed {
                    let t = if fb < 32 {
                        let t = self.new_int();
                        self.emit(MInst::Ext { signed: true, from: nat_sz(aty), to: Sz::L, rd: t, rn });
                        t
                    } else {
                        rn
                    };
                    self.emit(MInst::IntToF { isz: Sz::op(fb), fsz: fs, rd: dst, rn: t });
                } else {
                    // Zero-extended (to 64 bits) and converted as signed.
                    let t = self.new_int();
                    self.emit(MInst::Ext { signed: false, from: nat_sz(aty), to: Sz::L, rd: t, rn });
                    self.emit(MInst::IntToF { isz: if fb == 32 { Sz::Q } else { Sz::L }, fsz: fs, rd: dst, rn: t });
                }
                if half {
                    self.emit(MInst::F16Cvt { kind: F16CvtKind::SToH, rd, rn: dst });
                }
            }
            UnaryOp::FToSSat | UnaryOp::FToUSat => {
                let signed = op == UnaryOp::FToSSat;
                let (rn, fs) = if aty == Type::F16 { (self.promote_f16(rn), FSz::S) } else { (rn, fsz(aty)) };
                if bits >= 32 {
                    self.emit(MInst::FToInt { signed, isz: sz, fsz: fs, rd, rn });
                } else {
                    let t = self.new_int();
                    self.emit(MInst::FToInt { signed, isz: Sz::L, fsz: fs, rd: t, rn });
                    if signed {
                        let hi = (1u64 << (bits - 1)) - 1;
                        let lo = (-(1i64 << (bits - 1))) as u64 & 0xffff_ffff;
                        let chi = self.load_const(Sz::L, hi);
                        let clo = self.load_const(Sz::L, lo);
                        let t1 = self.new_int();
                        self.emit(MInst::Cmp { sz: Sz::L, rn: t, rm: chi });
                        self.emit(MInst::Cmov { sz: Sz::L, cc: Cc::L, rd: t1, rn: t, rm: chi });
                        self.emit(MInst::Cmp { sz: Sz::L, rn: t1, rm: clo });
                        self.emit(MInst::Cmov { sz: Sz::L, cc: Cc::G, rd, rn: t1, rm: clo });
                    } else {
                        let m = self.load_const(Sz::L, (1u64 << bits) - 1);
                        self.emit(MInst::Cmp { sz: Sz::L, rn: t, rm: m });
                        self.emit(MInst::Cmov { sz: Sz::L, cc: Cc::B, rd, rn: t, rm: m });
                    }
                }
            }
            UnaryOp::FPromote => match (aty, ty) {
                (Type::F16, Type::F32) => self.emit(MInst::F16Cvt { kind: F16CvtKind::HToS, rd, rn }),
                (Type::F16, Type::F64) => {
                    let s = self.promote_f16(rn);
                    self.emit(MInst::VUn { op: sse::CVTSS2SD, wide: false, rd, rn: s });
                }
                _ => self.emit(MInst::VUn { op: sse::CVTSS2SD, wide: false, rd, rn }),
            },
            UnaryOp::FDemote => match (aty, ty) {
                (Type::F32, Type::F16) => self.emit(MInst::F16Cvt { kind: F16CvtKind::SToH, rd, rn }),
                (Type::F64, Type::F16) => self.emit(MInst::F16Cvt { kind: F16CvtKind::DToH, rd, rn }),
                _ => self.emit(MInst::VUn { op: sse::CVTSD2SS, wide: false, rd, rn }),
            },
            UnaryOp::Bitcast => {
                if ty.is_float() {
                    self.emit(MInst::GprToXmm { sz: Sz::from_bits(ty.bits()), rd, rn });
                } else {
                    self.emit(MInst::XmmToGpr { sz: Sz::from_bits(aty.bits()), rd, rn });
                }
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------ binary

    /// For x != 0, K - clz(x) = bsr(x) + (K - (width - 1)).
    /// Rust's `leading_zeros` truncates the count of an i64 to i32 first.
    fn bit_length(&mut self, inst: Inst, a: Value, b: Value, rd: Reg) -> Option<()> {
        let k = self.iconst(a)?;
        let d = self.fusable(b, inst)?;
        let scan = match *self.f.inst(d) {
            InstData::Unary { op: UnaryOp::Trunc, arg, .. } => self.fusable(arg, d)?,
            _ => d,
        };
        let InstData::Unary { op: UnaryOp::Clz, arg, .. } = *self.f.inst(scan) else { return None };
        let width = self.ty(arg).bits();
        let bias = i32::try_from(k).ok()?.checked_sub(width as i32 - 1)?;
        if !matches!(width, 32 | 64) || !self.nonzero_at(scan, arg) {
            return None;
        }
        self.consume(a);
        if d != scan {
            self.fuse(d);
        }
        self.fuse(scan);
        let rn = self.reg(arg);
        let index = if bias == 0 { rd } else { self.new_int() };
        self.emit(MInst::Bit { op: BitOp::Bsr, sz: op_sz(self.ty(arg)), rd: index, rn });
        if bias != 0 {
            self.emit(MInst::AluImm { op: AluOp::Add, sz: op_sz(self.ty(a)), flags: false, rd, rn: index, imm: bias });
        }
        Some(())
    }

    fn lower_binary(&mut self, inst: Inst, op: BinaryOp, a: Value, b: Value) -> R<()> {
        let f = self.f;
        let ty = self.ty(a);
        let rd = self.vreg(f.first_result(inst));
        if op == BinaryOp::Band && let Some(rn) = self.c.rotated_payloads.remove(&inst) {
            self.consume(a);
            self.consume(b);
            self.emit(MInst::ShiftImm { op: ShOp::Shr, sz: Sz::Q, rd, rn, amt: 16 });
            return Ok(());
        }
        if forge_codegen::legalize::is_v128_concat(f, inst) {
            // (lo, hi) i64 halves -> v128 (legalized `bitcast.v128`).
            let lo = self.reg(a);
            if self.iconst(b) == Some(0) {
                self.consume(b);
                self.emit(MInst::GprToXmm { sz: Sz::Q, rd, rn: lo });
                return Ok(());
            }
            let hi = self.reg(b);
            let t = self.new_vec();
            self.emit(MInst::GprToXmm { sz: Sz::Q, rd: t, rn: lo });
            self.emit(MInst::VInsr { size: 3, rd, rn: t, rm: hi, lane: 1 });
            return Ok(());
        }
        if ty.is_vector() {
            return unsupported(format!("{} on {ty}", op.name()));
        }
        let bits = ty.bits();
        let sz = op_sz(ty);
        if bits >= 32 && matches!(op, BinaryOp::Imul | BinaryOp::Smulhi | BinaryOp::Umulhi) && self.mul_both_words(op, a, b, rd) {
            return Ok(());
        }
        if ty == Type::I32 && op == BinaryOp::Umulhi && self.umulhi32_const(a, b, rd, 0) {
            return Ok(());
        }
        match op {
            BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor => {
                if op == BinaryOp::Band && matches!(bits, 32 | 64) && (self.c.features.bmi1 || self.c.features.bmi2)
                    && self.lower_bmi_and(inst, a, b, sz, rd)
                {
                    return Ok(());
                }
                if op == BinaryOp::Isub && bits >= 32 && self.bit_length(inst, a, b, rd).is_some() {
                    return Ok(());
                }
                if bits == 64 && matches!(op, BinaryOp::Iadd | BinaryOp::Isub) && self.deferred_scale_mul(a, inst).is_none() && self.deferred_scale_mul(b, inst).is_none() && self.add_with_carry(inst, op, a, b, rd) {
                    return Ok(());
                }
                let aop = match op {
                    BinaryOp::Iadd => AluOp::Add,
                    BinaryOp::Isub => AluOp::Sub,
                    BinaryOp::Band => AluOp::And,
                    BinaryOp::Bor => AluOp::Or,
                    _ => AluOp::Xor,
                };
                if op == BinaryOp::Bor
                    && ty == Type::I64
                    && let Some(mem) = self.halves_word(inst, a, b)
                {
                    self.emit(MInst::Load { op: load_op(ty), rd, mem });
                    return Ok(());
                }
                // A register BTS directly sets one dynamically selected bit.
                // Its index wraps modulo the operand width, exactly like IR ISHL.
                if op == BinaryOp::Bor && matches!(bits, 32 | 64) {
                    for (base, mask) in [(a, b), (b, a)] {
                        if let Some(d) = self.fusable(mask, inst)
                            && let InstData::Binary { op: BinaryOp::Ishl, args: [one, count] } = *self.f.inst(d)
                            && self.iconst(one) == Some(1)
                            && self.iconst(count).is_none()
                        {
                            self.fuse(d);
                            self.consume(one);
                            let count = self.shift_count(count, d, bits);
                            let rn = self.reg(base);
                            let rm = self.reg(count);
                            self.emit(MInst::Bts { sz, rd, rn, rm });
                            return Ok(());
                        }
                    }
                }
                if op == BinaryOp::Bor && bits >= 32 && self.double_shift(inst, rd, a, b) {
                    return Ok(());
                }
                let (mut a, mut b) = (a, b);
                if aop.commutes() && self.iconst(a).is_some() && self.iconst(b).is_none() {
                    std::mem::swap(&mut a, &mut b);
                }
                if let Some(c) = self.iconst(b) {
                    // A low mask wider than an immediate, `x & (2^n - 1)` for 32 < n < 63: `shl 64-n; shr 64-n`,
                    // One pair saves five bytes over movabs + and. For two masks, the register form is the
                    // same size (2 * 8 = 10 + 2 * 3), uses one fewer instruction, and replaces each pair's
                    // serial shift chain with an independent AND. Prefer it unless optimizing for size,
                    // where rematerialization and register pressure can favor the shift pairs.
                    // A constant with other uses is materialized anyway and stays an `and` (3 bytes).
                    // n = 63 keeps its form. The shifts set CF unlike `and`, so comparisons needing CF/OF keep their own flags.
                    // Uses are counted on the constant, through its `nonnull` / `trunc` aliases.
                    // When `x` is read again later in the block (the tag in its top bits), the shifts
                    // (which overwrite their register) need a copy of it first: `movabs t, mask; and t, x`
                    // is then one instruction fewer for two more bytes, and off the shift chain.
                    if op == BinaryOp::Band
                        && ty == Type::I64
                        && c > u32::MAX as u64
                        && c.leading_zeros() >= 2
                        && c & (c + 1) == 0
                        && self.const_root(b).is_some_and(|k| self.c.non_mask_uses[k.index()] == 0 && self.c.mask_uses[k.index()] <= if self.c.opt_size { 2 } else { 1 })
                    {
                        self.consume(b);
                        let rn = self.reg(a);
                        let t = self.new_int();
                        if !self.c.opt_size && self.c.uses[self.f.resolve(a).index()] > 1 && self.used_later_in_block(a, inst) {
                            self.emit(MInst::MovImm { sz: Sz::Q, rd: t, value: c });
                            self.emit(MInst::Alu { op: AluOp::And, sz: Sz::Q, flags: false, rd, rn: t, rm: rn });
                            return Ok(());
                        }
                        let amt = c.leading_zeros() as u8;
                        self.emit(MInst::ShiftImm { op: ShOp::Shl, sz: Sz::Q, rd: t, rn, amt });
                        self.emit(MInst::ShiftImm { op: ShOp::Shr, sz: Sz::Q, rd, rn: t, amt });
                        return Ok(());
                    }
                    // Zero-extending masks.
                    if op == BinaryOp::Band && matches!(c, 0xff | 0xffff | 0xffff_ffff) && c != ty.mask() {
                        self.consume(b);
                        if ty == Type::I64 && let Some(mem) = self.mem_operand(a, inst, Type::I64) {
                            let lop = match c {
                                0xff => LoadOp::U8,
                                0xffff => LoadOp::U16,
                                _ => LoadOp::U32,
                            };
                            self.emit(MInst::Load { op: lop, rd, mem });
                            return Ok(());
                        }
                        let rn = self.reg(a);
                        let from = Sz::from_bits(64 - c.leading_zeros());
                        self.emit(MInst::Ext { signed: false, from, to: Sz::L, rd, rn });
                        return Ok(());
                    }
                    let dword_mask = op == BinaryOp::Band && bits == 64 && c <= u64::from(u32::MAX);
                    if let Some(imm) = if dword_mask { Some(c as i32) } else { self.imm(b) } {
                        let sz = if dword_mask { Sz::L } else { sz };
                        self.consume(b);
                        if dword_mask && let Some(mem) = self.mem_operand(a, inst, Type::I64) {
                            let tmp = self.new_int();
                            self.emit(MInst::Load { op: LoadOp::U32, rd: tmp, mem });
                            self.emit(MInst::AluImm { op: AluOp::And, sz: Sz::L, flags: false, rd, rn: tmp, imm });
                            return Ok(());
                        }
                        // x + c with x = y + (z << k): one lea.
                        if op == BinaryOp::Iadd
                            && bits >= 32
                            && let Some(d) = self.fusable(a, inst)
                            && let InstData::Binary { op: BinaryOp::Iadd, args } = *f.inst(d)
                            && self.iconst(args[0]).is_none()
                            && self.iconst(args[1]).is_none()
                        {
                            self.fuse(d);
                            let mem = self.add_amode(d, args[0], args[1], imm);
                            self.emit(MInst::Lea { sz, rd, mem });
                            return Ok(());
                        }
                        let rn = self.reg(a);
                        if op == BinaryOp::Isub && imm != i32::MIN {
                            self.emit(MInst::AluImm { op: AluOp::Add, sz, flags: false, rd, rn, imm: imm.wrapping_neg() });
                        } else {
                            self.emit(MInst::AluImm { op: aop, sz, flags: false, rd, rn, imm });
                        }
                        return Ok(());
                    }
                }
                // x + (p <u q): the carry of `cmp p, q` (`adc x, 0`; for
                // `>=`, `sbb x, -1`).
                if op == BinaryOp::Iadd && bits >= 32 && self.deferred_scale_mul(a, inst).is_none() && self.deferred_scale_mul(b, inst).is_none() {
                    for (x, y) in [(a, b), (b, a)] {
                        if let Some(du) = self.fusable(y, inst)
                            && let InstData::Unary { op: UnaryOp::Uext, arg: c, .. } = *f.inst(du)
                            && let Some(dc) = self.fusable(c, du)
                            && let InstData::Icmp { cc, args } = *f.inst(dc)
                            && self.ty(args[0]).bits() <= 64
                            && f.resolve(x) != f.resolve(y)
                        {
                            let (p, q, lt) = match cc {
                                IntCC::Ult => (args[0], args[1], true),
                                IntCC::Ugt => (args[1], args[0], true),
                                IntCC::Uge => (args[0], args[1], false),
                                IntCC::Ule => (args[1], args[0], false),
                                _ => break,
                            };
                            // `emit_icmp` would swap a constant to the right,
                            // and reads the sign flag instead of the carry
                            // for a bound next to the sign bit.
                            if self.iconst(p).is_some() || self.sign_bit_test(if lt { IntCC::Ult } else { IntCC::Uge }, q).is_some() {
                                break;
                            }
                            self.fuse(du);
                            self.fuse(dc);
                            let rn = self.reg(x);
                            // Do not let emit_icmp fold a load by swapping the
                            // operands: ADC/SBB needs the carry from p - q,
                            // not an equivalent condition on different flags.
                            let got = self.emit_icmp(if lt { IntCC::Ult } else { IntCC::Uge }, p, q, None, inst);
                            debug_assert!(got == if lt { Cc::B } else { Cc::Ae });
                            let (aop, imm) = if lt { (AluOp::Adc, 0) } else { (AluOp::Sbb, -1) };
                            self.emit(MInst::AluImm { op: aop, sz, flags: false, rd, rn, imm });
                            return Ok(());
                        }
                    }
                }
                // A conditional stride can be selected in parallel with a min/max
                // using the same flags. The LEA does not have to wait for SETcc.
                if op == BinaryOp::Iadd && bits == 64 {
                    for (base, scaled) in [(a, b), (b, a)] {
                        if let Some((di, index, scale, shift, true)) = self.scaled_index(scaled, inst)
                            && let Some(ext) = self.fusable(index, di)
                            && let InstData::Unary { op: UnaryOp::Uext, arg: cond, .. } = *f.inst(ext)
                            && let Some(cmp) = f.value_inst(f.resolve(cond))
                            && let InstData::Icmp { args, .. } = *f.inst(cmp)
                            && self.ty(args[0]).bits() <= 64
                            && self.c.inst_block[cmp.index()] == self.cur_block
                            && self.deferred_scale_mul(base, inst).is_none()
                        {
                            self.fuse(di);
                            self.fuse(ext);
                            self.consume(scale);
                            let rm = self.reg(base);
                            let rn = self.new_int();
                            self.emit(MInst::Lea { sz, rd: rn, mem: AMode::Base { base: rm, disp: 1 << shift } });
                            let cc = self.lower_cond(cond, inst);
                            self.emit(MInst::Cmov { sz, cc, rd, rn, rm });
                            return Ok(());
                        }
                    }
                }
                if op == BinaryOp::Iadd && bits >= 32 && let Some(mem) = self.scaled_add(inst, a, b, 0) {
                    self.emit(MInst::Lea { sz, rd, mem });
                    return Ok(());
                }
                // Memory operand (the register operand is evaluated first).
                if bits >= 32 {
                    for (x, y) in [(a, b), (b, a)] {
                        if (x == a || aop.commutes())
                            && f.resolve(x) != f.resolve(y)
                            && self.fusable(y, inst).is_some_and(|d| matches!(f.inst(d), InstData::Load { ty: lty, .. } if *lty == ty))
                        {
                            let rn = self.reg(x);
                            let mem = self.mem_operand(y, inst, ty).unwrap();
                            self.emit(MInst::AluMem { op: aop, sz, rd, rn, mem });
                            return Ok(());
                        }
                    }
                }
                // `x + stack address`: one `lea disp(%rsp, x)` instead of
                // materializing the slot address and adding. Memory accesses
                // already spell this address as a slot SIB; a value add (a
                // pointer kept, passed on, or the base of a further indexed
                // access) is the one place that address reached a register.
                if op == BinaryOp::Iadd
                    && bits == 64
                    && (self.frame_slot(a, 0).is_some() || self.frame_slot(b, 0).is_some())
                {
                    let mem = self.indexed_amode(a, b, 0, 0);
                    self.emit(MInst::Lea { sz, rd, mem });
                    return Ok(());
                }
                let rn = self.reg(a);
                let rm = self.reg(b);
                self.emit(MInst::Alu { op: aop, sz, flags: false, rd, rn, rm });
            }
            BinaryOp::Imul => {
                for (x, y) in [(a, b), (b, a)] {
                    if let Some(c) = self.iconst(y) {
                        if c.is_power_of_two() {
                            self.consume(y);
                            let rn = self.reg(x);
                            self.emit(MInst::ShiftImm { op: ShOp::Shl, sz, rd, rn, amt: c.trailing_zeros() as u8 });
                            return Ok(());
                        }
                        if matches!(c, 3 | 5 | 9) && bits >= 32 {
                            self.consume(y);
                            let rn = self.reg(x);
                            let shift = (c - 1).trailing_zeros() as u8;
                            self.emit(MInst::Lea { sz, rd, mem: AMode::Index { base: rn, index: rn, shift, disp: 0 } });
                            return Ok(());
                        }
                        if bits >= 32 && c > 0 {
                            let tz = c.trailing_zeros();
                            let odd = c >> tz;
                            if (1..=3).contains(&tz) && matches!(odd, 3 | 5 | 9) {
                                self.consume(y);
                                let rn = self.reg(x);
                                let m_shift = (odd - 1).trailing_zeros() as u8;
                                if bits == 64
                                    && self.c.non_scale_uses[f.first_result(inst).index()] == 0
                                    && !self.c.fused[inst.index()]
                                    && self.c.hoist_to[inst.index()] == NONE
                                {
                                    self.emit(MInst::Lea { sz, rd, mem: AMode::Index { base: rn, index: rn, shift: m_shift, disp: 0 } });
                                    return Ok(());
                                }
                                let tmp = self.new_int();
                                self.emit(MInst::Lea { sz, rd: tmp, mem: AMode::Index { base: rn, index: rn, shift: m_shift, disp: 0 } });
                                self.emit(MInst::ShiftImm { op: ShOp::Shl, sz, rd, rn: tmp, amt: tz as u8 });
                                return Ok(());
                            }
                        }
                        if let Some(imm) = self.imm(y) {
                            self.consume(y);
                            if bits >= 32 && let Some(mem) = self.mem_operand(x, inst, ty) {
                                self.emit(MInst::ImulMemImm { sz, rd, mem, imm });
                                return Ok(());
                            }
                            let rn = self.reg(x);
                            self.emit(MInst::AluImm { op: AluOp::Imul, sz, flags: false, rd, rn, imm });
                            return Ok(());
                        }
                    }
                }
                if bits >= 32 {
                    for (x, y) in [(a, b), (b, a)] {
                        if self.fusable(y, inst).is_some_and(|d| matches!(f.inst(d), InstData::Load { ty: lty, .. } if *lty == ty)) {
                            let rn = self.reg(x);
                            let mem = self.mem_operand(y, inst, ty).unwrap();
                            self.emit(MInst::AluMem { op: AluOp::Imul, sz, rd, rn, mem });
                            return Ok(());
                        }
                    }
                }
                let rn = self.reg(a);
                let rm = self.reg(b);
                self.emit(MInst::Alu { op: AluOp::Imul, sz, flags: false, rd, rn, rm });
            }
            BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr | BinaryOp::Rotl | BinaryOp::Rotr => {
                let count = self.shift_count(b, inst, bits);
                if ty == Type::I32 && op == BinaryOp::Ushr
                    && let Some(n) = self.iconst(count)
                    && let Some(mul) = self.fusable(a, inst)
                    && let InstData::Binary { op: BinaryOp::Umulhi, args: [x, y] } = *f.inst(mul)
                    && self.mul_partner(BinaryOp::Umulhi, x, y).is_none()
                    && self.umulhi32_const(x, y, rd, (n % 32) as u8)
                {
                    self.fuse(mul);
                    self.consume(count);
                    return Ok(());
                }
                let rn = self.reg(a);
                if let Some(k) = self.iconst(count) {
                    self.consume(count);
                    // A truncated, in-range slice cannot observe bits
                    // rotated in from the low end. The native emitter can
                    // choose RORX when the input register stays live.
                    let sh = if op == BinaryOp::Ushr && self.c.rotate_truncated.contains(f.first_result(inst).index()) {
                        BinaryOp::Rotr
                    } else {
                        op
                    };
                    self.shift_imm(sh, ty, rd, rn, (k % u64::from(bits)) as u8);
                } else {
                    let rm = self.reg(count);
                    self.binary_rrr(op, ty, rd, rn, rm)?;
                }
            }
            BinaryOp::Fadd | BinaryOp::Fsub | BinaryOp::Fmul | BinaryOp::Fdiv => {
                let comm = matches!(op, BinaryOp::Fadd | BinaryOp::Fmul)
                    && (self.decls.commute_float_nans
                        || ((self.fprop(a) | self.fprop(b)) & F_NON_NAN) != 0
                        || self.is_known_non_nan_scalar(a)
                        || self.is_known_non_nan_scalar(b));
                if ty == Type::F16 {
                    let rn = self.reg(a);
                    let rm = self.reg(b);
                    let pa = self.promote_f16(rn);
                    let pb = self.promote_f16(rm);
                    let t = self.new_float();
                    let o = match op {
                        BinaryOp::Fadd => sse::ADDSS,
                        BinaryOp::Fsub => sse::SUBSS,
                        BinaryOp::Fmul => sse::MULSS,
                        _ => sse::DIVSS,
                    };
                    self.emit(MInst::VAlu { op: o, comm, wide: false, rd: t, rn: pa, rm: pb });
                    self.emit(MInst::F16Cvt { kind: F16CvtKind::SToH, rd, rn: t });
                } else {
                    let s = ty == Type::F32;
                    let o = match op {
                        BinaryOp::Fadd => if s { sse::ADDSS } else { sse::ADDSD },
                        BinaryOp::Fsub => if s { sse::SUBSS } else { sse::SUBSD },
                        BinaryOp::Fmul => if s { sse::MULSS } else { sse::MULSD },
                        _ => if s { sse::DIVSS } else { sse::DIVSD },
                    };
                    // Fold nonzero scalar `FConst` directly into a RIP-relative
                    // literal-pool memory operand (scalar SSE2 ops have no
                    // alignment requirement).
                    if let Some((bits, size)) = self.fconst_bits(b).filter(|&(bits, _)| bits != 0) {
                        self.consume(b);
                        let rn = self.reg(a);
                        self.emit(MInst::VAluPool { op: o, rd, rn, bits, size });
                        return Ok(());
                    }
                    if comm && let Some((bits, size)) = self.fconst_bits(a).filter(|&(bits, _)| bits != 0) {
                        self.consume(a);
                        let rn = self.reg(b);
                        self.emit(MInst::VAluPool { op: o, rd, rn, bits, size });
                        return Ok(());
                    }
                    let pairs: &[(Value, Value)] = if comm { &[(a, b), (b, a)] } else { &[(a, b)] };
                    for &(reg_v, mem_v) in pairs {
                        if f.resolve(reg_v) != f.resolve(mem_v)
                            && self.fusable(mem_v, inst).is_some_and(|d| matches!(f.inst(d), InstData::Load { ty: lty, .. } if *lty == ty))
                        {
                            let rn = self.reg(reg_v);
                            let mem = self.mem_operand(mem_v, inst, ty).unwrap();
                            self.emit(MInst::VAluMem { op: o, wide: false, rd, rn, mem });
                            return Ok(());
                        }
                    }
                    let rn = self.reg(a);
                    let rm = self.reg(b);
                    self.emit(MInst::VAlu { op: o, comm, wide: false, rd, rn, rm });
                }
            }
            BinaryOp::Fmin | BinaryOp::Fmax => {
                let max = op == BinaryOp::Fmax;
                let (pa, pb) = (self.fprop(a), self.fprop(b));
                let safe_rhs = |pl: u8, pr: u8| {
                    if max {
                        (pr & F_NON_NAN) != 0 && ((pr & F_NOT_NEG_ZERO) != 0 || (pl & F_NOT_POS_ZERO) != 0)
                    } else {
                        (pr & F_NON_NAN) != 0 && ((pr & F_NOT_POS_ZERO) != 0 || (pl & F_NOT_NEG_ZERO) != 0)
                    }
                };
                let (mut ab, mut ba) = (safe_rhs(pa, pb), safe_rhs(pb, pa));
                // Without an order of the zeros, only a NaN `rhs` is unsafe.
                // An exact form comes first: `compute_fprop` relies on it.
                if !ab && !ba && self.decls.unordered_float_zeros {
                    (ab, ba) = (pb & F_NON_NAN != 0, pa & F_NON_NAN != 0);
                }
                if ab || ba {
                    let (lhs, rhs) = if ab { (a, b) } else { (b, a) };
                    let comm = ab && ba;
                    if ty == Type::F16 {
                        let rn = self.reg(lhs);
                        let rm = self.reg(rhs);
                        let la = self.promote_f16(rn);
                        let lb = self.promote_f16(rm);
                        let t = self.new_float();
                        let o = if max { sse::MAXSS } else { sse::MINSS };
                        self.emit(MInst::VAlu { op: o, comm, wide: false, rd: t, rn: la, rm: lb });
                        self.emit(MInst::F16Cvt { kind: F16CvtKind::SToH, rd, rn: t });
                    } else {
                        let o = match (ty == Type::F32, max) {
                            (true, false) => sse::MINSS,
                            (true, true) => sse::MAXSS,
                            (false, false) => sse::MINSD,
                            (false, true) => sse::MAXSD,
                        };
                        let pairs: &[(Value, Value)] = if comm { &[(lhs, rhs), (rhs, lhs)] } else { &[(lhs, rhs)] };
                        for &(reg_v, mem_v) in pairs {
                            if let Some((bits, size)) = self.fconst_bits(mem_v).filter(|&(bits, _)| bits != 0) {
                                self.consume(mem_v);
                                let rn = self.reg(reg_v);
                                self.emit(MInst::VAluPool { op: o, rd, rn, bits, size });
                                return Ok(());
                            }
                        }
                        for &(reg_v, mem_v) in pairs {
                            if f.resolve(reg_v) != f.resolve(mem_v)
                                && self.fusable(mem_v, inst).is_some_and(|d| matches!(f.inst(d), InstData::Load { ty: lty, .. } if *lty == ty))
                            {
                                let rn = self.reg(reg_v);
                                let mem = self.mem_operand(mem_v, inst, ty).unwrap();
                                self.emit(MInst::VAluMem { op: o, wide: false, rd, rn, mem });
                                return Ok(());
                            }
                        }
                        let rn = self.reg(lhs);
                        let rm = self.reg(rhs);
                        self.emit(MInst::VAlu { op: o, comm, wide: false, rd, rn, rm });
                    }
                } else {
                    let rn = self.reg(a);
                    let rm = self.reg(b);
                    self.binary_rrr(op, ty, rd, rn, rm)?;
                }
            }
            BinaryOp::Sdiv | BinaryOp::Udiv | BinaryOp::Srem | BinaryOp::Urem => {
                let signed = matches!(op, BinaryOp::Sdiv | BinaryOp::Srem);
                let is_div = matches!(op, BinaryOp::Sdiv | BinaryOp::Udiv);
                let partner_op = match op {
                    BinaryOp::Sdiv => BinaryOp::Srem,
                    BinaryOp::Srem => BinaryOp::Sdiv,
                    BinaryOp::Udiv => BinaryOp::Urem,
                    BinaryOp::Urem => BinaryOp::Udiv,
                    _ => unreachable!(),
                };
                // Fuse an adjacent same-operand div/rem pair in the same block
                // into one hardware `div`/`idiv` (quotient in RAX, rem in RDX).
                let mut partner: Option<Inst> = None;
                let preceding = &f.block_insts(Block(self.cur_block))[..self.cur_pos];
                let (ra, rb) = (f.resolve(a), f.resolve(b));
                for &pi in preceding.iter().rev() {
                    if self.c.fused[pi.index()] {
                        continue;
                    }
                    let d = f.inst(pi);
                    if let InstData::Binary { op: pop, args: [pa, pb] } = *d
                        && pop == partner_op
                        && f.resolve(pa) == ra
                        && f.resolve(pb) == rb
                    {
                        partner = Some(pi);
                        break;
                    }
                    if !d.is_pure() {
                        break;
                    }
                }
                let partner_rd = partner.and_then(|pi| {
                    let pr = f.first_result(pi);
                    if self.c.uses[pr.index()] == 0 {
                        return None;
                    }
                    // Ensure `pr` is not read between `pi` and `inst`, since we
                    // emit the fused division at `inst`.
                    let ppos = preceding.iter().position(|&x| x == pi)?;
                    let mut used_between = false;
                    for &mid in &preceding[ppos + 1..] {
                        if self.c.fused[mid.index()] {
                            continue;
                        }
                        f.for_each_arg(mid, |v| used_between |= f.resolve(v) == pr);
                        if used_between {
                            return None;
                        }
                    }
                    self.c.fused[pi.index()] = true;
                    self.consume(a);
                    self.consume(b);
                    Some(self.vreg(pr))
                });
                let rn = self.reg(a);
                let rm = self.reg(b);
                let ext = |me: &mut Self, r: Reg| -> Reg {
                    if bits >= 32 {
                        return r;
                    }
                    let t = me.new_int();
                    me.emit(MInst::Ext { signed, from: nat_sz(ty), to: Sz::L, rd: t, rn: r });
                    t
                };
                let (x, y) = (ext(self, rn), ext(self, rm));
                self.emit(MInst::Mov { rd: rr(RAX), rm: x });
                if signed {
                    self.emit(MInst::Cqo { sz });
                } else {
                    self.emit(MInst::MovImm { sz: Sz::L, rd: rr(RDX), value: 0 });
                }
                self.emit(MInst::Div { signed, sz, rm: y });
                let (res, other) = if is_div { (RAX, RDX) } else { (RDX, RAX) };
                self.emit(MInst::Mov { rd, rm: rr(res) });
                if let Some(prd) = partner_rd {
                    self.emit(MInst::Mov { rd: prd, rm: rr(other) });
                }
            }
            _ => {
                let rn = self.reg(a);
                let rm = self.reg(b);
                self.binary_rrr(op, ty, rd, rn, rm)?;
            }
        }
        Ok(())
    }

    /// Compute the full unsigned product without tying up RAX and RDX.
    /// The low 64 bits of signed and unsigned multiplication agree, but
    /// imul sign-extends imm32, so larger constants need a 32-bit move.
    fn umulhi32_const(&mut self, a: Value, b: Value, rd: Reg, shift: u8) -> bool {
        for (x, y) in [(a, b), (b, a)] {
            let Some(k) = self.iconst(y) else { continue };
            let rn = self.ext64(x, false);
            let product = self.new_int();
            self.consume(y);
            if let Ok(imm) = i32::try_from(k) {
                self.emit(MInst::AluImm { op: AluOp::Imul, sz: Sz::Q, flags: false, rd: product, rn, imm });
            } else {
                let rm = self.load_const(Sz::L, k);
                self.emit(MInst::Alu { op: AluOp::Imul, sz: Sz::Q, flags: false, rd: product, rn, rm });
            }
            self.emit(MInst::ShiftImm { op: ShOp::Shr, sz: Sz::Q, rd, rn: product, amt: 32 + shift });
            return true;
        }
        false
    }

    /// Both words of a product from one `mul`/`imul`: this multiply and one
    /// of the same two operands just before it in the block, one the low
    /// word (`imul`) and the other the high word (`umulhi`/`smulhi`), as
    /// i128 legalization leaves them. The one-operand form writes the low
    /// word to RAX and the high word to RDX, and the low word is the same
    /// signed or unsigned.
    fn mul_both_words(&mut self, op: BinaryOp, a: Value, b: Value, rd: Reg) -> bool {
        let Some((pi, pop)) = self.mul_partner(op, a, b) else { return false };
        let low = op == BinaryOp::Imul;
        let pr = self.f.first_result(pi);
        let prd = self.vreg(pr);
        self.c.fused[pi.index()] = true;
        self.consume(a);
        self.consume(b);
        let high_op = if low { pop } else { op };
        let (lo, hi) = if low { (rd, prd) } else { (prd, rd) };
        let rn = self.reg(a);
        let rm = self.reg(b);
        self.emit(MInst::Mov { rd: rr(RAX), rm: rn });
        self.emit(MInst::Mul1 { signed: high_op == BinaryOp::Smulhi, sz: op_sz(self.ty(a)), rm });
        self.emit(MInst::Mov { rd: lo, rm: rr(RAX) });
        self.emit(MInst::Mov { rd: hi, rm: rr(RDX) });
        true
    }

    fn mul_partner(&self, op: BinaryOp, a: Value, b: Value) -> Option<(Inst, BinaryOp)> {
        /// Instructions before this one that are searched for its partner.
        const WINDOW: usize = 8;
        let f = self.f;
        let preceding = &f.block_insts(Block(self.cur_block))[..self.cur_pos];
        let (ra, rb) = (f.resolve(a), f.resolve(b));
        let low = op == BinaryOp::Imul;
        let mut found = None;
        for (at, &pi) in preceding.iter().enumerate().rev().take(WINDOW) {
            let d = f.inst(pi);
            if !d.is_pure() {
                break;
            }
            if self.c.fused[pi.index()] || self.c.hoist_to[pi.index()] != NONE {
                continue;
            }
            if let InstData::Binary { op: pop, args: [pa, pb] } = *d
                && (if low { matches!(pop, BinaryOp::Smulhi | BinaryOp::Umulhi) } else { pop == BinaryOp::Imul })
                && ((f.resolve(pa), f.resolve(pb)) == (ra, rb) || (f.resolve(pa), f.resolve(pb)) == (rb, ra))
            {
                found = Some((at, pi, pop));
                break;
            }
        }
        let (at, pi, pop) = found?;
        let pr = f.first_result(pi);
        if self.c.uses[pr.index()] == 0 {
            return None;
        }
        // The partner is computed here, at this multiply: nothing in between may
        // read it, fused instructions included. When this multiply is sunk into
        // a jump (`cur_pos` is the jump), the jump arguments sunk ahead of it are
        // fused and emitted before it.
        let mut read = false;
        for &mid in &preceding[at + 1..] {
            f.for_each_arg(mid, |v| read |= f.resolve(v) == pr);
        }
        if read {
            return None;
        }
        Some((pi, pop))
    }

    /// Combine complementary constant shifts, or the zero-count-safe
    /// variable carry from i128 legalization, into one SHLD/SHRD.
    fn double_shift(&mut self, user: Inst, rd: Reg, a: Value, b: Value) -> bool {
        let f = self.f;
        let bits = u64::from(self.ty(a).bits());
        for (word, carry) in [(a, b), (b, a)] {
            let (Some(w), Some(c)) = (self.fusable(word, user), self.fusable(carry, user)) else { continue };
            let InstData::Binary { op, args: [x, n] } = *f.inst(w) else { continue };
            let InstData::Binary { op: cross, args: [mut y, m] } = *f.inst(c) else { continue };
            if !matches!((op, cross), (BinaryOp::Ishl, BinaryOp::Ushr) | (BinaryOp::Ushr, BinaryOp::Ishl)) { continue; }
            let amt = if let (Some(k), Some(j)) = (self.iconst(n), self.iconst(m)) {
                if k % bits + j % bits != bits { continue; }
                self.consume(n);
                Some((k % bits) as u8)
            } else {
                // (x << n) | ((y >> 1) >> !n), and its right-shift mirror.
                // At n % bits == 0 the carry is zero, as required by x86.
                let Some(&InstData::Unary { op: UnaryOp::Bnot, arg, .. }) = f.value_inst_data(f.resolve(m)) else { continue };
                if f.resolve(arg) != f.resolve(n) { continue; }
                let Some(first) = self.fusable(y, c) else { continue };
                let InstData::Binary { op: first_op, args: [src, one] } = *f.inst(first) else { continue };
                if first_op != cross || self.iconst(one) != Some(1) { continue; }
                self.fuse(first);
                self.consume(one);
                y = src;
                None
            };
            self.fuse(w);
            self.fuse(c);
            self.consume(m);
            let rn = self.reg(x);
            let rm = self.reg(y);
            if amt.is_none() {
                let count = self.reg(n);
                self.emit(MInst::Mov { rd: rr(RCX), rm: count });
            }
            self.emit(MInst::DoubleShift { left: op == BinaryOp::Ishl, sz: op_sz(self.ty(a)), rd, rn, rm, amt });
            return true;
        }
        false
    }

    /// x86 and the narrow-shift expansion below only observe the low
    /// log2(width) bits. Strip single-use masks and extensions preserving them.
    pub(super) fn shift_count(&mut self, mut count: Value, mut user: Inst, bits: u32) -> Value {
        let needed = u64::from(bits - 1);
        while let Some(d) = self.fusable(count, user) {
            count = match *self.f.inst(d) {
                InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext | UnaryOp::Trunc, arg, .. } => arg,
                InstData::Binary { op: BinaryOp::Band, args: [a, b] } => {
                    let (src, mask) = if self.iconst(a).is_some() { (b, a) } else { (a, b) };
                    if !self.iconst(mask).is_some_and(|k| k & needed == needed) { break; }
                    self.consume(mask);
                    src
                }
                _ => break,
            };
            self.fuse(d);
            user = d;
        }
        count
    }

    /// The legalized high word is (a +/- b) +/- uext(carry), with the
    /// unsigned low-word overflow operation in the same block. Keep CF in
    /// flags from ADD/SUB to ADC/SBB. The low result may still be live.
    fn add_with_carry(&mut self, inst: Inst, op: BinaryOp, a: Value, b: Value, rd: Reg) -> bool {
        let f = self.f;
        let add = op == BinaryOp::Iadd;
        for (base, carry) in [(a, b), (b, a)] {
            if !add && carry != b { break; }
            let Some(ext) = self.fusable(carry, inst) else { continue };
            let InstData::Unary { op: UnaryOp::Uext, arg, .. } = *f.inst(ext) else { continue };
            let flag = f.resolve(arg);
            let ValueDef::Result(low, 1) = f.value_def(flag) else { continue };
            let InstData::Overflow { op: low_op @ (OverflowOp::Uadd | OverflowOp::Usub), args } = *f.inst(low) else { continue };
            if self.c.uses[flag.index()] != 1 || self.c.fused[low.index()] { continue; }
            let high = self.fusable(base, inst).and_then(|i| match *f.inst(i) {
                InstData::Binary { op: high_op, args }
                    if high_op == op
                        && self.deferred_scale_mul(args[0], i).is_none()
                        && self.deferred_scale_mul(args[1], i).is_none() =>
                {
                    Some((i, args))
                }
                _ => None,
            });
            // Sinking the low operation past a use of its value would break
            // SSA. Only the instructions replaced here and constants may lie
            // between it and the new carry reader.
            let preceding = &f.block_insts(Block(self.cur_block))[..self.cur_pos];
            let previous = preceding.iter().rev().find(|&&i| {
                i != ext && high.is_none_or(|(h, _)| h != i) && !matches!(f.inst(i), InstData::Iconst { .. })
            });
            if previous != Some(&low) { continue; }

            self.fuse(ext);
            self.c.fused[low.index()] = true;
            self.c.uses[flag.index()] = 0;
            let (rn, rhs) = if let Some((i, [mut x, mut y])) = high {
                self.fuse(i);
                if add && self.imm(x).is_some() { std::mem::swap(&mut x, &mut y); }
                (self.reg(x), Some(y))
            } else {
                (self.reg(base), None)
            };
            let op = if add { AluOp::Adc } else { AluOp::Sbb };
            let high_imm = |imm| MInst::AluImm { op, sz: Sz::Q, flags: false, rd, rn, imm };
            let reader = if let Some(y) = rhs {
                if let Some(imm) = self.imm(y) {
                    self.consume(y);
                    high_imm(imm)
                } else {
                    MInst::Alu { op, sz: Sz::Q, flags: false, rd, rn, rm: self.reg(y) }
                }
            } else {
                high_imm(0)
            };
            self.emit_overflow(low, low_op, args[0], args[1]);
            self.emit(reader);
            return true;
        }
        false
    }

    /// Fold scalar bit-mask idioms only when their intermediate values are
    /// local single-use pure instructions. BZHI saturates rather than wraps
    /// its count, so retain the IR's modulo-width shift semantics explicitly.
    fn lower_bmi_and(&mut self, inst: Inst, a: Value, b: Value, sz: Sz, rd: Reg) -> bool {
        let f = self.f;
        for (x, y) in [(a, b), (b, a)] {
            let Some(d) = self.fusable(y, inst) else { continue };
            let data = *f.inst(d);
            if self.c.features.bmi1 {
                match data {
                    InstData::Unary { op: UnaryOp::Ineg, arg, .. } if f.resolve(arg) == f.resolve(x) => {
                        self.fuse(d);
                        // Both references to x become the one machine operand.
                        self.consume(x);
                        let rn = self.reg(x);
                        self.emit(MInst::Bit { op: BitOp::Blsi, sz, rd, rn });
                        return true;
                    }
                    InstData::Binary { op: BinaryOp::Isub, args: [arg, k] }
                        if f.resolve(arg) == f.resolve(x) && self.iconst(k) == Some(1) =>
                    {
                        self.fuse(d);
                        self.consume(k);
                        self.consume(x);
                        let rn = self.reg(x);
                        self.emit(MInst::Bit { op: BitOp::Blsr, sz, rd, rn });
                        return true;
                    }
                    InstData::Binary { op: BinaryOp::Iadd, args: [arg, k] }
                        if f.resolve(arg) == f.resolve(x) && self.iconst(k) == Some(self.ty(x).mask()) =>
                    {
                        self.fuse(d);
                        self.consume(k);
                        self.consume(x);
                        let rn = self.reg(x);
                        self.emit(MInst::Bit { op: BitOp::Blsr, sz, rd, rn });
                        return true;
                    }
                    InstData::Unary { op: UnaryOp::Bnot, arg, .. } if self.iconst(x).is_none() => {
                        self.fuse(d);
                        let rn = self.reg(arg);
                        let rm = self.reg(x);
                        self.emit(MInst::Bmi { op: BmiOp::Andn, sz, rd, rn, rm });
                        return true;
                    }
                    _ => {}
                }
            }
            if self.c.features.bmi2
                && let InstData::Binary { op: op @ (BinaryOp::Isub | BinaryOp::Iadd), args: [shift, k] } = data
                && self.iconst(k) == Some(if op == BinaryOp::Isub { 1 } else { self.ty(y).mask() })
                && let Some(ds) = self.fusable(shift, d)
                && let InstData::Binary { op: BinaryOp::Ishl, args: [one, count] } = *f.inst(ds)
                && self.iconst(one) == Some(1)
                && self.iconst(count).is_none()
            {
                self.fuse(d);
                self.fuse(ds);
                self.consume(k);
                self.consume(one);
                let rn = self.reg(x);
                let width = sz.bits();
                let rm = if self.bmi_count_in_range(count, width) {
                    self.reg(count)
                } else {
                    let count = self.shift_count(count, ds, width);
                    let r = self.reg(count);
                    let t = self.new_int();
                    self.emit(MInst::AluImm { op: AluOp::And, sz: Sz::L, flags: false, rd: t, rn: r, imm: width as i32 - 1 });
                    t
                };
                self.emit(MInst::Bmi { op: BmiOp::Bzhi, sz, rd, rn, rm });
                return true;
            }
        }
        false
    }

    /// BZHI uses the low byte of its count, not the low log2(width) bits.
    /// Only a proven in-range value may bypass the explicit width mask.
    fn bmi_count_in_range(&self, mut count: Value, width: u32) -> bool {
        loop {
            match self.f.value_inst_data(self.f.resolve(count)).copied() {
                Some(InstData::Unary { op: UnaryOp::Uext | UnaryOp::NonNull, arg, .. }) => count = arg,
                Some(InstData::Binary { op: BinaryOp::Band, args: [a, b] }) => {
                    return self.iconst(a).or_else(|| self.iconst(b)).is_some_and(|mask| mask < u64::from(width));
                }
                _ => return false,
            }
        }
    }

    /// `rd = rn op k` for a shift/rotate by the constant `k < bits`.
    fn shift_imm(&mut self, op: BinaryOp, ty: Type, rd: Reg, rn: Reg, k: u8) {
        let bits = ty.bits();
        let sz = op_sz(ty);
        if k == 0 {
            self.emit(MInst::Mov { rd, rm: rn });
            return;
        }
        match op {
            BinaryOp::Ishl => self.emit(MInst::ShiftImm { op: ShOp::Shl, sz, rd, rn, amt: k }),
            BinaryOp::Ushr | BinaryOp::Sshr => {
                let signed = op == BinaryOp::Sshr;
                let sop = if signed { ShOp::Sar } else { ShOp::Shr };
                if bits < 32 {
                    let t = self.new_int();
                    self.emit(MInst::Ext { signed, from: nat_sz(ty), to: Sz::L, rd: t, rn });
                    self.emit(MInst::ShiftImm { op: sop, sz: Sz::L, rd, rn: t, amt: k });
                } else {
                    self.emit(MInst::ShiftImm { op: sop, sz, rd, rn, amt: k });
                }
            }
            _ => {
                let sop = if op == BinaryOp::Rotl { ShOp::Rol } else { ShOp::Ror };
                self.emit(MInst::ShiftImm { op: sop, sz: nat_sz(ty), rd, rn, amt: k });
            }
        }
    }

    /// `rd = rn op rm` on registers holding values of type `ty` (upper bits
    /// undefined).
    pub(super) fn binary_rrr(&mut self, op: BinaryOp, ty: Type, rd: Reg, rn: Reg, rm: Reg) -> R<()> {
        let bits = ty.bits();
        let sz = op_sz(ty);
        let nsz = nat_sz(ty);
        // Operands extended to 32 bits when narrower.
        let ext = |me: &mut Self, r: Reg, signed: bool| {
            if bits >= 32 {
                r
            } else {
                let t = me.new_int();
                me.emit(MInst::Ext { signed, from: nsz, to: Sz::L, rd: t, rn: r });
                t
            }
        };
        match op {
            BinaryOp::Sqdmulh | BinaryOp::Sqrdmulh | BinaryOp::Swizzle => {
                return Err(CodegenError::Invalid(format!("{op:?} is a vector-only operation (AArch64 NEON)")));
            }
            BinaryOp::Iadd => self.emit(MInst::Alu { op: AluOp::Add, sz, flags: false, rd, rn, rm }),
            BinaryOp::Isub => self.emit(MInst::Alu { op: AluOp::Sub, sz, flags: false, rd, rn, rm }),
            BinaryOp::Imul => self.emit(MInst::Alu { op: AluOp::Imul, sz, flags: false, rd, rn, rm }),
            BinaryOp::Band => self.emit(MInst::Alu { op: AluOp::And, sz, flags: false, rd, rn, rm }),
            BinaryOp::Bor => self.emit(MInst::Alu { op: AluOp::Or, sz, flags: false, rd, rn, rm }),
            BinaryOp::Bxor => self.emit(MInst::Alu { op: AluOp::Xor, sz, flags: false, rd, rn, rm }),
            BinaryOp::Smulhi | BinaryOp::Umulhi => {
                let signed = op == BinaryOp::Smulhi;
                if bits >= 32 {
                    self.emit(MInst::Mov { rd: rr(RAX), rm: rn });
                    self.emit(MInst::Mul1 { signed, sz, rm });
                    self.emit(MInst::Mov { rd, rm: rr(RDX) });
                } else {
                    let (x, y) = (ext(self, rn, signed), ext(self, rm, signed));
                    let t = self.new_int();
                    self.emit(MInst::Alu { op: AluOp::Imul, sz: Sz::L, flags: false, rd: t, rn: x, rm: y });
                    let sop = if signed { ShOp::Sar } else { ShOp::Shr };
                    self.emit(MInst::ShiftImm { op: sop, sz: Sz::L, rd, rn: t, amt: bits as u8 });
                }
            }
            BinaryOp::Sdiv | BinaryOp::Udiv | BinaryOp::Srem | BinaryOp::Urem => {
                let signed = matches!(op, BinaryOp::Sdiv | BinaryOp::Srem);
                let (x, y) = (ext(self, rn, signed), ext(self, rm, signed));
                self.emit(MInst::Mov { rd: rr(RAX), rm: x });
                if signed {
                    self.emit(MInst::Cqo { sz });
                } else {
                    self.emit(MInst::MovImm { sz: Sz::L, rd: rr(RDX), value: 0 });
                }
                self.emit(MInst::Div { signed, sz, rm: y });
                let res = if matches!(op, BinaryOp::Sdiv | BinaryOp::Udiv) { RAX } else { RDX };
                self.emit(MInst::Mov { rd, rm: rr(res) });
            }
            BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr | BinaryOp::Rotl | BinaryOp::Rotr => {
                let rot = matches!(op, BinaryOp::Rotl | BinaryOp::Rotr);
                let (sop, signed) = match op {
                    BinaryOp::Ishl => (ShOp::Shl, false),
                    BinaryOp::Ushr => (ShOp::Shr, false),
                    BinaryOp::Sshr => (ShOp::Sar, true),
                    BinaryOp::Rotl => (ShOp::Rol, false),
                    _ => (ShOp::Ror, false),
                };
                // The hardware masks the count to 5 (6) bits: enough for
                // 32/64-bit shifts and for rotates of any width.
                let cnt = if bits < 32 && !rot {
                    let t = self.new_int();
                    self.emit(MInst::AluImm { op: AluOp::And, sz: Sz::L, flags: false, rd: t, rn: rm, imm: bits as i32 - 1 });
                    t
                } else {
                    rm
                };
                let x = if matches!(op, BinaryOp::Ushr | BinaryOp::Sshr) { ext(self, rn, signed) } else { rn };
                if self.c.features.bmi2 && !rot {
                    let op = match sop {
                        ShOp::Shl => BmiOp::Shlx,
                        ShOp::Shr => BmiOp::Shrx,
                        ShOp::Sar => BmiOp::Sarx,
                        _ => unreachable!(),
                    };
                    self.emit(MInst::Bmi { op, sz, rd, rn: x, rm: cnt });
                } else {
                    self.emit(MInst::Mov { rd: rr(RCX), rm: cnt });
                    self.emit(MInst::Shift { op: sop, sz: if rot { nsz } else { sz }, rd, rn: x });
                }
            }
            BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax => {
                let cc = match op {
                    BinaryOp::Smin => Cc::L,
                    BinaryOp::Smax => Cc::G,
                    BinaryOp::Umin => Cc::B,
                    _ => Cc::A,
                };
                self.emit(MInst::Cmp { sz: nsz, rn, rm });
                self.emit(MInst::Cmov { sz, cc, rd, rn, rm });
            }
            BinaryOp::Fadd | BinaryOp::Fsub | BinaryOp::Fmul | BinaryOp::Fdiv => {
                let comm = matches!(op, BinaryOp::Fadd | BinaryOp::Fmul) && self.decls.commute_float_nans;
                if ty == Type::F16 {
                    let a = self.promote_f16(rn);
                    let b = self.promote_f16(rm);
                    let t = self.new_float();
                    let o = match op {
                        BinaryOp::Fadd => sse::ADDSS,
                        BinaryOp::Fsub => sse::SUBSS,
                        BinaryOp::Fmul => sse::MULSS,
                        _ => sse::DIVSS,
                    };
                    self.emit(MInst::VAlu { op: o, comm, wide: false, rd: t, rn: a, rm: b });
                    self.emit(MInst::F16Cvt { kind: F16CvtKind::SToH, rd, rn: t });
                } else {
                    let s = ty == Type::F32;
                    let o = match op {
                        BinaryOp::Fadd => if s { sse::ADDSS } else { sse::ADDSD },
                        BinaryOp::Fsub => if s { sse::SUBSS } else { sse::SUBSD },
                        BinaryOp::Fmul => if s { sse::MULSS } else { sse::MULSD },
                        _ => if s { sse::DIVSS } else { sse::DIVSD },
                    };
                    self.emit(MInst::VAlu { op: o, comm, wide: false, rd, rn, rm });
                }
            }
            BinaryOp::Fmin | BinaryOp::Fmax => {
                if ty == Type::F16 {
                    let a = self.promote_f16(rn);
                    let b = self.promote_f16(rm);
                    let t = self.new_float();
                    self.emit(MInst::FMinMax { max: op == BinaryOp::Fmax, any_zero: self.decls.unordered_float_zeros, sz: FSz::S, rd: t, rn: a, rm: b });
                    self.emit(MInst::F16Cvt { kind: F16CvtKind::SToH, rd, rn: t });
                } else {
                    self.emit(MInst::FMinMax { max: op == BinaryOp::Fmax, any_zero: self.decls.unordered_float_zeros, sz: fsz(ty), rd, rn, rm });
                }
            }
            BinaryOp::Fcopysign => self.emit(MInst::FCopysign { sz: fsz(ty), rd, rn, rm }),
        }
        Ok(())
    }

    /// Emits an overflow op; defines its value result (if used) and returns
    /// the condition that is true on overflow. The flags are valid right
    /// after the returned instruction sequence.
    pub(super) fn emit_overflow(&mut self, inst: Inst, op: OverflowOp, a: Value, b: Value) -> Cc {
        let f = self.f;
        let val = f.result(inst, 0);
        let ty = self.ty(a);
        let bits = ty.bits();
        let val_used = self.c.uses[val.index()] > 0;
        let vd = if val_used { self.vreg(val) } else { self.new_int() };
        match op {
            OverflowOp::Uadd | OverflowOp::Sadd | OverflowOp::Usub | OverflowOp::Ssub => {
                // Native-width add/sub: the flags are exact for every width.
                let sz = nat_sz(ty);
                let add = matches!(op, OverflowOp::Uadd | OverflowOp::Sadd);
                let aop = if add { AluOp::Add } else { AluOp::Sub };
                let (mut a, mut b) = (a, b);
                if add && self.iconst(a).is_some() && self.iconst(b).is_none() {
                    std::mem::swap(&mut a, &mut b);
                }
                let rn = self.reg(a);
                if let Some(imm) = self.imm(b) {
                    self.consume(b);
                    self.emit(MInst::AluImm { op: aop, sz, flags: true, rd: vd, rn, imm });
                } else {
                    let rm = self.reg(b);
                    self.emit(MInst::Alu { op: aop, sz, flags: true, rd: vd, rn, rm });
                }
                match op {
                    OverflowOp::Uadd | OverflowOp::Usub => Cc::B,
                    _ => Cc::O,
                }
            }
            OverflowOp::Smul if bits >= 32 => {
                let rn = self.reg(a);
                let rm = self.reg(b);
                self.emit(MInst::Alu { op: AluOp::Imul, sz: op_sz(ty), flags: true, rd: vd, rn, rm });
                Cc::O
            }
            OverflowOp::Umul if bits >= 32 => {
                let rn = self.reg(a);
                let rm = self.reg(b);
                self.emit(MInst::Mov { rd: rr(RAX), rm: rn });
                self.emit(MInst::Mul1 { signed: false, sz: op_sz(ty), rm });
                self.emit(MInst::Mov { rd: vd, rm: rr(RAX) });
                Cc::O
            }
            _ => {
                // 8/16-bit multiply: exact in 32 bits.
                let signed = op == OverflowOp::Smul;
                let rn = self.ext32(a, signed);
                let rm = self.ext32(b, signed);
                self.emit(MInst::Alu { op: AluOp::Imul, sz: Sz::L, flags: false, rd: vd, rn, rm });
                if signed {
                    let t = self.new_int();
                    self.emit(MInst::Ext { signed: true, from: nat_sz(ty), to: Sz::L, rd: t, rn: vd });
                    self.emit(MInst::Cmp { sz: Sz::L, rn: t, rm: vd });
                } else {
                    self.emit(MInst::TestImm { sz: Sz::L, rn: vd, imm: !(ty.mask() as u32) as i32 });
                }
                Cc::Ne
            }
        }
    }

    // ------------------------------------------------------------ select

    /// A lexicographic unsigned comparison needs only the borrow from
    /// comparing the low fields. Subtracting the high fields with that
    /// borrow sets CF iff x < y or (x == y and low_x < low_y).
    fn lexicographic_cmp(&mut self, inst: Inst, cond: Value, a: Value, b: Value, rd: Reg) -> Option<()> {
        let f = self.f;
        let test = self.fusable(cond, inst)?;
        let InstData::Icmp { cc, args: [x, y] } = *f.inst(test) else { return None };
        let (high, low) = match cc {
            IntCC::Eq => (b, a),
            IntCC::Ne => (a, b),
            _ => return None,
        };
        let hi = self.fusable(high, inst)?;
        let lo = self.fusable(low, inst)?;
        let InstData::Icmp { cc: hc, args: [mut p, mut q] } = *f.inst(hi) else { return None };
        let InstData::Icmp { cc: lc, args: [u, v] } = *f.inst(lo) else { return None };
        let same = |a, b| f.resolve(a) == f.resolve(b);
        if !matches!(self.ty(p), Type::I32 | Type::I64) || self.ty(u).bits() > 64
            || !(same(x, p) && same(y, q) || same(x, q) && same(y, p))
        {
            return None;
        }
        // The high comparison runs only on inequality. The low one
        // determines strictness. Implement <= as the inverse of >.
        match hc {
            IntCC::Ult | IntCC::Ule => {}
            IntCC::Ugt | IntCC::Uge => std::mem::swap(&mut p, &mut q),
            _ => return None,
        }
        let (lhs, rhs, cc) = match lc {
            IntCC::Ult => (u, v, Cc::B),
            IntCC::Ugt => (v, u, Cc::B),
            IntCC::Uge => (u, v, Cc::Ae),
            IntCC::Ule => (v, u, Cc::Ae),
            _ => return None,
        };
        if cc == Cc::Ae {
            std::mem::swap(&mut p, &mut q);
        }
        self.fuse(test);
        self.fuse(hi);
        self.fuse(lo);
        self.consume(x);
        self.consume(y);
        let (rn, rm) = (self.reg(p), self.reg(q));
        let (left, right) = (self.reg(lhs), self.reg(rhs));
        let tmp = self.new_int();
        self.emit(MInst::Cmp { sz: nat_sz(self.ty(u)), rn: left, rm: right });
        self.emit(MInst::Alu { op: AluOp::Sbb, sz: nat_sz(self.ty(p)), flags: true, rd: tmp, rn, rm });
        self.emit(MInst::Setcc { cc, rd });
        Some(())
    }

    fn lower_select(&mut self, inst: Inst, cond: Value, a: Value, b: Value) -> R<()> {
        let f = self.f;
        let ty = self.ty(a);
        if ty.is_vector() {
            return unsupported(format!("select on {ty}"));
        }
        let rd = self.vreg(f.first_result(inst));
        if f.resolve(a) == f.resolve(b) {
            self.consume(cond);
            self.consume(b);
            let rn = self.reg(a);
            self.emit(copy_inst(ty, rd, rn));
            return Ok(());
        }
        if ty.is_float() {
            if let Some((max, x, y)) = select_min_max(f, cond, a, b) {
                self.lower_select_min_max(inst, ty, rd, max, x, y);
                return Ok(());
            }
            if let Some((lhs, rhs, imm, val, _z)) = select_fcmp_zero(f, cond, a, b) {
                let rlhs = self.reg(lhs);
                let rrhs = self.reg(rhs);
                let rval = self.reg(val);
                let mask = self.new_vec();
                let cmp = if ty == Type::F32 { sse::CMPSS } else { sse::CMPSD };
                self.emit(MInst::VAluImm { op: cmp, wide: false, rd: mask, rn: rlhs, rm: rrhs, imm });
                self.emit(MInst::VAlu { op: sse::ANDPS, comm: true, wide: false, rd, rn: mask, rm: rval });
                return Ok(());
            }
            let rn = self.reg(a);
            let rm = self.reg(b);
            let cc = self.lower_cond(cond, inst);
            self.emit(MInst::FCmov { cc, rd, rn, rm });
            return Ok(());
        }
        if ty == Type::I8 && self.lexicographic_cmp(inst, cond, a, b, rd).is_some() {
            return Ok(());
        }
        match (self.iconst(a), self.iconst(b)) {
            (Some(1), Some(0)) | (Some(0), Some(1)) => {
                let one_first = self.iconst(a) == Some(1);
                self.consume(a);
                self.consume(b);
                let cc = self.lower_cond(cond, inst);
                self.emit(MInst::Setcc { cc: if one_first { cc } else { cc.invert() }, rd });
            }
            _ => {
                let (rn, rm) = match self.zero_arm_source(cond, a, b, ty) {
                    // The zero arm is the tested value itself, which is zero
                    // when that arm is taken: no zero register.
                    Some((x, true)) => {
                        self.consume(a);
                        (self.reg(x), self.reg(b))
                    }
                    Some((x, false)) => {
                        self.consume(b);
                        (self.reg(a), self.reg(x))
                    }
                    None => (self.reg(a), self.reg(b)),
                };
                let cc = self.lower_cond(cond, inst);
                self.emit(MInst::Cmov { sz: op_sz(ty), cc, rd, rn, rm });
            }
        }
        Ok(())
    }

    /// `rd = x min y` (`max`: `x max y`) with SSE semantics, from a select
    /// [`select_min_max`] recognized: `x < y ? x : y` (`x > y ? x : y`).
    /// The operands swap only when that cannot change the result: neither
    /// is a NaN, and one is not a zero.
    fn lower_select_min_max(&mut self, inst: Inst, ty: Type, rd: Reg, max: bool, x: Value, y: Value) {
        let f = self.f;
        let o = match (ty == Type::F32, max) {
            (true, false) => sse::MINSS,
            (true, true) => sse::MAXSS,
            (false, false) => sse::MINSD,
            (false, true) => sse::MAXSD,
        };
        let nonzero = |p: u8| p & (F_NOT_POS_ZERO | F_NOT_NEG_ZERO) == F_NOT_POS_ZERO | F_NOT_NEG_ZERO;
        let (px, py) = (self.fprop(x), self.fprop(y));
        let comm = px & py & F_NON_NAN != 0 && (nonzero(px) || nonzero(py));
        let pairs: &[(Value, Value)] = if comm { &[(x, y), (y, x)] } else { &[(x, y)] };
        for &(reg_v, mem_v) in pairs {
            if let Some((bits, size)) = self.fconst_bits(mem_v).filter(|&(bits, _)| bits != 0) {
                self.consume(mem_v);
                let rn = self.reg(reg_v);
                self.emit(MInst::VAluPool { op: o, rd, rn, bits, size });
                return;
            }
        }
        for &(reg_v, mem_v) in pairs {
            if self.fusable(mem_v, inst).is_some_and(|d| matches!(f.inst(d), InstData::Load { ty: lty, .. } if *lty == ty)) {
                let rn = self.reg(reg_v);
                let mem = self.mem_operand(mem_v, inst, ty).unwrap();
                self.emit(MInst::VAluMem { op: o, wide: false, rd, rn, mem });
                return;
            }
        }
        let rn = self.reg(x);
        let rm = self.reg(y);
        self.emit(MInst::VAlu { op: o, comm, wide: false, rd, rn, rm });
    }

    /// `select x, a, 0`, `select (x != 0), a, 0` or `select (x == 0), 0, b`:
    /// the zero arm is taken exactly when `x` is zero, so `x`'s register can
    /// stand for the constant (as LLVM selects `cmove r, x`), when its low
    /// `ty` bits are then zero: `x` at least as wide as `ty`, or known
    /// zero-extended. Returns `x` and whether the zero arm is `a`. The use
    /// of `x` is counted, so the condition does not fold `x` into a memory
    /// or flag operand.
    fn zero_arm_source(&mut self, cond: Value, a: Value, b: Value, ty: Type) -> Option<(Value, bool)> {
        let f = self.f;
        let cv = f.resolve(cond);
        let (x, zero_first) = match f.value_inst_data(cv) {
            Some(&InstData::Icmp { cc: cc @ (IntCC::Eq | IntCC::Ne), args }) => {
                let x = match (self.iconst(args[0]), self.iconst(args[1])) {
                    (_, Some(0)) => args[0],
                    (Some(0), _) => args[1],
                    _ => return None,
                };
                (f.resolve(x), cc == IntCC::Eq)
            }
            // Conditions the flags come from without the value itself.
            Some(
                InstData::Icmp { .. }
                | InstData::Fcmp { .. }
                | InstData::Overflow { .. }
                | InstData::VReduce { .. }
                | InstData::Binary { op: BinaryOp::Band | BinaryOp::Bor, .. },
            ) => return None,
            _ => (cv, false),
        };
        let (zero, other) = if zero_first { (a, b) } else { (b, a) };
        let xt = self.ty(x);
        if self.iconst(zero) != Some(0)
            || self.iconst(other).is_some()
            || !xt.is_int()
            || !ty.is_int()
            || xt.bits() > 64
            || (xt.bits() < ty.bits() && !self.known_zext(x))
        {
            return None;
        }
        self.c.uses[x.index()] += 1;
        Some((x, zero_first))
    }

    // ------------------------------------------------------------- calls

    /// Lowers a call. `args` are flattened: an `i128` parameter of `sig`
    /// takes two consecutive (lo, hi) values; same for `i128` results.
    fn lower_call(&mut self, inst: Inst, sig: &Signature, target: Result<RelocTarget, Value>, args: &[Value]) -> R<()> {
        if let Ok(RelocTarget::Func(id)) = target
            && let Some((spec, imm)) = crate::lookup_x86_intrinsic(&self.decls.func(id).name)
            && self.lower_x86_intrinsic(inst, sig, spec, imm, args)?
        {
            return Ok(());
        }
        // A variadic call may omit parameters its signature lists after
        // `...` (the verifier only requires the fixed ones). Classify the
        // parameters the flattened arguments cover, and the leftover
        // arguments as anonymous ones of the types the call passes.
        let Some((nparams, nflat)) = crate::abi::covered_params(sig, args.len()) else {
            return Err(CodegenError::Invalid("call arguments do not match the signature".into()));
        };
        let extra: SmallVec<[Type; 4]> = args[nflat..].iter().map(|&a| self.ty(a)).collect();
        let abi = crate::abi::classify_prefix(sig, nparams, &extra, self.c.win64)?;
        let win64 = crate::abi::uses_win64(sig, self.c.win64);
        let tail = self.c.tail_call == Some(inst);
        self.c.has_calls |= !tail;
        if !tail {
            self.c.outgoing_size = self.c.outgoing_size.max(abi.stack_size);
            self.c.outgoing_align = self.c.outgoing_align.max(abi.stack_align);
        }
        // Expand pair locations: (location, value, param index).
        let mut locs: SmallVec<[(ArgLoc, Value, usize); 12]> = SmallVec::new();
        let mut ai = 0;
        for (k, loc) in abi.args.iter().copied().enumerate() {
            match loc {
                ArgLoc::RegPair(a, b) => {
                    locs.push((ArgLoc::Reg(a), args[ai], k));
                    locs.push((ArgLoc::Reg(b), args[ai + 1], k));
                    ai += 2;
                }
                ArgLoc::RegStack(a, off) => {
                    locs.push((ArgLoc::Reg(a), args[ai], k));
                    locs.push((ArgLoc::Stack(off), args[ai + 1], k));
                    ai += 2;
                }
                ArgLoc::StackPair(off) => {
                    locs.push((ArgLoc::Stack(off), args[ai], k));
                    locs.push((ArgLoc::Stack(off + 8), args[ai + 1], k));
                    ai += 2;
                }
                l => {
                    locs.push((l, args[ai], k));
                    ai += 1;
                }
            }
        }
        if ai != args.len() {
            return Err(CodegenError::Invalid("call arguments do not match the signature".into()));
        }
        let arg_reg = |me: &mut Self, a: Value, k: usize| {
            let ty = me.ty(a);
            let ext = if k < nparams { sig.params[k].ext } else { ArgExt::None };
            if win64
                && k < nparams
                && let Some(ArgPurpose::ByVal { size, align }) = sig.params.get(k).map(|p| p.purpose)
            {
                // The callee reads and may write a private copy, so hand it the
                // address of one. Win64 has no byval stack slot of its own: the
                // pointer travels in the argument position like any pointer, and
                // the Microsoft x64 ABI requires the caller-allocated temporary
                // to be 16-byte aligned.
                let slot = me.scratch_slot(size, align.max(16));
                let dst = me.new_int();
                me.emit(MInst::Lea { sz: Sz::Q, rd: dst, mem: AMode::Slot { slot, off: 0 } });
                let src = me.reg(a);
                if size <= 64 {
                    me.emit(MInst::MemInline { kind: MemKind::Copy, dst, src, len: size });
                } else {
                    let len = me.load_const(Sz::Q, u64::from(size));
                    me.mem_libcall(LibCall::Memcpy, dst, src, len);
                }
                let ptr = me.new_int();
                me.emit(MInst::Lea { sz: Sz::Q, rd: ptr, mem: AMode::Slot { slot, off: 0 } });
                return ptr;
            }
            if win64 && ty == Type::V128 {
                let slot = me.scratch_slot(16, 16);
                let mem = AMode::Slot { slot, off: 0 };
                let value = me.reg(a);
                me.emit(MInst::Store { op: store_op(ty), rs: value, mem });
                let ptr = me.new_int();
                me.emit(MInst::Lea { sz: Sz::Q, rd: ptr, mem });
                return ptr;
            }
            if win64 && ty == Type::V256 {
                // Win64 frames keep 16-byte stack alignment; allocate 48 bytes
                // and round `(slot + 16) & -32` for a 32-byte-aligned by-ref
                // temporary without realigning the frame.
                let slot = me.scratch_slot(48, 16);
                let base = me.new_int();
                me.emit(MInst::StackAddr { rd: base, slot, off: 16 });
                let ptr = me.new_int();
                me.emit(MInst::AluImm { op: AluOp::And, sz: Sz::Q, flags: false, rd: ptr, rn: base, imm: -32 });
                let value = me.reg(a);
                me.emit(MInst::Store { op: StoreOp::V256, rs: value, mem: AMode::Base { base: ptr, disp: 0 } });
                return ptr;
            }
            if win64 && ty == Type::V512 {
                // The same for a 64-byte-aligned temporary: 112 bytes on
                // 16-byte alignment always hold one, at `(slot + 48) & -64`.
                let slot = me.scratch_slot(112, 16);
                let base = me.new_int();
                me.emit(MInst::StackAddr { rd: base, slot, off: 48 });
                let ptr = me.new_int();
                me.emit(MInst::AluImm { op: AluOp::And, sz: Sz::Q, flags: false, rd: ptr, rn: base, imm: -64 });
                let value = me.reg(a);
                me.emit(MInst::Store { op: StoreOp::V512, rs: value, mem: AMode::Base { base: ptr, disp: 0 } });
                return ptr;
            }
            if ty.is_int() && ty.bits() < 32 && ext != ArgExt::None { me.ext32(a, ext == ArgExt::Sext) } else { me.reg(a) }
        };
        // Stack arguments (8-byte slots; integers are stored whole).
        for &(loc, a, k) in &locs {
            if let ArgLoc::StackValue { off, size } = loc {
                let dst = self.new_int();
                self.emit(MInst::Lea { sz: Sz::Q, rd: dst, mem: AMode::OutArg { off: off as i32 } });
                let src = self.reg(a);
                if size <= 64 {
                    self.emit(MInst::MemInline { kind: MemKind::Copy, dst, src, len: size });
                } else {
                    let len = self.load_const(Sz::Q, u64::from(size));
                    self.mem_libcall(LibCall::Memcpy, dst, src, len);
                }
            } else if let ArgLoc::Stack(off) = loc {
                let ty = self.ty(a);
                let mem = AMode::OutArg { off: off as i32 };
                let ext = if k < nparams { sig.params[k].ext } else { ArgExt::None };
                let is_win64_byval = win64
                    && k < nparams
                    && matches!(sig.params[k].purpose, ArgPurpose::ByVal { .. });
                if ty.is_int()
                    && !is_win64_byval
                    && let Some(c) = self.iconst(a)
                    && (ty.bits() >= 32 || ext != ArgExt::Sext)
                    && c as i64 == c as i64 as i32 as i64
                {
                    self.consume(a);
                    self.emit(MInst::StoreImm { sz: Sz::Q, imm: c as i32, mem });
                    continue;
                }
                let rs = arg_reg(self, a, k);
                let op = if ty.is_int() || (win64 && ty.is_vector()) { StoreOp::Q64 } else { store_op(ty) };
                self.emit(MInst::Store { op, rs, mem });
            }
        }
        // Register arguments: compute values first, then move into place.
        let mut moves: SmallVec<[(Reg, Reg, Type); 8]> = SmallVec::new();
        let mut uses = PRegSet::EMPTY;
        for &(loc, a, k) in &locs {
            let ArgLoc::Reg(p) = loc else { continue };
            let ty = self.ty(a);
            let r = arg_reg(self, a, k);
            if win64 && sig.variadic_from.is_some() && ty.is_float() {
                let bits = self.new_int();
                self.emit(MInst::XmmToGpr { sz: Sz::from_bits(ty.bits()), rd: bits, rn: r });
                let gp = crate::abi::WIN_ARGS[hw(p) as usize];
                moves.push((rr(gp), bits, Type::I64));
                uses.insert(gp);
            }
            let carrier = if win64 && ty.is_vector() { Type::PTR } else { ty };
            moves.push((Reg::preg(p), r, carrier));
            uses.insert(p);
        }
        // A tail call to what a load just read jumps through memory.
        let callee_mem = match target {
            Err(v) if tail => self.loaded_target(v, inst),
            _ => None,
        };
        let callee = match target {
            Err(v) if callee_mem.is_none() => Some(self.reg(v)),
            _ => None,
        };
        for (p, r, ty) in moves {
            self.emit(copy_inst(ty, p, r));
        }
        let mut defs = PRegSet::EMPTY;
        let rets = self.ret_regs(&abi)?;
        for &p in &rets {
            defs.insert(p);
        }
        let keeps_ymm =
            !win64 && locs.iter().any(|&(loc, a, _)| matches!(loc, ArgLoc::Reg(_)) && matches!(self.ty(a), Type::V256 | Type::V512));
        if sig.returns.iter().any(|r| r.ty == Type::V256) {
            self.c.has_v256_call_ret = true;
        }
        if sig.returns.iter().any(|r| r.ty == Type::V512) {
            self.c.has_v512_call_ret = true;
        }
        let got = target.is_ok_and(|t| self.call_via_got(t));
        if tail {
            let info = self.add_info(CallInfo { uses, keeps_ymm, got, ..Default::default() });
            match (target, callee, callee_mem) {
                (Ok(t), ..) => self.emit(MInst::TailCall { target: t, info }),
                (Err(_), _, Some(mem)) => self.emit(MInst::TailCallIndMem { mem, info }),
                (Err(_), Some(rn), None) => self.emit(MInst::TailCallInd { rn, info }),
                _ => unreachable!(),
            }
            return Ok(());
        }
        let vararg_xmm = sig.variadic_from.filter(|_| !win64).map(|_| abi.num_xmm);
        let nounwind = matches!(target, Ok(RelocTarget::Func(id)) if self.decls.func(id).nounwind);
        // On ELF/Mach-O, an unwinding `invoke` passes through the SysV unwinder
        // (libgcc / libunwind), which clobbers SysV-volatile registers (`rsi`,
        // `rdi`, `xmm6..15`) even when the invoked callee itself uses Win64.
        let unwinder_is_sysv = !self.c.win64 && self.c.invoke_call == Some(inst);
        let info = self.add_info(CallInfo {
            uses,
            defs,
            clobbers: call_clobbers(win64 && !unwinder_is_sysv),
            vararg_xmm,
            nounwind,
            keeps_ymm,
            got,
        });
        match (target, callee) {
            (Ok(RelocTarget::Func(id)), _) if self.decls.func(id).name.starts_with(crate::X86_INTRINSIC_PREFIX) => {
                let kind = match crate::lookup_x86_intrinsic(&self.decls.func(id).name) {
                    Some((spec, _)) if spec.kind == crate::X86IntrinsicKind::RawCall => match spec.name {
                        "cpuid" => 0,
                        "xgetbv" => 1,
                        _ => return unsupported("x86 instruction intrinsic"),
                    },
                    _ => return unsupported("x86 instruction intrinsic"),
                };
                self.emit(MInst::RawCall { kind, win64_args: win64, info });
            }
            (Ok(t), _) => self.emit(MInst::Call { target: t, info }),
            (Err(_), Some(rn)) => self.emit(MInst::CallInd { rn, info }),
            _ => unreachable!(),
        }
        if self.c.invoke_call == Some(inst) {
            // The results are picked up on the normal edge.
            self.c.invoke_call = None;
        } else {
            self.emit_call_results(inst, &rets);
        }
        Ok(())
    }

    /// Lowers an inline `__forge_x86_*` pseudo-op resolved via [`crate::X86_INTRINSICS`].
    /// Returns `Ok(false)` when the op must continue through the ABI call path
    /// (e.g. `RawCall` ops like `cpuid`/`xgetbv`).
    fn lower_x86_intrinsic(
        &mut self,
        inst: Inst,
        sig: &Signature,
        spec: &crate::X86IntrinsicSpec,
        imm: Option<u8>,
        args: &[Value],
    ) -> R<bool> {
        use crate::X86IntrinsicKind as K;

        fn check_sig(sig: &Signature, args: &[Value], params: &[Type], ret: Option<Type>, what: &str) -> R<()> {
            if args.len() != params.len()
                || sig.params.len() != params.len()
                || !sig.params.iter().map(|p| p.ty).eq(params.iter().copied())
                || !sig.returns.iter().map(|r| r.ty).eq(ret)
            {
                return unsupported(format!("{what} intrinsic signature"));
            }
            Ok(())
        }
        fn lookup_op(name: &str, table: &[(&str, SseOp)], what: &str) -> R<SseOp> {
            table
                .iter()
                .find_map(|&(k, op)| (k == name).then_some(op))
                .ok_or_else(|| CodegenError::Unsupported(format!("{what} intrinsic {name}")))
        }

        const AVX2_BIN256: &[(&str, SseOp)] = &[
            ("vpaddsb_256", sse::PADDSB), ("vpaddsw_256", sse::PADDSW), ("vpaddusb_256", sse::PADDUSB), ("vpaddusw_256", sse::PADDUSW),
            ("vpsubsb_256", sse::PSUBSB), ("vpsubsw_256", sse::PSUBSW), ("vpsubusb_256", sse::PSUBUSB), ("vpsubusw_256", sse::PSUBUSW),
            ("vpavgb_256", sse::PAVGB), ("vpavgw_256", sse::PAVGW),
            ("vpsignb_256", sse::PSIGNB), ("vpsignw_256", sse::PSIGNW), ("vpsignd_256", sse::PSIGND),
            ("vpmulhw_256", sse::PMULHW), ("vpmulhuw_256", sse::PMULHUW), ("vpmulhrsw_256", sse::PMULHRSW),
            ("vpmuludq_256", sse::PMULUDQ), ("vpmuldq_256", sse::PMULDQ), ("vpmaddwd_256", sse::PMADDWD),
            ("vpmaddubsw_256", sse::PMADDUBSW), ("vpsadbw_256", sse::PSADBW),
            ("vphaddw_256", sse::PHADDW), ("vphaddd_256", sse::PHADDD), ("vphaddsw_256", sse::PHADDSW),
            ("vphsubw_256", sse::PHSUBW), ("vphsubd_256", sse::PHSUBD), ("vphsubsw_256", sse::PHSUBSW),
            ("vpsllvd_256", sse::VPSLLVD), ("vpsllvq_256", sse::VPSLLVQ),
            ("vpsrlvd_256", sse::VPSRLVD), ("vpsrlvq_256", sse::VPSRLVQ), ("vpsravd_256", sse::VPSRAVD),
            ("vpshufb_256", sse::PSHUFB),
            ("vpacksswb_256", sse::PACKSSWB), ("vpackssdw_256", sse::PACKSSDW), ("vpackuswb_256", sse::PACKUSWB), ("vpackusdw_256", sse::PACKUSDW),
            ("vpunpcklbw_256", sse::PUNPCKLBW), ("vpunpcklwd_256", sse::PUNPCKLWD), ("vpunpckldq_256", sse::PUNPCKLDQ), ("vpunpcklqdq_256", sse::PUNPCKLQDQ),
            ("vpunpckhbw_256", sse::PUNPCKHBW), ("vpunpckhwd_256", sse::PUNPCKHWD), ("vpunpckhdq_256", sse::PUNPCKHDQ), ("vpunpckhqdq_256", sse::PUNPCKHQDQ),
            // Hardware `vpermd`/`vpermps` take indices in VEX.vvvv; pseudo-ops use LLVM's `(src, idx)` order.
            ("vpermd_256", sse::VPERMD), ("vpermps_256", sse::VPERMPS),
        ];
        const AVX2_BINIMM256: &[(&str, SseOp)] = &[
            ("vpalignr_256", sse::PALIGNR), ("vpblendw_256", sse::PBLENDW), ("vpblendd_256", sse::VPBLENDD),
            ("vperm2i128_256", sse::VPERM2I128), ("vmpsadbw_256", sse::MPSADBW),
        ];
        const AVX2_SHIFT_CNT256: &[(&str, SseOp)] = &[
            ("vpsllw_256", sse::PSLLW), ("vpslld_256", sse::PSLLD), ("vpsllq_256", sse::PSLLQ),
            ("vpsrlw_256", sse::PSRLW), ("vpsrld_256", sse::PSRLD), ("vpsrlq_256", sse::PSRLQ),
            ("vpsraw_256", sse::PSRAW), ("vpsrad_256", sse::PSRAD),
        ];
        const AVX2_WIDEN: &[(&str, SseOp)] = &[
            ("vpbroadcastb_256", sse::VPBROADCASTB), ("vpbroadcastw_256", sse::VPBROADCASTW),
            ("vpbroadcastd_256", sse::VPBROADCASTD), ("vpbroadcastq_256", sse::VPBROADCASTQ),
            ("vpmovsxbw_256", sse::PMOVSXBW), ("vpmovsxbd_256", sse::PMOVSXBD), ("vpmovsxbq_256", sse::PMOVSXBQ),
            ("vpmovsxwd_256", sse::PMOVSXWD), ("vpmovsxwq_256", sse::PMOVSXWQ), ("vpmovsxdq_256", sse::PMOVSXDQ),
            ("vpmovzxbw_256", sse::PMOVZXBW), ("vpmovzxbd_256", sse::PMOVZXBD), ("vpmovzxbq_256", sse::PMOVZXBQ),
            ("vpmovzxwd_256", sse::PMOVZXWD), ("vpmovzxwq_256", sse::PMOVZXWQ), ("vpmovzxdq_256", sse::PMOVZXDQ),
        ];
        const SSE_BIN: &[(&str, SseOp)] = &[
            ("pmulhw", sse::PMULHW), ("pmulhuw", sse::PMULHUW), ("pmaddubsw", sse::PMADDUBSW),
            ("psignb", sse::PSIGNB), ("psignw", sse::PSIGNW), ("psignd", sse::PSIGND),
            ("pmulhrsw", sse::PMULHRSW), ("packusdw", sse::PACKUSDW), ("pshufb", sse::PSHUFB),
            ("pavgb", sse::PAVGB), ("pavgw", sse::PAVGW), ("pmaddwd", sse::PMADDWD), ("psadbw", sse::PSADBW),
            ("packsswb", sse::PACKSSWB), ("packssdw", sse::PACKSSDW), ("packuswb", sse::PACKUSWB),
            ("minps", sse::MINPS), ("maxps", sse::MAXPS), ("minss", sse::MINSS), ("maxss", sse::MAXSS),
            ("minpd", sse::MINPD), ("maxpd", sse::MAXPD), ("minsd", sse::MINSD), ("maxsd", sse::MAXSD),
            ("psllw", sse::PSLLW), ("pslld", sse::PSLLD), ("psllq", sse::PSLLQ),
            ("psrlw", sse::PSRLW), ("psrld", sse::PSRLD), ("psrlq", sse::PSRLQ),
            ("psraw", sse::PSRAW), ("psrad", sse::PSRAD),
            ("aesenc", sse::AESENC), ("aesenclast", sse::AESENCLAST), ("aesdec", sse::AESDEC), ("aesdeclast", sse::AESDECLAST),
            ("sha1nexte", sse::SHA1NEXTE), ("sha1msg1", sse::SHA1MSG1), ("sha1msg2", sse::SHA1MSG2),
            ("sha256msg1", sse::SHA256MSG1), ("sha256msg2", sse::SHA256MSG2),
        ];
        const SSE_BINIMM: &[(&str, SseOp)] = &[
            ("pclmulqdq", sse::PCLMULQDQ), ("sha1rnds4", sse::SHA1RNDS4),
            ("roundss", sse::ROUNDSS), ("roundsd", sse::ROUNDSD), ("insertps", sse::INSERTPS),
            ("dpps", sse::DPPS), ("dppd", sse::DPPD), ("mpsadbw", sse::MPSADBW),
            ("cmpps", sse::CMPPS), ("cmpss", sse::CMPSS), ("cmppd", sse::CMPPD), ("cmpsd", sse::CMPSD),
        ];
        const AVX_FLT_BIN256: &[(&str, SseOp)] = &[
            ("minps_256", sse::MINPS), ("maxps_256", sse::MAXPS), ("minpd_256", sse::MINPD), ("maxpd_256", sse::MAXPD),
            ("haddps_256", sse::HADDPS), ("haddpd_256", sse::HADDPD), ("hsubps_256", sse::HSUBPS), ("hsubpd_256", sse::HSUBPD),
            ("addsubps_256", sse::ADDSUBPS), ("addsubpd_256", sse::ADDSUBPD),
            ("unpcklps_256", sse::UNPCKLPS), ("unpckhps_256", sse::UNPCKHPS), ("unpcklpd_256", sse::UNPCKLPD), ("unpckhpd_256", sse::UNPCKHPD),
            ("permilvar_ps_256", sse::PERMILPS_VAR), ("permilvar_pd_256", sse::PERMILPD_VAR),
        ];
        const AVX_FLT_BINIMM256: &[(&str, SseOp)] = &[
            ("cmpps_256", sse::CMPPS), ("cmppd_256", sse::CMPPD), ("dpps_256", sse::DPPS),
            ("blendps_256", sse::BLENDPS), ("blendpd_256", sse::BLENDPD),
            ("shufps_256", sse::SHUFPS), ("shufpd_256", sse::SHUFPD), ("perm2f128_256", sse::PERM2F128),
        ];
        const AVX_FLT_UN256: &[(&str, SseOp)] = &[
            ("rcpps_256", sse::RCPPS), ("rsqrtps_256", sse::RSQRTPS),
            ("movsldup_256", sse::MOVSLDUP), ("movshdup_256", sse::MOVSHDUP), ("movddup_256", sse::MOVDDUP),
            ("cvtdq2ps_256", sse::CVTDQ2PS), ("cvtps2dq_256", sse::CVTPS2DQ), ("cvttps2dq_256", sse::CVTTPS2DQ),
        ];
        const AVX2_BIN128: &[(&str, SseOp)] = &[
            ("vpsllvd_128", sse::VPSLLVD), ("vpsllvq_128", sse::VPSLLVQ),
            ("vpsrlvd_128", sse::VPSRLVD), ("vpsrlvq_128", sse::VPSRLVQ), ("vpsravd_128", sse::VPSRAVD),
        ];
        const AVX2_UN256: &[(&str, SseOp)] = &[
            ("vpabsb_256", sse::PABSB), ("vpabsw_256", sse::PABSW), ("vpabsd_256", sse::PABSD),
        ];
        const AVX2_UNIMM256: &[(&str, SseOp)] = &[
            ("vpshufd_256", sse::PSHUFD), ("vpshufhw_256", sse::PSHUFHW),
            ("vpshuflw_256", sse::PSHUFLW), ("vpermq_256", sse::VPERMQ),
        ];
        const AVX_FLT_UNIMM256: &[(&str, SseOp)] = &[
            ("roundps_256", sse::ROUNDPS), ("roundpd_256", sse::ROUNDPD),
            ("permilps_256", sse::PERMILPS_IMM), ("permilpd_256", sse::PERMILPD_IMM),
        ];
        const AVX_FLT_BINIMM128: &[(&str, SseOp)] = &[
            ("vcmpps_128", sse::CMPPS), ("vcmppd_128", sse::CMPPD), ("vcmpss", sse::CMPSS), ("vcmpsd", sse::CMPSD),
        ];
        const SSE_CONVERT: &[(&str, SseOp)] = &[
            ("cvtps2dq", sse::CVTPS2DQ), ("cvttps2dq", sse::CVTTPS2DQ),
            ("cvtpd2dq", sse::CVTPD2DQ), ("cvttpd2dq", sse::CVTTPD2DQ),
        ];
        const SSE_UN: &[(&str, SseOp)] = &[("aesimc", sse::AESIMC), ("phminposuw", sse::PHMINPOSUW)];
        const SSE_UNIMM: &[(&str, SseOp)] = &[
            ("aeskeygenassist", sse::AESKEYGENASSIST), ("roundps", sse::ROUNDPS), ("roundpd", sse::ROUNDPD),
        ];
        const AVX_FLT_BIN128: &[(&str, SseOp)] = &[
            ("permilvar_ps_128", sse::PERMILPS_VAR), ("permilvar_pd_128", sse::PERMILPD_VAR),
        ];
        const AVX_FLT_UNIMM128: &[(&str, SseOp)] = &[
            ("permilps_128", sse::PERMILPS_IMM), ("permilpd_128", sse::PERMILPD_IMM),
        ];

        let req_feat = |ok: bool, feat: &str| -> R<()> {
            if !ok {
                return unsupported(format!("intrinsic `{}` requires the `{feat}` target feature", spec.name));
            }
            Ok(())
        };

        match spec.kind {
            K::RawCall => return Ok(false),
            K::AvxVnni => {
                req_feat(self.c.features.avxvnni, "avxvnni")?;
                let wide = spec.name.ends_with("_256");
                let ty = if wide { Type::V256 } else { Type::V128 };
                check_sig(sig, args, &[ty, ty, ty], Some(ty), "AVX-VNNI dot product")?;
                let rd = self.vreg(self.f.first_result(inst));
                let (acc, rn, rm) = (self.overwritten_reg(args[0]), self.reg(args[1]), self.reg(args[2]));
                self.emit(MInst::Vpdpbusd { wide, rd, acc, rn, rm });
            }
            K::Avx2Binary256 | K::Avx2Binary128 | K::AvxFloatBinary256 | K::AvxFloatBinary128 | K::SseBinary => {
                let (wide, table, what) = match spec.kind {
                    K::Avx2Binary256 => { req_feat(self.c.avx2, "avx2")?; (true, AVX2_BIN256, "AVX2 256-bit binary") }
                    K::Avx2Binary128 => { req_feat(self.c.avx2, "avx2")?; (false, AVX2_BIN128, "AVX2 128-bit binary") }
                    K::AvxFloatBinary256 => { req_feat(self.c.avx, "avx")?; (true, AVX_FLT_BIN256, "AVX 256-bit float binary") }
                    K::AvxFloatBinary128 => { req_feat(self.c.avx, "avx")?; (false, AVX_FLT_BIN128, "AVX 128-bit float binary") }
                    _ => (false, SSE_BIN, "SSE binary"),
                };
                let ty = if wide { Type::V256 } else { Type::V128 };
                check_sig(sig, args, &[ty, ty], Some(ty), what)?;
                let op = lookup_op(spec.name, table, what)?;
                let rd = self.vreg(self.f.first_result(inst));
                if op == sse::PSHUFB {
                    let folded = if wide {
                        self.try_lower_const_vpshufb_256(args[0], args[1], rd)
                    } else {
                        self.try_lower_const_pshufb_128(args[0], args[1], rd)
                    };
                    if folded {
                        return Ok(true);
                    }
                }
                if wide && op == sse::VPERMD {
                    if let Some(imm) = self.vpermd_to_vpermq_imm(args[1]) {
                        self.consume(args[1]);
                        let rn = self.reg(args[0]);
                        self.emit(MInst::VUnImm { op: sse::VPERMQ, wide: true, rd, rn, imm });
                        return Ok(true);
                    }
                    if let Some(src) = self.vpermd_low_half_source(args[0], args[1], inst) {
                        let idx = self.reg(args[1]);
                        self.emit(MInst::VAlu { op, comm: false, wide: true, rd, rn: idx, rm: src });
                        return Ok(true);
                    }
                }
                let swap = matches!(op, sse::VPERMD | sse::VPERMPS);
                let (a, b) = (self.reg(args[0]), self.reg(args[1]));
                let (rn, rm) = if swap { (b, a) } else { (a, b) };
                self.emit(MInst::VAlu { op, comm: false, wide, rd, rn, rm });
            }
            K::Avx2BinaryImm256 => {
                req_feat(self.c.avx2, "avx2")?;
                check_sig(sig, args, &[Type::V256, Type::V256], Some(Type::V256), "AVX2 256-bit binary immediate")?;
                let imm = imm.unwrap();
                let op = lookup_op(spec.name, AVX2_BINIMM256, "AVX2 256-bit binary immediate")?;
                let rd = self.vreg(self.f.first_result(inst));
                if op == sse::PALIGNR && self.try_lower_vpalignr_256_edge(args[0], args[1], imm, rd) {
                    return Ok(true);
                }
                if let Some(sel) = palignr_self_dword_rotation(op, imm)
                    && self.f.resolve(args[0]) == self.f.resolve(args[1])
                {
                    self.consume(args[1]);
                    let rn = self.reg(args[0]);
                    self.emit(MInst::VUnImm { op: sse::PSHUFD, wide: true, rd, rn, imm: sel });
                    return Ok(true);
                }
                let zero = |v: Value| self.zero_vector(v) == Some(Type::V256);
                let with_zero = match (op == sse::VPBLENDD, zero(args[0]), zero(args[1])) {
                    (true, true, _) => Some((args[0], args[1], true)),
                    (true, false, true) => Some((args[1], args[0], false)),
                    _ => None,
                };
                if let Some((z, x, zero_first)) = with_zero {
                    self.consume(z);
                    let rn = self.reg(x);
                    let idx = self.const256_idx(blend_zero_mask(imm, zero_first));
                    self.emit(MInst::VexAluPool256 { op: sse::PAND, rd, rn, idx });
                    return Ok(true);
                }
                let (rn, rm) = (self.reg(args[0]), self.reg(args[1]));
                self.emit(MInst::VAluImm { op, wide: true, rd, rn, rm, imm });
            }
            K::Vpclmulqdq256 => {
                req_feat(self.c.vpclmulqdq, "vpclmulqdq")?;
                check_sig(sig, args, &[Type::V256, Type::V256], Some(Type::V256), "VPCLMULQDQ 256-bit")?;
                let rd = self.vreg(self.f.first_result(inst));
                let (rn, rm) = (self.reg(args[0]), self.reg(args[1]));
                self.emit(MInst::VAluImm { op: sse::PCLMULQDQ, wide: true, rd, rn, rm, imm: imm.unwrap() & 0x11 });
            }
            K::Avx2ShiftCount256 => {
                req_feat(self.c.avx2, "avx2")?;
                check_sig(sig, args, &[Type::V256, Type::V128], Some(Type::V256), "AVX2 256-bit shift-count")?;
                let op = lookup_op(spec.name, AVX2_SHIFT_CNT256, "AVX2 256-bit shift-count")?;
                let rd = self.vreg(self.f.first_result(inst));
                let (rn, rm) = (self.reg(args[0]), self.reg(args[1]));
                self.emit(MInst::VAlu { op, comm: false, wide: true, rd, rn, rm });
            }
            K::Avx2ShiftImm256 => {
                req_feat(self.c.avx2, "avx2")?;
                check_sig(sig, args, &[Type::V256], Some(Type::V256), "AVX2 256-bit shift-imm")?;
                let amt = imm.unwrap();
                let ext = match spec.name {
                    "vpslldq_256" => 7,
                    "vpsrldq_256" => 3,
                    _ => return unsupported(format!("AVX2 256-bit shift-imm intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                if amt < 16
                    && let Some(d_and) = self.fusable(args[0], inst)
                    && let InstData::VBinary { op: BinaryOp::Band, args: [ba, bb], .. } = *self.f.inst(d_and)
                {
                    let mask_and_data = self
                        .const_qwords(bb)
                        .map(|q| (q, ba, bb))
                        .or_else(|| self.const_qwords(ba).map(|q| (q, bb, ba)));
                    if let Some((q, data, mask_v)) = mask_and_data
                        && q.len() == 4
                        && q[0] == q[2]
                        && q[1] == q[3]
                    {
                        let mut bytes = [0u8; 16];
                        bytes[..8].copy_from_slice(&q[0].to_le_bytes());
                        bytes[8..].copy_from_slice(&q[1].to_le_bytes());
                        if bytes.iter().all(|&b| b == 0 || b == 0xff) {
                            let mut shuf = [0x80u8; 16];
                            for (j, dst) in shuf.iter_mut().enumerate() {
                                let src = if ext == 3 {
                                    j + amt as usize
                                } else if j >= amt as usize {
                                    j - amt as usize
                                } else {
                                    16
                                };
                                if src < 16 && bytes[src] == 0xff {
                                    *dst = src as u8;
                                }
                            }
                            let lo = u64::from_le_bytes(shuf[..8].try_into().unwrap());
                            let hi = u64::from_le_bytes(shuf[8..].try_into().unwrap());
                            self.fuse(d_and);
                            self.consume(mask_v);
                            let rn = self.reg(data);
                            self.emit(MInst::VAluPoolV { op: sse::PSHUFB, rd, rn, bits: [lo, hi], wide: true });
                            return Ok(true);
                        }
                    }
                }
                let rn = self.reg(args[0]);
                self.emit(MInst::VShiftImm { op: sse::PSHIFTQ, ext, wide: true, rd, rn, amt });
            }
            K::Avx2Unary256 | K::AvxFloatUnary256 | K::SseUnary | K::SseConvert => {
                let (wide, table, what) = match spec.kind {
                    K::Avx2Unary256 => { req_feat(self.c.avx2, "avx2")?; (true, AVX2_UN256, "AVX2 256-bit unary") }
                    K::AvxFloatUnary256 => { req_feat(self.c.avx, "avx")?; (true, AVX_FLT_UN256, "AVX 256-bit float unary") }
                    K::SseConvert => (false, SSE_CONVERT, "SSE conversion"),
                    _ => (false, SSE_UN, "SSE unary"),
                };
                let ty = if wide { Type::V256 } else { Type::V128 };
                check_sig(sig, args, &[ty], Some(ty), what)?;
                let op = lookup_op(spec.name, table, what)?;
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                self.emit(MInst::VUn { op, wide, rd, rn });
            }
            K::Avx2UnaryImm256 | K::AvxFloatUnaryImm256 | K::AvxFloatUnaryImm128 | K::SseUnaryImm => {
                let (wide, table, what) = match spec.kind {
                    K::Avx2UnaryImm256 => { req_feat(self.c.avx2, "avx2")?; (true, AVX2_UNIMM256, "AVX2 256-bit unary immediate") }
                    K::AvxFloatUnaryImm256 => { req_feat(self.c.avx, "avx")?; (true, AVX_FLT_UNIMM256, "AVX 256-bit float unary immediate") }
                    K::AvxFloatUnaryImm128 => { req_feat(self.c.avx, "avx")?; (false, AVX_FLT_UNIMM128, "AVX 128-bit float unary immediate") }
                    _ => (false, SSE_UNIMM, "SSE unary immediate"),
                };
                let ty = if wide { Type::V256 } else { Type::V128 };
                check_sig(sig, args, &[ty], Some(ty), what)?;
                let op = lookup_op(spec.name, table, what)?;
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                self.emit(MInst::VUnImm { op, wide, rd, rn, imm: imm.unwrap() });
            }
            K::Avx2Widen128To256 => {
                req_feat(self.c.avx2, "avx2")?;
                check_sig(sig, args, &[Type::V128], Some(Type::V256), "AVX2 128-to-256 widen")?;
                let op = lookup_op(spec.name, AVX2_WIDEN, "AVX2 128-to-256 widen")?;
                let rd = self.vreg(self.f.first_result(inst));
                if let Some(read_bytes) = Self::pmovzx_read_bytes_256(op) {
                    if let Some(mem) = self.pmovzx_mem_operand(args[0], inst, read_bytes) {
                        self.emit(MInst::VUnMem { op, wide: true, rd, mem });
                        return Ok(true);
                    }
                    if let Some(mem) = self.pmovzx_half_mem_operand(args[0], inst, read_bytes) {
                        self.emit(MInst::VUnMem { op, wide: false, rd, mem });
                        return Ok(true);
                    }
                    let src = self.pmovzx_unwrap_low64(args[0], inst, read_bytes);
                    let rn = self.reg(src);
                    self.emit(MInst::VUn { op, wide: true, rd, rn });
                    return Ok(true);
                }
                let rn = self.reg(args[0]);
                self.emit(MInst::VUn { op, wide: true, rd, rn });
            }
            K::Avx2Insert128 => {
                req_feat(self.c.avx2, "avx2")?;
                check_sig(sig, args, &[Type::V256, Type::V128], Some(Type::V256), "AVX2 vinserti128")?;
                let rd = self.vreg(self.f.first_result(inst));
                let (rn, rm) = (self.reg(args[0]), self.reg(args[1]));
                self.emit(MInst::VAluImm { op: sse::VINSERTI128, wide: true, rd, rn, rm, imm: imm.unwrap() & 1 });
            }
            K::Avx2Blendv256 | K::AvxBlendv => {
                let (op, wide) = match spec.name {
                    "vpblendvb_256" => { req_feat(self.c.avx2, "avx2")?; (sse::VPBLENDVB, true) }
                    "blendvps_128" => { req_feat(self.c.avx, "avx")?; (sse::BLENDVPS, false) }
                    "blendvpd_128" => { req_feat(self.c.avx, "avx")?; (sse::BLENDVPD, false) }
                    "blendvps_256" => { req_feat(self.c.avx, "avx")?; (sse::BLENDVPS, true) }
                    "blendvpd_256" => { req_feat(self.c.avx, "avx")?; (sse::BLENDVPD, true) }
                    _ => return unsupported(format!("AVX blendv intrinsic {}", spec.name)),
                };
                let ty = if wide { Type::V256 } else { Type::V128 };
                check_sig(sig, args, &[ty, ty, ty], Some(ty), "AVX blendv")?;
                let rd = self.vreg(self.f.first_result(inst));
                let (rn, rm, mask) = (self.reg(args[0]), self.reg(args[1]), self.reg(args[2]));
                self.emit(MInst::VexBlendv { op, wide, rd, rn, rm, mask });
            }
            K::AvxPtest256 => {
                req_feat(self.c.avx, "avx")?;
                check_sig(sig, args, &[Type::V256, Type::V256], Some(Type::I32), "AVX vptest")?;
                let cc = match spec.name {
                    "vptestz_256" => Cc::E,
                    "vptestc_256" => Cc::B,
                    "vptestnzc_256" => Cc::A,
                    _ => return unsupported(format!("AVX vptest intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let (rn, rm) = (self.reg(args[0]), self.reg(args[1]));
                self.emit(MInst::VexPtest256 { cc, rd, rn, rm });
            }
            K::Fence => {
                check_sig(sig, args, &[], None, "fence")?;
                let kind = match spec.name {
                    "mfence" => FenceKind::Mfence,
                    "lfence" => FenceKind::Lfence,
                    "sfence" => FenceKind::Sfence,
                    _ => return unsupported(format!("fence intrinsic {}", spec.name)),
                };
                self.emit(MInst::Fence(kind));
            }
            K::Prefetch => {
                check_sig(sig, args, &[Type::PTR, Type::I32, Type::I32, Type::I32], None, "prefetch")?;
                let locality = self.iconst(args[2]).filter(|&k| k < 4).unwrap_or(3) as usize;
                let instruction_cache = self.iconst(args[3]) == Some(0);
                for &hint in &args[1..] {
                    self.consume(hint);
                }
                if instruction_cache {
                    self.consume(args[0]);
                } else {
                    let base = self.reg(args[0]);
                    self.emit(MInst::Prefetch { hint: [0, 3, 2, 1][locality], mem: AMode::Base { base, disp: 0 } });
                }
            }
            K::SseBinaryImm | K::AvxFloatBinaryImm128 => {
                let (table, what) = if spec.kind == K::AvxFloatBinaryImm128 {
                    req_feat(self.c.avx, "avx")?;
                    (AVX_FLT_BINIMM128, "AVX 128-bit float binary immediate")
                } else {
                    (SSE_BINIMM, "SSE binary immediate")
                };
                check_sig(sig, args, &[Type::V128, Type::V128], Some(Type::V128), what)?;
                let op = lookup_op(spec.name, table, what)?;
                let imm = if op == sse::PCLMULQDQ { imm.unwrap() & 0x11 } else { imm.unwrap() };
                let rd = self.vreg(self.f.first_result(inst));
                let (rn, rm) = (self.reg(args[0]), self.reg(args[1]));
                self.emit(MInst::VAluImm { op, wide: false, rd, rn, rm, imm });
            }
            K::SseEstimate => {
                check_sig(sig, args, &[Type::V128], Some(Type::V128), "SSE estimate")?;
                let (op, scalar) = match spec.name {
                    "rcpps" => (sse::RCPPS, false),
                    "rcpss" => (sse::RCPSS, true),
                    "rsqrtps" => (sse::RSQRTPS, false),
                    "rsqrtss" => (sse::RSQRTSS, true),
                    _ => return unsupported(format!("SSE estimate intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                if scalar {
                    self.emit(MInst::VAlu { op, comm: false, wide: false, rd, rn, rm: rn });
                } else {
                    self.emit(MInst::VUn { op, wide: false, rd, rn });
                }
            }
            K::SseScalarCvtToSi => {
                let (rest, truncate) = if let Some(r) = spec.name.strip_prefix("cvtt") {
                    (r, true)
                } else if let Some(r) = spec.name.strip_prefix("cvt") {
                    (r, false)
                } else {
                    return unsupported(format!("SSE scalar conversion intrinsic {}", spec.name));
                };
                let (fsz, isz, ret_ty) = match rest {
                    "ss2si" => (FSz::S, Sz::L, Type::I32),
                    "ss2si64" => (FSz::S, Sz::Q, Type::I64),
                    "sd2si" => (FSz::D, Sz::L, Type::I32),
                    "sd2si64" => (FSz::D, Sz::Q, Type::I64),
                    _ => return unsupported(format!("SSE scalar conversion intrinsic {}", spec.name)),
                };
                check_sig(sig, args, &[Type::V128], Some(ret_ty), "SSE scalar float-to-int")?;
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                self.emit(MInst::CvtFToSi { truncate, isz, fsz, rd, rn });
            }
            K::Sha256Rnds2 => {
                check_sig(sig, args, &[Type::V128, Type::V128, Type::V128], Some(Type::V128), "SHA256RNDS2")?;
                let rd = self.vreg(self.f.first_result(inst));
                let (rn, rm, rk) = (self.reg(args[0]), self.reg(args[1]), self.reg(args[2]));
                self.emit(MInst::VMov { rd: rr(xmm(0)), rn: rk });
                self.emit(MInst::Sha256Rnds2 { rd, rn, rm });
            }
            K::Bmi => {
                let Some((stem, w)) = spec.name.split_once('_') else {
                    return unsupported(format!("BMI1/BMI2 intrinsic {}", spec.name));
                };
                let op = match stem {
                    "bextr" => BmiOp::Bextr,
                    "bzhi" => BmiOp::Bzhi,
                    "pdep" => BmiOp::Pdep,
                    "pext" => BmiOp::Pext,
                    _ => return unsupported(format!("BMI1/BMI2 intrinsic {}", spec.name)),
                };
                let (sz, ty) = match w {
                    "32" => (Sz::L, Type::I32),
                    "64" => (Sz::Q, Type::I64),
                    _ => return unsupported(format!("BMI1/BMI2 intrinsic {}", spec.name)),
                };
                check_sig(sig, args, &[ty, ty], Some(ty), "BMI1/BMI2")?;
                let rd = self.vreg(self.f.first_result(inst));
                let (rn, rm) = (self.reg(args[0]), self.reg(args[1]));
                self.emit(MInst::Bmi { op, sz, rd, rn, rm });
            }
            K::Crc32 => {
                let (sz, acc_ty, src_ty) = match spec.name {
                    "crc32_8" => (Sz::B, Type::I32, Type::I8),
                    "crc32_16" => (Sz::W, Type::I32, Type::I16),
                    "crc32_32" => (Sz::L, Type::I32, Type::I32),
                    "crc32_64" => (Sz::Q, Type::I64, Type::I64),
                    _ => return unsupported(format!("SSE4.2 CRC32 intrinsic {}", spec.name)),
                };
                check_sig(sig, args, &[acc_ty, src_ty], Some(acc_ty), "SSE4.2 CRC32")?;
                let rd = self.vreg(self.f.first_result(inst));
                let (rn, rm) = (self.reg(args[0]), self.reg(args[1]));
                self.emit(MInst::Crc32 { sz, rd, rn, rm });
            }
            K::Fma => {
                req_feat(self.c.fma, "fma")?;
                let Some((stem, rest)) = spec.name.split_once('_') else {
                    return unsupported(format!("FMA3 intrinsic {}", spec.name));
                };
                let mut op = match stem {
                    "vfmadd" => FmaOp::Fmadd,
                    "vfmsub" => FmaOp::Fmsub,
                    "vfnmadd" => FmaOp::Fnmadd,
                    "vfnmsub" => FmaOp::Fnmsub,
                    "vfmaddsub" => FmaOp::Fmaddsub,
                    "vfmsubadd" => FmaOp::Fmsubadd,
                    _ => return unsupported(format!("FMA3 intrinsic {}", spec.name)),
                };
                let (kind, ty) = match rest {
                    "ss" if !matches!(op, FmaOp::Fmaddsub | FmaOp::Fmsubadd) => (FmaKind::Ss, Type::F32),
                    "sd" if !matches!(op, FmaOp::Fmaddsub | FmaOp::Fmsubadd) => (FmaKind::Sd, Type::F64),
                    "ps_128" => (FmaKind::Ps128, Type::V128),
                    "pd_128" => (FmaKind::Pd128, Type::V128),
                    "ps_256" => (FmaKind::Ps256, Type::V256),
                    "pd_256" => (FmaKind::Pd256, Type::V256),
                    _ => return unsupported(format!("FMA3 intrinsic {}", spec.name)),
                };
                check_sig(sig, args, &[ty, ty, ty], Some(ty), "FMA3")?;
                let (mut a, mut b, mut c) = (args[0], args[1], args[2]);
                if op == FmaOp::Fmadd {
                    let expected_shape = match kind {
                        FmaKind::Ps128 => Some(VecShape::F32x4),
                        FmaKind::Pd128 => Some(VecShape::F64x2),
                        FmaKind::Ps256 => Some(VecShape::F32x8),
                        FmaKind::Pd256 => Some(VecShape::F64x4),
                        FmaKind::Ss | FmaKind::Sd => None,
                    };
                    let strip_fneg = |me: &mut Self, v: Value| -> Option<Value> {
                        let d = me.fusable(v, inst)?;
                        let inner = match *me.f.inst(d) {
                            InstData::Unary { op: UnaryOp::Fneg, arg, .. } if expected_shape.is_none() => arg,
                            InstData::VUnary { op: UnaryOp::Fneg, shape, arg } if expected_shape == Some(shape) => arg,
                            _ => return None,
                        };
                        me.fuse(d);
                        Some(inner)
                    };
                    let (mut neg_prod, mut neg_acc) = (false, false);
                    if let Some(inner) = strip_fneg(self, a) { a = inner; neg_prod = !neg_prod; }
                    if let Some(inner) = strip_fneg(self, b) { b = inner; neg_prod = !neg_prod; }
                    if let Some(inner) = strip_fneg(self, c) { c = inner; neg_acc = true; }
                    op = match (neg_prod, neg_acc) {
                        (false, false) => FmaOp::Fmadd,
                        (false, true) => FmaOp::Fmsub,
                        (true, false) => FmaOp::Fnmadd,
                        (true, true) => FmaOp::Fnmsub,
                    };
                }
                let rd = self.vreg(self.f.first_result(inst));
                let (ra, rb, rc) = (self.reg(a), self.reg(b), self.reg(c));
                self.emit(MInst::Fma { op, kind, rd, ra, rb, rc });
            }
            K::AvxFloatBinaryImm256 => {
                req_feat(self.c.avx, "avx")?;
                check_sig(sig, args, &[Type::V256, Type::V256], Some(Type::V256), "AVX 256-bit float binary immediate")?;
                let raw_imm = imm.unwrap();
                if ((spec.name == "blendps_256" && raw_imm == 0x55)
                    || (spec.name == "blendpd_256" && (raw_imm & 0x0F) == 0x05))
                    && let (Some(d1), Some(d2)) = (self.fusable(args[0], inst), self.fusable(args[1], inst))
                    && d1 != d2
                    && let (
                        InstData::VBinary { op: BinaryOp::Fadd, shape: s1, args: [x1, y1] },
                        InstData::VBinary { op: BinaryOp::Fsub, shape: s2, args: [x2, y2] },
                    ) = (*self.f.inst(d1), *self.f.inst(d2))
                    && s1 == s2
                    && ((spec.name == "blendps_256" && s1 == VecShape::F32x8)
                        || (spec.name == "blendpd_256" && s1 == VecShape::F64x4))
                    && self.f.resolve(x1) == self.f.resolve(x2)
                    && self.f.resolve(y1) == self.f.resolve(y2)
                {
                    self.fuse(d1);
                    self.fuse(d2);
                    let rd = self.vreg(self.f.first_result(inst));
                    let (rn, rm) = (self.reg(x1), self.reg(y1));
                    self.consume(x2);
                    self.consume(y2);
                    let op = if spec.name == "blendps_256" { sse::ADDSUBPS } else { sse::ADDSUBPD };
                    self.emit(MInst::VAlu { op, comm: false, wide: true, rd, rn, rm });
                    return Ok(true);
                }
                let op = lookup_op(spec.name, AVX_FLT_BINIMM256, "AVX 256-bit float binary immediate")?;
                let rd = self.vreg(self.f.first_result(inst));
                let (rn, rm) = (self.reg(args[0]), self.reg(args[1]));
                self.emit(MInst::VAluImm { op, wide: true, rd, rn, rm, imm: raw_imm });
            }
            K::AvxFloatConvert => {
                req_feat(self.c.avx, "avx")?;
                let (op, in_ty, out_ty) = match spec.name {
                    "cvtdq2pd_256" => (sse::CVTDQ2PD, Type::V128, Type::V256),
                    "cvtps2pd_256" => (sse::CVTPS2PD, Type::V128, Type::V256),
                    "cvtpd2dq_256" => (sse::CVTPD2DQ, Type::V256, Type::V128),
                    "cvttpd2dq_256" => (sse::CVTTPD2DQ, Type::V256, Type::V128),
                    "cvtpd2ps_256" => (sse::CVTPD2PS, Type::V256, Type::V128),
                    _ => return unsupported(format!("AVX float conversion intrinsic {}", spec.name)),
                };
                check_sig(sig, args, &[in_ty], Some(out_ty), "AVX float conversion")?;
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                self.emit(MInst::VUn { op, wide: true, rd, rn });
            }
            K::F16cExtend => {
                req_feat(self.c.f16c, "f16c")?;
                let (wide, out_ty) = match spec.name {
                    "vcvtph2ps_128" => (false, Type::V128),
                    "vcvtph2ps_256" => (true, Type::V256),
                    _ => return unsupported(format!("F16C extension intrinsic {}", spec.name)),
                };
                check_sig(sig, args, &[Type::V128], Some(out_ty), "F16C extension")?;
                let op = sse::VCVTPH2PS;
                let rd = self.vreg(self.f.first_result(inst));
                let src = if wide { args[0] } else { self.pmovzx_unwrap_low64(args[0], inst, 8) };
                let mem = (!wide).then(|| self.pmovzx_mem_operand(src, inst, 8)).flatten()
                    .or_else(|| self.pmovzx_mem_operand(src, inst, 16));
                if let Some(mem) = mem {
                    self.emit(MInst::VUnMem { op, wide, rd, mem });
                } else {
                    let rn = if wide { self.reg(src) } else { self.low_qword_reg(src, inst) };
                    self.emit(MInst::VUn { op, wide, rd, rn });
                }
            }
            K::F16cTruncate => {
                req_feat(self.c.f16c, "f16c")?;
                let (wide, in_ty) = match spec.name {
                    "vcvtps2ph_128" => (false, Type::V128),
                    "vcvtps2ph_256" => (true, Type::V256),
                    _ => return unsupported(format!("F16C truncation intrinsic {}", spec.name)),
                };
                check_sig(sig, args, &[in_ty], Some(Type::V128), "F16C truncation")?;
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                self.emit(MInst::Vcvtps2ph { wide, rd, rn, imm: imm.unwrap() });
            }
            K::AvxVtest => {
                req_feat(self.c.avx, "avx")?;
                let Some((prefix, rest)) = spec.name.split_once('_') else {
                    return unsupported(format!("AVX vtest intrinsic {}", spec.name));
                };
                let cc = match prefix {
                    "vtestz" => Cc::E,
                    "vtestc" => Cc::B,
                    "vtestnzc" => Cc::A,
                    _ => return unsupported(format!("AVX vtest intrinsic {}", spec.name)),
                };
                let (op, wide, ty) = match rest {
                    "ps_128" => (sse::VTESTPS, false, Type::V128),
                    "pd_128" => (sse::VTESTPD, false, Type::V128),
                    "ps_256" => (sse::VTESTPS, true, Type::V256),
                    "pd_256" => (sse::VTESTPD, true, Type::V256),
                    _ => return unsupported(format!("AVX vtest intrinsic {}", spec.name)),
                };
                check_sig(sig, args, &[ty, ty], Some(Type::I32), "AVX vtest")?;
                let rd = self.vreg(self.f.first_result(inst));
                let (rn, rm) = (self.reg(args[0]), self.reg(args[1]));
                self.emit(MInst::VTest { op, wide, rn, rm });
                self.emit(MInst::Setcc { cc, rd });
            }
            K::AvxMovmsk256 => {
                req_feat(self.c.avx, "avx")?;
                check_sig(sig, args, &[Type::V256], Some(Type::I32), "AVX 256-bit movmsk")?;
                let op = match spec.name {
                    "movmskps_256" => sse::MOVMSKPS,
                    "movmskpd_256" => sse::MOVMSKPD,
                    _ => return unsupported(format!("AVX 256-bit movmsk intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                self.emit(MInst::VMovmsk { op, wide: true, rd, rn });
            }
            K::AvxBroadcastMem => {
                req_feat(self.c.avx, "avx")?;
                let (op, wide, out_ty) = match spec.name {
                    "broadcastss_128" => (sse::BROADCASTSS, false, Type::V128),
                    "broadcastss_256" => (sse::BROADCASTSS, true, Type::V256),
                    "broadcastsd_256" => (sse::BROADCASTSD, true, Type::V256),
                    "broadcastf128_256" => (sse::BROADCASTF128, true, Type::V256),
                    _ => return unsupported(format!("AVX broadcast intrinsic {}", spec.name)),
                };
                check_sig(sig, args, &[Type::PTR], Some(out_ty), "AVX broadcast")?;
                let rd = self.vreg(self.f.first_result(inst));
                let mem = self.amode(args[0], 0, inst);
                self.emit(MInst::VexBroadcastMem { op, wide, rd, mem });
            }
            K::Avx2GatherD256 => {
                req_feat(self.c.avx2, "avx2")?;
                check_sig(sig, args, &[Type::PTR, Type::V256, Type::V256, Type::V256], Some(Type::V256), "AVX2 VPGATHERDD")?;
                let rd = self.vreg(self.f.first_result(inst));
                let (base, src, idx, mask) = (self.reg(args[0]), self.reg(args[1]), self.reg(args[2]), self.reg(args[3]));
                self.emit(MInst::VexGatherD256 { rd, src, idx, mask, base, shift: imm.unwrap() });
            }
            K::AvxMaskLoad | K::AvxMaskStore => {
                req_feat(self.c.avx, "avx")?;
                let load = spec.kind == K::AvxMaskLoad;
                let rest = spec.name.strip_prefix(if load { "maskload_" } else { "maskstore_" });
                let (pd, wide, vty) = match rest {
                    Some("ps_128") => (false, false, Type::V128),
                    Some("pd_128") => (true, false, Type::V128),
                    Some("ps_256") => (false, true, Type::V256),
                    Some("pd_256") => (true, true, Type::V256),
                    _ => return unsupported(format!("AVX masked {} intrinsic {}", if load { "load" } else { "store" }, spec.name)),
                };
                if load {
                    check_sig(sig, args, &[Type::PTR, vty], Some(vty), "AVX masked load")?;
                    let rd = self.vreg(self.f.first_result(inst));
                    let mask = self.reg(args[1]);
                    let mem = self.amode(args[0], 0, inst);
                    self.emit(MInst::VexMaskLoad { pd, wide, rd, mask, mem });
                } else {
                    check_sig(sig, args, &[Type::PTR, vty, vty], None, "AVX masked store")?;
                    let rs = self.reg(args[2]);
                    let mask = self.reg(args[1]);
                    let mem = self.amode(args[0], 0, inst);
                    self.emit(MInst::VexMaskStore { pd, wide, rs, mask, mem });
                }
            }
            K::EvexBinary
            | K::EvexBinaryImm
            | K::EvexUnary
            | K::EvexUnaryImm
            | K::EvexInsert
            | K::EvexTernary
            | K::EvexTernaryImm
            | K::EvexMadd52
            | K::EvexDot
            | K::EvexFma
            | K::EvexShiftCount
            | K::EvexCmpMask
            | K::EvexBlendMask
            | K::EvexCompress
            | K::EvexExpand
            | K::EvexNarrow
            | K::EvexUnaryMask
            | K::EvexPermuteZero
            | K::EvexMaskLoad
            | K::EvexMaskStore => self.lower_evex_intrinsic(inst, sig, spec, imm, args)?,
        }
        Ok(true)
    }

    /// The registers a call's results come back in, flattened.
    pub(super) fn ret_regs(&self, abi: &crate::abi::AbiInfo) -> R<SmallVec<[PReg; 4]>> {
        let mut rets: SmallVec<[PReg; 4]> = SmallVec::new();
        for r in &abi.rets {
            match *r {
                ArgLoc::Reg(p) => rets.push(p),
                ArgLoc::RegPair(a, b) => {
                    rets.push(a);
                    rets.push(b);
                }
                _ => return unsupported("stack call result"),
            }
        }
        Ok(rets)
    }

    /// Moves the results of call `inst` out of their ABI registers.
    pub(super) fn emit_call_results(&mut self, inst: Inst, rets: &[PReg]) {
        let f = self.f;
        for (k, r) in f.inst_results(inst).enumerate() {
            if self.c.uses[r.index()] == 0 {
                continue;
            }
            let p = rets[k];
            let rd = self.vreg(r);
            self.emit(copy_inst(self.ty(r), rd, Reg::preg(p)));
        }
    }

    // ------------------------------------------------------------ memops

    fn lower_memop(&mut self, inst: Inst, kind: MemOpKind, args: [Value; 3]) -> R<()> {
        let [dst, src, len] = args;
        let chunk = u64::from(crate::emit::copy_chunk(self.c.ymm, self.c.zmm));
        // Inline `memcpy` (up to 8 * chunk bytes) and `memmove` (16..=64 bytes):
        // fold base/index/displacement addressing via `amode`, and emit a
        // non-overlapping scalar tail for power-of-two remainders (e.g. 8-byte
        // `mov` tails for 24, 40, and 56-byte copies instead of overlapping
        // 16-byte `movups`, which cause STLF stalls on Zen 4).
        if let Some(n) = self.iconst(len)
            && super::memop_uses_amode(kind, n, chunk)
        {
            self.consume(len);
            let n = n as i32;
            let widest = if kind == MemOpKind::Move { 16 } else { chunk as i32 };
            let mut chunks: SmallVec<[(i32, i32); 10]> = SmallVec::new();
            if n >= 16 {
                let mut off = 0i32;
                for w in [64, 32, 16] {
                    while w <= widest && n - off >= w {
                        chunks.push((off, w));
                        off += w;
                    }
                }
                let rem = n - off;
                match rem {
                    0 => {}
                    1 | 2 | 4 | 8 => chunks.push((off, rem)),
                    _ => chunks.push((n - 16, 16)),
                }
            } else {
                let w = if n >= 8 { 8 } else if n >= 4 { 4 } else if n >= 2 { 2 } else { 1 };
                chunks.push((0, w));
                if n > w {
                    chunks.push((n - w, w));
                }
            }
            let offset_amode = |mem: AMode, delta: i32| -> Option<AMode> {
                Some(match mem {
                    AMode::Base { base, disp } => AMode::Base { base, disp: disp.checked_add(delta)? },
                    AMode::Index { base, index, shift, disp } => {
                        AMode::Index { base, index, shift, disp: disp.checked_add(delta)? }
                    }
                    AMode::Slot { slot, off } => AMode::Slot { slot, off: off.checked_add(delta)? },
                    AMode::SlotIndex { slot, off, index, shift } => {
                        AMode::SlotIndex { slot, off: off.checked_add(delta)?, index, shift }
                    }
                    AMode::OutArg { off } => AMode::OutArg { off: off.checked_add(delta)? },
                    AMode::InArg { off } => AMode::InArg { off: off.checked_add(delta)? },
                })
            };
            let max_off = chunks.iter().map(|&(o, _)| o).max().unwrap_or(0);
            let mut dmem = self.amode(dst, 0, inst);
            let mut smem = self.amode(src, 0, inst);
            if offset_amode(dmem, max_off).is_none() {
                let r = self.new_int();
                self.emit(MInst::Lea { sz: Sz::Q, rd: r, mem: dmem });
                dmem = AMode::Base { base: r, disp: 0 };
            }
            if offset_amode(smem, max_off).is_none() {
                let r = self.new_int();
                self.emit(MInst::Lea { sz: Sz::Q, rd: r, mem: smem });
                smem = AMode::Base { base: r, disp: 0 };
            }
            let chunk_ops = |me: &mut Self, w: i32| -> (LoadOp, StoreOp, Reg) {
                match w {
                    64 => (LoadOp::V512, StoreOp::V512, me.new_vec()),
                    32 => (LoadOp::V256, StoreOp::V256, me.new_vec()),
                    16 => (LoadOp::V128, StoreOp::V128, me.new_vec()),
                    8 => (LoadOp::Q64, StoreOp::Q64, me.new_int()),
                    4 => (LoadOp::U32, StoreOp::L32, me.new_int()),
                    2 => (LoadOp::U16, StoreOp::W16, me.new_int()),
                    _ => (LoadOp::U8, StoreOp::B8, me.new_int()),
                }
            };
            if kind == MemOpKind::Move {
                let mut regs: SmallVec<[(StoreOp, Reg); 6]> = SmallVec::new();
                for &(off, w) in &chunks {
                    let (lop, sop, reg) = chunk_ops(self, w);
                    self.emit(MInst::Load { op: lop, rd: reg, mem: offset_amode(smem, off).unwrap() });
                    regs.push((sop, reg));
                }
                for (&(off, _), &(sop, reg)) in chunks.iter().zip(&regs) {
                    self.emit(MInst::Store { op: sop, rs: reg, mem: offset_amode(dmem, off).unwrap() });
                }
            } else {
                for &(off, w) in &chunks {
                    let (lop, sop, reg) = chunk_ops(self, w);
                    self.emit(MInst::Load { op: lop, rd: reg, mem: offset_amode(smem, off).unwrap() });
                    self.emit(MInst::Store { op: sop, rs: reg, mem: offset_amode(dmem, off).unwrap() });
                }
            }
            return Ok(());
        }
        // Remaining inline cases: 0-byte copies, <=15-byte memmove, and memset.
        let inline = match (kind, self.iconst(len)) {
            (MemOpKind::Move, Some(n)) => n <= 16 && n != 3,
            (MemOpKind::Copy, Some(n)) => n <= 8 * chunk,
            (_, Some(n)) => n <= 128,
            _ => false,
        };
        if inline {
            let n = self.iconst(len).unwrap();
            self.consume(len);
            if n == 0 {
                self.consume(dst);
                self.consume(src);
                return Ok(());
            }
            let d = self.reg(dst);
            let (mk, s) = match kind {
                MemOpKind::Copy => (MemKind::Copy, self.reg(src)),
                MemOpKind::Move => (MemKind::Move, self.reg(src)),
                MemOpKind::Set => {
                    let s = if let Some(byte) = self.iconst(src) {
                        self.consume(src);
                        self.load_const(Sz::Q, (byte & 0xff).wrapping_mul(0x0101_0101_0101_0101))
                    } else {
                        let b = self.ext32(src, false);
                        let k = self.load_const(Sz::Q, 0x0101_0101_0101_0101);
                        let t = self.new_int();
                        self.emit(MInst::Alu { op: AluOp::Imul, sz: Sz::Q, flags: false, rd: t, rn: b, rm: k });
                        t
                    };
                    (MemKind::Set, s)
                }
            };
            self.emit(MInst::MemInline { kind: mk, dst: d, src: s, len: n as u32 });
            return Ok(());
        }
        let lc = match kind {
            MemOpKind::Copy => LibCall::Memcpy,
            MemOpKind::Move => LibCall::Memmove,
            MemOpKind::Set => LibCall::Memset,
        };
        let d = self.reg(dst);
        let s = if kind == MemOpKind::Set { self.ext32(src, false) } else { self.reg(src) };
        let l = self.reg(len);
        self.mem_libcall(lc, d, s, l);
        Ok(())
    }

    /// compiler-builtins uses the MinGW C ABI. The legalizer supplies each
    /// i128 as two SSA values; the helper takes a pointer and returns xmm0.
    fn win64_wide_libcall(&mut self, inst: Inst, lc: LibCall, sig: &Signature, args: &[Value]) {
        let mut regs = Vec::new();
        let mut args = args.iter().copied();
        let mut uses = PRegSet::EMPTY;
        for (i, param) in sig.params.iter().enumerate() {
            let value = self.reg(args.next().unwrap());
            let (value, ty, preg) = if param.ty == Type::I128 {
                let high = self.reg(args.next().unwrap());
                let slot = self.scratch_slot(16, 16);
                self.emit(MInst::Store { op: StoreOp::Q64, rs: value, mem: AMode::Slot { slot, off: 0 } });
                self.emit(MInst::Store { op: StoreOp::Q64, rs: high, mem: AMode::Slot { slot, off: 8 } });
                let ptr = self.new_int();
                self.emit(MInst::Lea { sz: Sz::Q, rd: ptr, mem: AMode::Slot { slot, off: 0 } });
                (ptr, Type::PTR, crate::abi::WIN_ARGS[i])
            } else {
                (value, param.ty, xmm(i as u8))
            };
            uses.insert(preg);
            regs.push(copy_inst(ty, rr(preg), value));
        }
        for mi in regs { self.emit(mi); }
        self.c.has_calls = true;
        self.c.outgoing_size = self.c.outgoing_size.max(32);
        let got = self.call_via_got(RelocTarget::LibCall(lc));
        let info = self.add_info(CallInfo { uses, defs: PRegSet::EMPTY.with(xmm(0)), clobbers: call_clobbers(self.c.win64), got, ..Default::default() });
        self.emit(MInst::Call { target: RelocTarget::LibCall(lc), info });
        if sig.returns[0].ty == Type::I128 {
            let slot = self.scratch_slot(16, 16);
            self.emit(MInst::Store { op: StoreOp::V128, rs: rr(xmm(0)), mem: AMode::Slot { slot, off: 0 } });
            for (k, v) in self.f.inst_results(inst).enumerate() {
                if self.c.uses[v.index()] > 0 {
                    let rd = self.vreg(v);
                    self.emit(MInst::Load { op: LoadOp::Q64, rd, mem: AMode::Slot { slot, off: 8 * k as i32 } });
                }
            }
        } else {
            self.emit_call_results(inst, &[xmm(0)]);
        }
    }

    fn mem_libcall(&mut self, lc: LibCall, d: Reg, s: Reg, l: Reg) {
        let got = self.call_via_got(RelocTarget::LibCall(lc));
        let [dst, src, len] = if self.c.win64 {
            self.c.outgoing_size = self.c.outgoing_size.max(32);
            [RCX, RDX, R8]
        } else {
            [RDI, RSI, RDX]
        };
        self.emit(MInst::Mov { rd: rr(dst), rm: d });
        self.emit(MInst::Mov { rd: rr(src), rm: s });
        self.emit(MInst::Mov { rd: rr(len), rm: l });
        self.c.has_calls = true;
        let uses = PRegSet::EMPTY.with(dst).with(src).with(len);
        let info = self.add_info(CallInfo { uses, defs: PRegSet::EMPTY.with(RAX), clobbers: call_clobbers(self.c.win64), got, ..Default::default() });
        self.emit(MInst::Call { target: RelocTarget::LibCall(lc), info });
    }
}

/// The mask of the dwords `vpblendd` with immediate `imm` keeps of its
/// input that is not zero: those it takes from its second input when the
/// first is the zero (`zero_first`), else those it takes from its first.
fn blend_zero_mask(imm: u8, zero_first: bool) -> [u64; 4] {
    let keep = if zero_first { imm } else { !imm };
    let dword = |i: u32| if keep >> i & 1 != 0 { u64::from(u32::MAX) } else { 0 };
    [0, 1, 2, 3].map(|q| dword(2 * q) | dword(2 * q + 1) << 32)
}

/// The `pshufd` immediate equal to `palignr x, x, imm` (`op` with both
/// inputs the same): a rotation of the dwords of each 128-bit lane, when
/// `imm` moves whole dwords. Dword `j` of the result is dword `j + imm / 4`
/// (mod 4) of `x`.
pub(crate) fn palignr_self_dword_rotation(op: SseOp, imm: u8) -> Option<u8> {
    if op != sse::PALIGNR || imm % 4 != 0 || !(4..16).contains(&imm) {
        return None;
    }
    let k = imm / 4;
    Some((0..4u8).fold(0, |sel, j| sel | (((j + k) & 3) << (2 * j))))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lower_ir(ir: &str) -> super::super::LowerCtx {
        let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
        forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{ir}"));
        let (_, f) = m.defined_funcs().next().unwrap();
        let mut c = super::super::LowerCtx::default();
        Lower { f, decls: &m.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        c
    }

    fn lower_feats(ir: &str, feats: &str) -> super::super::LowerCtx {
        let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
        forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{ir}"));
        let (_, f) = m.defined_funcs().next().unwrap();
        let mut c = super::super::LowerCtx::default();
        c.set_features(crate::X86Features::from_names(feats.split(',')), f.uses_v256(), false);
        Lower { f, decls: &m.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        c
    }

    fn lower_defs_first(ir: &str) -> super::super::LowerCtx {
        let c = lower_ir(ir);
        for mb in &c.mblocks {
            let (s, e) = (mb.start as usize, mb.end as usize);
            let mut def_at = std::collections::HashMap::new();
            for i in s..e {
                c.insts[i].clone().visit_operands(&c.call_infos, &mut |r, k| {
                    if let (Some(v), forge_codegen::OperandKind::Def | forge_codegen::OperandKind::EarlyDef) = (r.as_vreg(), k) { def_at.entry(v.index()).or_insert(i); }
                });
            }
            for i in s..e {
                c.insts[i].clone().visit_operands(&c.call_infos, &mut |r, k| {
                    if let (Some(v), forge_codegen::OperandKind::Use) = (r.as_vreg(), k) && let Some(&d) = def_at.get(&v.index()) {
                        assert!(d < i, "%{} read at {i} defined at {d}", v.index());
                    }
                });
            }
        }
        c
    }

    #[test]
    fn memory_bit_updates_rmw_flags_and_blend_zero_mask() {
        for (op, bit_op) in [("band", BitMemOp::Reset), ("bor", BitMemOp::Set), ("bxor", BitMemOp::Complement)] {
            for bit in [0, 30, 31, 32, 47, 63] {
                for (lf, sf, exp) in [("notrap ", "notrap ", true), ("", "notrap ", false), ("notrap ", "", false), ("notrap volatile ", "notrap ", false), ("notrap ", "notrap volatile ", false)] {
                    let mask = if op == "band" { !(1u64 << bit) } else { 1u64 << bit };
                    let c = lower_ir(&format!("func @u(ptr) export {{\nblock0(p: ptr):\n  o = load.i64 {lf}p+8\n  k = iconst.i64 {}\n  n = {op} o, k\n  store {sf}n, p+8\n  return\n}}", mask as i64));
                    let got = c.insts.iter().find_map(|i| match i { MInst::BitMemImm { op, bit, mem: AMode::Base { disp: 8, .. } } => Some((*op, *bit)), _ => None });
                    assert_eq!(got, (mask as i64 != mask as i32 as i64 && exp).then_some((bit_op, bit)));
                }
            }
        }
        for (op, mask) in [("band", -51539607553i64), ("bor", 1099511627777), ("bxor", 280379760050176)] {
            let c = lower_ir(&format!("func @u(ptr) export {{\nblock0(p: ptr):\n  o = load.i64 notrap p\n  k = iconst.i64 {mask}\n  n = {op} o, k\n  store notrap n, p\n  return\n}}"));
            assert!(!c.insts.iter().any(|i| matches!(i, MInst::BitMemImm { .. })));
        }

        // Unlocked inc/dec flag reuse on branch.
        for (ty, op, lf, sf, step, other, pred, take) in [
            ("i64", "iadd", "", "", "1", "", "c = icmp eq u, z", "c"),
            ("i64", "iadd", "", "", "-1", "", "c = icmp ne u, z", "c"),
            ("i64", "iadd", "", "", "1", "", "", "u"),
            ("i64", "iadd", "volatile ", "", "1", "", "c = icmp eq u, z", "c"),
            ("i64", "iadd", "", "volatile ", "1", "", "c = icmp eq u, z", "c"),
            ("i64", "iadd", "", "", "1", "store u, q", "c = icmp eq u, z", "c"),
            ("i32", "iadd", "", "", "1", "", "c = icmp eq u, z", "c"),
            ("i32", "isub", "", "", "1", "", "c = icmp ne z, u", "c"),
            ("i64", "isub", "", "", "1", "", "c = icmp eq u, z", "c"),
        ] {
            let c = lower_ir(&format!("func @f(ptr, ptr) -> i64 export {{\nblock0(p: ptr, q: ptr):\n  one = iconst.{ty} {step}\n  z = iconst.{ty} 0\n  two = iconst.i64 2\n  three = iconst.i64 3\n  o = load.{ty} {lf}p\n  u = {op} o, one\n  store {sf}u, p\n  {other}\n  {pred}\n  brif {take}, block1, block2\nblock1:\n  return two\nblock2:\n  return three\n}}"));
            let (eop, esz, ecc) = (if op == "iadd" && step == "1" { AluOp::Add } else { AluOp::Sub }, if ty == "i32" { Sz::L } else { Sz::Q }, if pred.contains(" eq ") { Cc::E } else { Cc::Ne });
            assert_eq!(c.insts.windows(2).any(|w| matches!(w, [MInst::AluMemImm { sz, imm: 1, locked: false, op, .. }, MInst::CondBr { cc, .. }] if *sz == esz && *op == eop && *cc == ecc)), lf.is_empty() && sf.is_empty() && other.is_empty());
        }

        // blend_zero_mask & palignr_self_dword_rotation exhaustive checks.
        let x: [u32; 8] = std::array::from_fn(|i| 0x9e37_79b9u32.wrapping_mul(i as u32 + 1) | 0x8000_0001);
        let and = |m: [u64; 4]| -> [u32; 8] { std::array::from_fn(|i| x[i] & (m[i / 2] >> (32 * (i % 2))) as u32) };
        let xb: [u8; 16] = std::array::from_fn(|i| i as u8 + 1);
        for imm in 0..=255u8 {
            assert_eq!(and(blend_zero_mask(imm, true)), std::array::from_fn(|i| if imm >> i & 1 != 0 { x[i] } else { 0 }));
            assert_eq!(and(blend_zero_mask(imm, false)), std::array::from_fn(|i| if imm >> i & 1 != 0 { 0 } else { x[i] }));
            match palignr_self_dword_rotation(sse::PALIGNR, imm) {
                Some(sel) => assert_eq!(std::array::from_fn::<u8, 16, _>(|i| xb[usize::from((sel >> (2 * (i / 4))) & 3) * 4 + i % 4]), std::array::from_fn(|i| { let k = i + usize::from(imm); if k < 32 { xb[k % 16] } else { 0 } })),
                None => assert!(imm % 4 != 0 || !(4..16).contains(&imm)),
            }
        }
        assert_eq!(([4, 8, 12].map(|k| palignr_self_dword_rotation(sse::PALIGNR, k)), palignr_self_dword_rotation(sse::PSHUFB, 4)), ([Some(0x39), Some(0x4E), Some(0x93)], None));
    }

    #[test]
    fn select_overflow_lexicographic_and_mul_sinking() {
        let zero = |is: &[MInst]| is.iter().any(|i| matches!(i, MInst::MovImm { value: 0, .. }));
        let cmovs = |is: &[MInst]| is.iter().filter(|i| matches!(i, MInst::Cmov { .. })).count();
        for (body, want_zero) in [
            ("  p = load.i8 a\n  k = iadd b, b\n  z = iconst.i64 0\n  s = select p, k, z\n  e = uext.i64 p\n  r = iadd s, e", false),
            ("  z = iconst.i64 0\n  c = icmp ne b, z\n  k = iadd a, a\n  r = select c, k, z", false),
            ("  z = iconst.i64 0\n  c = icmp eq b, z\n  k = iadd a, a\n  r = select c, z, k", false),
            ("  p = load.i32 a\n  z = iconst.i32 0\n  c = icmp ne p, z\n  k = trunc.i32 b\n  s = select c, k, z\n  r = uext.i64 s", false),
            ("  z = iconst.i64 0\n  k = iadd a, b\n  r = select q, k, z", true),
            ("  z = iconst.i64 0\n  c = icmp ne b, z\n  k = iadd a, a\n  r = select c, z, k", true),
        ] {
            let c = lower_ir(&format!("func @f(i64, i64, i8) -> i64 export {{\nblock0(a: i64, b: i64, q: i8):\n{body}\n  return r\n}}"));
            assert_eq!(zero(&c.insts), want_zero);
            if !want_zero { assert_eq!(cmovs(&c.insts), 1); }
        }

        // Overflow flag select (direct & sunk into jump) + read-before-sunk guards.
        for ir in [
            "func @f(i8) -> i8 export {\nblock0(v0: i8):\n  v1 = iconst.i8 1\n  v2, v3 = usub_overflow v0, v1\n  v4 = iconst.i8 0\n  v5 = select v3, v4, v2\n  return v5\n}",
            "func @f(i32) -> i32 export {\nblock0(v0: i32):\n  v1 = iconst.i32 1\n  v2, v3 = uadd_overflow v0, v1\n  v4 = iconst.i32 -1\n  v5 = select v3, v4, v2\n  jump block1(v5, v2)\nblock1(v6: i32, v7: i32):\n  v8 = bxor v6, v7\n  return v8\n}",
        ] {
            let c = lower_defs_first(ir);
            assert!(!c.insts.iter().any(|i| matches!(i, MInst::Setcc { .. })) && cmovs(&c.insts) == 1);
        }
        for ir in [
            "func @f(i32, i32) -> i32 export {\nblock0(v0: i32, v1: i32):\n  v2 = iconst.i32 1\n  v3, v4 = uadd_overflow v0, v2\n  v5 = iconst.i32 -1\n  v6 = select v4, v5, v3\n  v7 = isub v1, v3\n  jump block1(v6)\nblock1(v8: i32):\n  v9 = bxor v8, v7\n  return v9\n}",
            "func @f(i32, i32) -> i32 export {\nblock0(v0: i32, v1: i32):\n  v2 = iconst.i32 1\n  v3, v4 = uadd_overflow v0, v2\n  v5 = iconst.i32 -1\n  v6 = select v4, v5, v3\n  v7 = isub v1, v3\n  jump block1(v7, v6)\nblock1(v8: i32, v9: i32):\n  v10 = bxor v8, v9\n  return v10\n}",
        ] { assert_eq!(cmovs(&lower_defs_first(ir).insts), 1); }

        // Lexicographic select -> cmp + sbb + setcc.
        for (test, hi, lo, arms, exp) in [("eq x, y", "ult x, y", "ult u, v", "l, h", Some(Cc::B)), ("ne y, x", "ugt y, x", "ule u, v", "h, l", Some(Cc::Ae)), ("ne x, y", "uge x, y", "ugt v, u", "h, l", Some(Cc::B)), ("eq y, x", "ule x, y", "uge v, u", "l, h", Some(Cc::Ae)), ("eq x, y", "slt x, y", "ult u, v", "l, h", None), ("eq x, y", "ult x, y", "slt u, v", "l, h", None), ("eq x, y", "ult x, x", "ult u, v", "l, h", None)] {
            let code = lower_defs_first(&format!("func @cmp(i32, i32, i16, i16) -> i8 export {{\nblock0(x: i32, y: i32, u: i16, v: i16):\n  t = icmp {test}\n  h = icmp {hi}\n  l = icmp {lo}\n  r = select t, {arms}\n  return r\n}}")).insts;
            if let Some(ecc) = exp {
                assert!(code.windows(3).any(|w| matches!(w, [MInst::Cmp { sz: Sz::W, .. }, MInst::Alu { op: AluOp::Sbb, sz: Sz::L, flags: true, .. }, MInst::Setcc { cc, .. }] if *cc == ecc)) && cmovs(&code) == 0);
            } else {
                assert!(!code.iter().any(|i| matches!(i, MInst::Alu { op: AluOp::Sbb, .. })));
            }
        }

        // Both words of product (shifted constant, sunk into jump, and earlier sunk consumer).
        let imuls = |c: &super::super::LowerCtx| c.insts.iter().filter(|i| matches!(i, MInst::Alu { op: AluOp::Imul, .. })).count();
        let mul1s = |c: &super::super::LowerCtx| c.insts.iter().filter(|i| matches!(i, MInst::Mul1 { .. })).count();
        for w in ["l = imul x, c\n  h = umulhi x, c", "h = umulhi c, x\n  l = imul x, c"] {
            let c = lower_defs_first(&format!("func @f(i32) -> i32, i32 export {{\nblock0(x: i32):\n  c = iconst.i32 0xcccccccd\n  {w}\n  n = iconst.i32 3\n  q = ushr h, n\n  return l, q\n}}"));
            assert_eq!((mul1s(&c), imuls(&c)), (1, 0));
        }
        for ir in [
            "func @f(i64, i64) -> i64 export {\nblock0(v0: i64, v1: i64):\n  v2 = umulhi v0, v1\n  v3 = imul v0, v1\n  jump block1(v3, v2)\nblock1(v4: i64, v5: i64):\n  v6 = bxor v4, v5\n  return v6\n}",
            "func @f(i64, i64) -> i64 export {\nblock0(v0: i64, v1: i64):\n  v2 = umulhi v0, v1\n  v3 = iconst.i64 1\n  v4 = iadd v0, v3\n  v5 = imul v0, v1\n  jump block1(v4, v5, v2)\nblock1(v6: i64, v7: i64, v8: i64):\n  v9 = bxor v6, v7\n  v10 = bxor v9, v8\n  return v10\n}",
        ] {
            let c = lower_defs_first(ir);
            assert_eq!((mul1s(&c), imuls(&c)), (1, 0));
        }
        for (a, b) in [("umulhi", "imul"), ("imul", "umulhi"), ("smulhi", "imul"), ("imul", "smulhi")] {
            let c = lower_defs_first(&format!("func @f(i64, i64) -> i64 export {{\nblock0(v0: i64, v1: i64):\n  v2 = {a} v0, v1\n  v3 = iconst.i64 1\n  v4 = iadd v2, v3\n  v5 = {b} v0, v1\n  jump block1(v4, v5)\nblock1(v6: i64, v7: i64):\n  v8 = bxor v6, v7\n  return v8\n}}"));
            assert_eq!((mul1s(&c), imuls(&c)), (1, 1));
        }
    }

    #[test]
    fn prefetch_fence_flags_raw_call_and_every_x86_intrinsic() {
        use crate::{X86ImmKind, X86IntrinsicKind as K, X86_INTRINSICS, X86_INTRINSIC_PREFIX};
        // Prefetch locality mapping & flag preservation; hardware fences vs SeqCst; raw_call ABI; BMI/CRC32 flags.
        for (loc, exp) in [(0, 0), (1, 3), (2, 2), (3, 1)] {
            let c = lower_ir(&format!("decl @__forge_x86_prefetch(ptr, i32, i32, i32) import\nfunc @f(ptr) export {{\nblock0(a: ptr):\n  rw = iconst.i32 0\n  l = iconst.i32 {loc}\n  ch = iconst.i32 1\n  call @__forge_x86_prefetch(a, rw, l, ch)\n  return\n}}"));
            assert!(!c.has_calls && c.insts.iter().filter(|i| matches!(i, MInst::Prefetch { hint, .. } if *hint == exp) && i.keeps_flags()).count() == 1);
        }
        for (sym, exp) in [("mfence", FenceKind::Mfence), ("lfence", FenceKind::Lfence), ("sfence", FenceKind::Sfence)] {
            let c = lower_ir(&format!("decl @__forge_x86_{sym}() import\nfunc @f() export {{\nblock0:\n  call @__forge_x86_{sym}()\n  return\n}}"));
            assert!(!c.has_calls && c.insts.contains(&MInst::Fence(exp)) && !c.insts.contains(&MInst::Fence(FenceKind::SeqCst)));
        }
        let seq = lower_ir("func @f() export {\nblock0:\n  fence seqcst\n  return\n}");
        assert!(seq.insts.contains(&MInst::Fence(FenceKind::SeqCst)) && !seq.insts.contains(&MInst::Fence(FenceKind::Mfence)));
        for (target_w, cc, want_w) in [(false, forge_ir::CallConv::Default, false), (true, forge_ir::CallConv::Default, true), (false, forge_ir::CallConv::Win64, true), (true, forge_ir::CallConv::SysV64, false)] {
            let mut sig = Signature::new(&[Type::I32, Type::I32], &[Type::I64, Type::I64]);
            sig.call_conv = cc;
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func("__forge_x86_cpuid", sig, forge_ir::Linkage::Import);
            let mut f = Function::new("t", Signature::new(&[Type::I32, Type::I32], &[]));
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let e = b.create_block();
            let (l, s) = (b.append_block_param(e, Type::I32), b.append_block_param(e, Type::I32));
            b.switch_to_block(e);
            let _ = b.call(callee, &[l, s], &[Type::I64, Type::I64]);
            b.ret(&[]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx { win64: target_w, ..Default::default() };
            Lower { f: &f, decls: &decls, c: &mut c, darwin: !target_w, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert_eq!(c.insts.iter().filter_map(|i| match *i { MInst::RawCall { kind, win64_args, .. } => Some((kind, win64_args)), _ => None }).collect::<Vec<_>>(), [(0, want_w)]);
        }

        // Exhaustive lowering, purity, keeps_flags (BMI/CRC32), and feature-gating check for every X86_INTRINSICS entry.
        for spec in X86_INTRINSICS {
            if spec.req != crate::X86Req::NONE { continue; }
            let sym = match spec.imm { X86ImmKind::None => format!("{X86_INTRINSIC_PREFIX}{}", spec.name), _ => format!("{X86_INTRINSIC_PREFIX}{}_0", spec.name) };
            let vt = |s: &str| if s.ends_with("_256") { Type::V256 } else { Type::V128 };
            let (params, returns): (Vec<Type>, Vec<Type>) = match spec.kind {
                K::RawCall if spec.name == "cpuid" => (vec![Type::I32, Type::I32], vec![Type::I64, Type::I64]),
                K::RawCall => (vec![Type::I32], vec![Type::I64]),
                K::Prefetch => (vec![Type::PTR, Type::I32, Type::I32, Type::I32], vec![]),
                K::Fence => (vec![], vec![]),
                K::SseBinary | K::SseBinaryImm | K::Avx2Binary128 | K::AvxFloatBinary128 | K::AvxFloatBinaryImm128 => (vec![Type::V128, Type::V128], vec![Type::V128]),
                K::SseUnary | K::SseUnaryImm | K::SseEstimate | K::SseConvert | K::AvxFloatUnaryImm128 => (vec![Type::V128], vec![Type::V128]),
                K::SseScalarCvtToSi => (vec![Type::V128], vec![if spec.name.ends_with("64") { Type::I64 } else { Type::I32 }]),
                K::Sha256Rnds2 => (vec![Type::V128; 3], vec![Type::V128]),
                K::Bmi => { let t = if spec.name.ends_with("_64") { Type::I64 } else { Type::I32 }; (vec![t, t], vec![t]) }
                K::Crc32 => match spec.name {
                    "crc32_8" => (vec![Type::I32, Type::I8], vec![Type::I32]), "crc32_16" => (vec![Type::I32, Type::I16], vec![Type::I32]),
                    "crc32_32" => (vec![Type::I32, Type::I32], vec![Type::I32]), "crc32_64" => (vec![Type::I64, Type::I64], vec![Type::I64]),
                    o => panic!("unexpected crc32 {o}"),
                },
                K::Avx2Binary256 | K::Avx2BinaryImm256 | K::Vpclmulqdq256 | K::AvxFloatBinary256 | K::AvxFloatBinaryImm256 => (vec![Type::V256, Type::V256], vec![Type::V256]),
                K::Avx2ShiftCount256 | K::Avx2Insert128 => (vec![Type::V256, Type::V128], vec![Type::V256]),
                K::Avx2ShiftImm256 | K::Avx2Unary256 | K::Avx2UnaryImm256 | K::AvxFloatUnary256 | K::AvxFloatUnaryImm256 => (vec![Type::V256], vec![Type::V256]),
                K::Avx2Widen128To256 => (vec![Type::V128], vec![Type::V256]),
                K::Avx2Blendv256 => (vec![Type::V256; 3], vec![Type::V256]),
                K::AvxVnni | K::AvxBlendv => { let t = vt(spec.name); (vec![t, t, t], vec![t]) }
                K::Avx2GatherD256 => (vec![Type::PTR, Type::V256, Type::V256, Type::V256], vec![Type::V256]),
                K::AvxPtest256 => (vec![Type::V256, Type::V256], vec![Type::I32]),
                K::Fma => { let t = if spec.name.ends_with("_ss") { Type::F32 } else if spec.name.ends_with("_sd") { Type::F64 } else if spec.name.ends_with("_128") { Type::V128 } else { Type::V256 }; (vec![t, t, t], vec![t]) }
                K::AvxFloatConvert => if matches!(spec.name, "cvtdq2pd_256" | "cvtps2pd_256") { (vec![Type::V128], vec![Type::V256]) } else { (vec![Type::V256], vec![Type::V128]) },
                K::F16cExtend => (vec![Type::V128], vec![vt(spec.name)]),
                K::F16cTruncate => (vec![vt(spec.name)], vec![Type::V128]),
                K::AvxVtest => { let t = vt(spec.name); (vec![t, t], vec![Type::I32]) }
                K::AvxMovmsk256 => (vec![Type::V256], vec![Type::I32]),
                K::AvxBroadcastMem => (vec![Type::PTR], vec![vt(spec.name)]),
                K::AvxMaskLoad => { let t = vt(spec.name); (vec![Type::PTR, t], vec![t]) }
                K::AvxMaskStore => { let t = vt(spec.name); (vec![Type::PTR, t, t], vec![]) }
                _ => unreachable!("unhandled `{}`", spec.name),
            };
            let sig = Signature::new(&params, &returns);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(&sym, sig.clone(), forge_ir::Linkage::Import);
            let mut f = Function::new("t", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let e = b.create_block();
            let ps: Vec<Value> = params.iter().map(|&ty| b.append_block_param(e, ty)).collect();
            b.switch_to_block(e);
            let call_args = if spec.kind == K::Prefetch { vec![ps[0], b.iconst(Type::I32, 0), b.iconst(Type::I32, 3), b.iconst(Type::I32, 1)] } else { ps };
            let call = b.call(callee, &call_args, &returns);
            let rets: Vec<Value> = (0..returns.len()).map(|i| b.func.result(call, i)).collect();
            b.ret(&rets);
            b.seal_all_blocks();

            let avx2 = matches!(spec.kind, K::Avx2Binary256 | K::Avx2BinaryImm256 | K::Avx2ShiftCount256 | K::Avx2ShiftImm256 | K::Avx2Unary256 | K::Avx2UnaryImm256 | K::Avx2Widen128To256 | K::Avx2Insert128 | K::Avx2Blendv256 | K::Avx2GatherD256 | K::Avx2Binary128);
            let (vpcl, vnni, f16c, fma) = (spec.kind == K::Vpclmulqdq256, spec.kind == K::AvxVnni, matches!(spec.kind, K::F16cExtend | K::F16cTruncate), spec.kind == K::Fma);
            let avx = avx2 || vnni || f16c || vpcl || fma || matches!(spec.kind, K::AvxPtest256 | K::AvxFloatBinary256 | K::AvxFloatBinary128 | K::AvxFloatBinaryImm256 | K::AvxFloatBinaryImm128 | K::AvxFloatUnary256 | K::AvxFloatUnaryImm256 | K::AvxFloatUnaryImm128 | K::AvxFloatConvert | K::AvxBlendv | K::AvxVtest | K::AvxMovmsk256 | K::AvxBroadcastMem | K::AvxMaskLoad | K::AvxMaskStore);
            let uses_v256 = f.uses_v256();
            let mut c = super::super::LowerCtx { avx, avx2: avx2 || vnni, features: crate::X86Features { avxvnni: vnni, ..Default::default() }, fma, f16c, vpclmulqdq: vpcl, ymm: avx && uses_v256, ..Default::default() };
            Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap_or_else(|e| panic!("`{sym}`: {e}"));
            if spec.kind == K::Bmi {
                let b = c.insts.iter().find(|i| matches!(i, MInst::Bmi { .. })).unwrap();
                assert_eq!(b.keeps_flags(), spec.name.starts_with("pdep") || spec.name.starts_with("pext"), "`{sym}`");
            }
            if spec.kind == K::Crc32 { assert!(c.insts.iter().any(|i| matches!(i, MInst::Crc32 { .. }) && i.keeps_flags())); }
            if vnni { assert!(c.insts.iter().any(|i| matches!(i, MInst::Vpdpbusd { wide, .. } if *wide == uses_v256))); }
            if vpcl { assert!(c.insts.iter().any(|i| matches!(i, MInst::VAluImm { op, wide: true, imm: 0, .. } if *op == sse::PCLMULQDQ))); }

            for (check, mut bad) in [
                (vnni || vpcl, super::super::LowerCtx { avx: true, avx2: true, ymm: uses_v256, ..Default::default() }),
                (f16c, super::super::LowerCtx { avx: true, avx2: true, fma: true, ymm: uses_v256, ..Default::default() }),
                (avx2, super::super::LowerCtx { avx: true, avx2: false, ymm: uses_v256, ..Default::default() }),
                (fma, super::super::LowerCtx { avx: true, avx2: true, fma: false, ymm: uses_v256, ..Default::default() }),
                (avx && !fma, super::super::LowerCtx::default()),
            ] {
                if check { assert!(matches!(Lower { f: &f, decls: &decls, c: &mut bad, darwin: true, cur_block: 0, cur_pos: 0 }.run(), Err(CodegenError::Unsupported(_))), "`{sym}`"); }
            }
            let call_or_mem = c.insts.iter().any(|i| matches!(i, MInst::Call { .. } | MInst::CallInd { .. } | MInst::RawCall { .. } | MInst::Prefetch { .. } | MInst::Fence(FenceKind::Mfence | FenceKind::Lfence | FenceKind::Sfence) | MInst::VexBroadcastMem { .. } | MInst::VexMaskLoad { .. } | MInst::VexGatherD256 { .. } | MInst::VexMaskStore { .. }));
            if spec.pure { assert!(!c.has_calls && !call_or_mem && !c.insts.iter().any(|i| matches!(i, MInst::Load { .. } | MInst::Store { .. })), "`{sym}`"); }
            else { assert!(c.has_calls || call_or_mem, "`{sym}`"); }
        }
    }

    #[test]
    fn scalar_bmi_rotates_and_conditional_stride() {
        for ty in ["i32", "i64"] {
            for (instr, bmi, bit, feat) in [
                ("r = ishl x, y", Some(BmiOp::Shlx), None, "bmi2"), ("r = ushr x, y", Some(BmiOp::Shrx), None, "bmi2"), ("r = sshr x, y", Some(BmiOp::Sarx), None, "bmi2"),
                ("t = bnot.T x\n  r = band t, y", Some(BmiOp::Andn), None, "bmi1"), ("t = ineg.T x\n  r = band x, t", None, Some(BitOp::Blsi), "bmi1"),
                ("t = isub x, one\n  r = band t, x", None, Some(BitOp::Blsr), "bmi1"), ("t = ishl one, y\n  m = isub t, one\n  r = band x, m", Some(BmiOp::Bzhi), None, "bmi2"),
                ("r = clz.T x", None, Some(BitOp::Lzcnt), "lzcnt"), ("r = ctz.T x", None, Some(BitOp::Tzcnt), "bmi1"),
            ] {
                let ir = format!("func @t({ty}, {ty}) -> {ty} export {{\nblock0(x: {ty}, y: {ty}):\n  one = iconst.{ty} 1\n  {}\n  return r\n}}", instr.replace(".T", &format!(".{ty}")));
                for flags in ["", "avx2", "bmi1", "bmi2", "lzcnt", "bmi1,bmi2,lzcnt"] {
                    let c = lower_feats(&ir, flags);
                    let got = c.insts.iter().any(|i| match i { MInst::Bmi { op, .. } => Some(*op) == bmi, MInst::Bit { op, .. } => Some(*op) == bit, _ => false });
                    assert_eq!(got, flags.split(',').any(|f| f == feat), "{flags} {ir}");
                }
            }
        }

        for (sty, fty, n, live, extra, signed, exp) in [
            ("i64", "i16", 16, true, "", false, true), ("i64", "i16", 48, true, "", false, true), ("i64", "i8", 56, true, "", true, true),
            ("i32", "i8", 8, true, "", false, true), ("i32", "i16", 16, true, "", true, true), ("i64", "i16", 16, false, "", false, false),
            ("i64", "i16", 56, true, "", false, false), ("i64", "i16", 0, true, "", false, false), ("i64", "i16", 80, true, "", false, false),
            ("i64", "i16", 15, true, "", false, false), ("i64", "i16", 16, true, "  t = iadd e, s\n", false, false),
            ("i64", "i8", 56, true, "  u = trunc.i16 s\n  w = uext.i64 u\n  t = iadd e, w\n", false, false),
            ("i64", "i8", 16, true, "  u = trunc.i16 s\n  w = uext.i64 u\n  t = iadd e, w\n", false, true),
        ] {
            let (ext, val) = (if signed { "sext" } else { "uext" }, if extra.is_empty() { "e" } else { "t" });
            let tail = if live { format!("  r = iadd {val}, x\n  return r") } else { format!("  return {val}") };
            let ir = format!("func @f({sty}) -> {sty} export {{\nblock0(x: {sty}):\n  k = iconst.{sty} {n}\n  s = ushr x, k\n  a = trunc.{fty} s\n  e = {ext}.{sty} a\n{extra}{tail}\n}}");
            for bmi2 in [false, true] {
                let c = lower_feats(&ir, if bmi2 { "bmi2" } else { "" });
                assert_eq!(c.insts.iter().any(|i| matches!(i, MInst::ShiftImm { op: ShOp::Ror, .. })), bmi2 && exp);
                if signed { assert!(c.insts.iter().any(|i| matches!(i, MInst::Ext { signed: true, .. }))); }
            }
        }
        let edge_ir = "func @f(i64, i64) -> i64 export {\nblock0(x: i64, cond: i64):\n  k = iconst.i64 16\n  s = ushr x, k\n  brif cond, block1, block2\nblock1:\n  a = trunc.i16 s\n  e = uext.i64 a\n  r = iadd e, x\n  return r\nblock2:\n  return s\n}";
        for (edge, size, exp) in [(false, OptSize::None, true), (true, OptSize::None, false), (false, OptSize::Size, false)] {
            let ir = if edge { edge_ir.into() } else { edge_ir.replace("  return s", "  a2 = trunc.i16 s\n  e2 = uext.i64 a2\n  return e2") };
            let mut m = forge_ir::parse::parse_module(&ir).unwrap();
            m.bodies.iter_mut().flatten().next().unwrap().opt_size = size;
            let mut c = super::super::LowerCtx::default();
            c.set_features(crate::X86Features::from_names(["bmi2"]), false, false);
            Lower { f: m.defined_funcs().next().unwrap().1, decls: &m.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert_eq!(c.insts.iter().any(|i| matches!(i, MInst::ShiftImm { op: ShOp::Ror, .. })), exp);
        }

        // Conditional stride vs arbitrary byte index.
        for (op, scale) in [("ishl", 2), ("imul", 4)] {
            let c = lower_ir(&format!("func @s(i64, i32, i32) -> i64 export {{\nblock0(p: i64, a: i32, b: i32):\n  l = icmp ult a, b\n  i = uext.i64 l\n  k = iconst.i64 {scale}\n  o = {op} i, k\n  r = iadd p, o\n  return r\n}}"));
            assert!(c.insts.iter().any(|i| matches!(i, MInst::Lea { mem: AMode::Base { disp: 4, .. }, .. })) && c.insts.iter().any(|i| matches!(i, MInst::Cmov { cc: Cc::B, .. })) && !c.insts.iter().any(|i| matches!(i, MInst::Setcc { .. })));
        }
        let c = lower_ir("func @s(i64, i8) -> i64 export {\nblock0(p: i64, byte: i8):\n  i = uext.i64 byte\n  k = iconst.i64 3\n  o = ishl i, k\n  r = iadd o, p\n  return r\n}");
        assert!(!c.insts.iter().any(|i| matches!(i, MInst::Cmov { .. })) && c.insts.iter().any(|i| matches!(i, MInst::Lea { mem: AMode::Index { shift: 3, .. }, .. })));
    }

    #[test]
    fn stack_addr_sib_scales_and_guards() {
        // Stack address + value -> 1 slot-index LEA; access -> slot-index Load; call + add; non-slot add; imm32 add.
        let body = |b: &str| format!("func @f(i64) -> i64 export {{\n  ss0 = slot 64 align 8\nblock0(i: i64):\n{b}}}");
        let check_lea = |c: &super::super::LowerCtx, off| {
            let leas: Vec<_> = c.insts.iter().filter(|i| matches!(i, MInst::Lea { .. })).collect();
            assert!(leas.len() == 1 && matches!(*leas[0], MInst::Lea { sz: Sz::Q, mem: AMode::SlotIndex { off: o, shift: 0, .. }, .. } if o == off));
            assert!(!c.insts.iter().any(|i| matches!(i, MInst::Alu { op: AluOp::Add, .. } | MInst::AluImm { op: AluOp::Add, .. })));
        };
        for (b, off) in [("  p = stack_addr ss0\n  q = iadd p, i\n  return q\n", 0), ("  p = stack_addr ss0+16\n  q = iadd i, p\n  return q\n", 16), ("  p = stack_addr ss0+16\n  n = nonnull.i64 p\n  q = iadd n, i\n  return q\n", 16), ("  p = stack_addr ss0+4000\n  q = iadd p, i\n  return q\n", 4000)] {
            check_lea(&lower_defs_first(&body(b)), off);
        }
        let c = lower_defs_first(&body("  p = stack_addr ss0\n  q = iadd p, i\n  v = load.i64 q\n  return v\n"));
        assert!(c.insts.iter().any(|i| matches!(i, MInst::Load { mem: AMode::SlotIndex { .. }, .. })) && !c.insts.iter().any(|i| matches!(i, MInst::Lea { .. })));
        let c = lower_defs_first("decl @u(i64) import\nfunc @f(i64) -> i64 export {\n  ss0 = slot 64 align 8\nblock0(i: i64):\n  p = stack_addr ss0\n  call @u(p)\n  q = iadd p, i\n  return q\n}");
        assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::StackAddr { .. })).count(), 1);
        check_lea(&c, 0);
        let c = lower_defs_first("func @f(i64, i64) -> i64 export {\nblock0(p: i64, i: i64):\n  q = iadd p, i\n  return q\n}");
        assert_eq!((c.insts.iter().filter(|i| matches!(i, MInst::Alu { op: AluOp::Add, .. })).count(), c.insts.iter().filter(|i| matches!(i, MInst::Lea { .. })).count()), (1, 0));
        let c = lower_defs_first(&body("  p = stack_addr ss0\n  c = iconst.i64 8\n  q = iadd p, c\n  return q\n"));
        assert_eq!((c.insts.iter().filter(|i| matches!(i, MInst::AluImm { op: AluOp::Add, .. })).count(), c.insts.iter().filter(|i| matches!(i, MInst::Lea { .. })).count()), (1, 0));

        // Large stack displacements use a register base.
        for disp in [i32::MAX, i32::MAX - 1, i32::MIN, i32::MIN + 1] {
            for addr in [format!("p = stack_addr ss0\n  k = iconst.i64 {disp}\n  q = iadd p, k"), format!("q = stack_addr ss0{disp:+}")] {
                let src = format!("decl @g(i64, i64, i64, i64, i64, i64, i64) import\nfunc @f(i64) -> i64 export {{\n  ss0 = slot 64 align 32\nblock0(a: i64):\n  call @g(a, a, a, a, a, a, a)\n  {addr}\n  x = load.i64 q\n  return x\n}}");
                let m = forge_ir::parse::parse_module(&src).unwrap();
                let (_, f) = m.defined_funcs().next().unwrap();
                for t in ["x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"] {
                    let cf = crate::isa(forge_codegen::Triple::parse(t).unwrap()).compile_function(&m.decls, f, &mut Default::default()).unwrap();
                    assert!(cf.code.windows(4).any(|w| w == disp.to_le_bytes()));
                }
                assert!(lower_defs_first(&src).insts.iter().any(|i| matches!(i, MInst::StackAddr { off: 0, .. })));
            }
        }

        // Wide constant bases & SIB displacement + multi-use scale folding & guards.
        for (scale, sh) in [(2, 1u8), (4, 2), (8, 3)] {
            for (op, k) in [("imul", scale), ("ishl", sh as i64)] {
                let c = lower_ir(&format!("func @f(i64, i64) -> i64 export {{\nblock0(row: i64, j: i64):\n  k = iconst.i64 {k}\n  off = {op} j, k\n  base = iconst.i64 70373039144960\n  p1 = iadd base, off\n  p2 = iadd off, row\n  a = load.i64 p1+4\n  b = load.i64 p2+16\n  r = iadd a, b\n  return r\n}}"));
                assert!(!c.insts.iter().any(|i| matches!(i, MInst::ShiftImm { .. } | MInst::AluImm { op: AluOp::Imul, .. } | MInst::Lea { .. })));
                let mut d: Vec<i32> = c.insts.iter().filter_map(|i| match *i { MInst::Load { mem: AMode::Index { shift, disp, .. }, .. } | MInst::AluMem { mem: AMode::Index { shift, disp, .. }, .. } if shift == sh => Some(disp), _ => None }).collect();
                d.sort_unstable();
                assert_eq!(d, [4, 16]);
            }
            let c2 = lower_ir(&format!("func @f(i64, i64, i64) -> i64 export {{\nblock0(p: i64, q: i64, j: i64):\n  k = iconst.i64 {scale}\n  off = imul j, k\n  a1 = iadd p, off\n  a2 = iadd q, off\n  v1 = load.i64 a1+8\n  v2 = load.i64 a2-8\n  r = iadd v1, v2\n  return r\n}}"));
            let idx: Vec<_> = c2.insts.iter().filter_map(|i| match *i { MInst::Load { mem: AMode::Index { shift, disp, .. }, .. } | MInst::AluMem { mem: AMode::Index { shift, disp, .. }, .. } => Some((shift, disp)), _ => None }).collect();
            assert_eq!(idx, [(sh, 8), (sh, -8)]);
        }
        let c = lower_ir("func @f(i64, i64, i64) -> i64 export {\nblock0(row: i64, out: i64, j: i64):\n  sh = iconst.i64 3\n  off = ishl j, sh\n  p1 = iadd row, off\n  p2 = iadd out, off\n  a = load.i64 p1\n  b = load.i64 p1+16\n  d = load.i64 p1-128\n  e = load.i64 p1+127\n  g = load.i64 p1+128\n  h = load.i64 p1-129\n  x = load.i64 p2\n  y = load.i64 p2+16\n  s1 = iadd a, b\n  s2 = iadd d, e\n  s3 = iadd g, h\n  s4 = iadd x, y\n  store s1, p2\n  store s4, p2+16\n  r1 = iadd s2, s3\n  return r1\n}");
        assert!(!c.insts.iter().any(|i| matches!(i, MInst::ShiftImm { .. } | MInst::Lea { .. })));
        let mut d: Vec<_> = c.insts.iter().filter_map(|i| match *i { MInst::Load { mem: AMode::Index { shift: 3, disp, .. }, .. } | MInst::AluMem { mem: AMode::Index { shift: 3, disp, .. }, .. } => Some(disp), _ => None }).collect();
        d.sort_unstable();
        assert_eq!(d, [-129, -128, 0, 0, 16, 16, 127, 128]);
        assert_eq!(c.insts.iter().filter_map(|i| match *i { MInst::Store { mem: AMode::Index { shift: 3, disp, .. }, .. } => Some(disp), _ => None }).collect::<Vec<_>>(), [0, 16]);

        // SIB negative guards + odd shift mul (*12) + cross-block scaled index.
        assert!(lower_ir("func @f(i64) -> i64 export {\nblock0(j: i64):\n  sh = iconst.i64 3\n  off = ishl j, sh\n  base = iconst.i64 70373039144960\n  p = iadd base, off\n  a = load.i64 p\n  r = bxor a, off\n  return r\n}").insts.iter().any(|i| matches!(i, MInst::ShiftImm { .. })));
        assert!(lower_ir("func @f(i64) -> i64 export {\nblock0(b: i64):\n  big = iconst.i64 2147483640\n  p = iadd b, big\n  v = load.i64 p+16\n  return v\n}").insts.iter().any(|i| matches!(i, MInst::AluImm { op: AluOp::Add, imm: 2147483640, .. })));
        assert!(lower_ir("func @f(i64, i64) -> i64 export {\nblock0(b: i64, idx: i64):\n  p = iadd b, idx\n  store p, p+8\n  v = load.i64 p+16\n  return v\n}").insts.iter().any(|i| matches!(i, MInst::Alu { op: AluOp::Add, .. })));
        assert!(lower_ir("func @f(i64, i64, i64) -> i64 export {\nblock0(p: i64, q: i64, j: i64):\n  sh = iconst.i64 3\n  off = ishl j, sh\n  a1 = iadd p, off\n  a2 = iadd q, off\n  v1 = load.i64 a1\n  v2 = load.i64 a2\n  s = iadd v1, v2\n  r = bxor s, off\n  return r\n}").insts.iter().any(|i| matches!(i, MInst::ShiftImm { op: ShOp::Shl, amt: 3, .. })));
        assert!(lower_ir("func @f(i64, i64, i32) -> i64 export {\nblock0(p: i64, q: i64, j: i32):\n  sh = iconst.i32 3\n  o32 = ishl j, sh\n  o64 = uext.i64 o32\n  a1 = iadd p, o64\n  a2 = iadd q, o64\n  v1 = load.i64 a1\n  v2 = load.i64 a2\n  r = iadd v1, v2\n  return r\n}").insts.iter().any(|i| matches!(i, MInst::ShiftImm { op: ShOp::Shl, sz: Sz::L, amt: 3, .. })));
        assert!(lower_ir("func @f(i32, i32, i32) -> i32 export {\nblock0(x: i32, y: i32, j: i32):\n  sh = iconst.i32 3\n  off = ishl j, sh\n  a1 = iadd x, off\n  a2 = iadd y, off\n  r = bxor a1, a2\n  return r\n}").insts.iter().any(|i| matches!(i, MInst::ShiftImm { op: ShOp::Shl, sz: Sz::L, amt: 3, .. })));
        let odd = lower_ir("func @f(i64, i64) -> i32 export {\nblock0(b: i64, idx: i64):\n  k12 = iconst.i64 12\n  off = imul idx, k12\n  p = iadd b, off\n  a = load.i32 p\n  b2 = load.i32 p+4\n  r = iadd a, b2\n  return r\n}");
        assert!(!odd.insts.iter().any(|i| matches!(i, MInst::ShiftImm { op: ShOp::Shl, .. })) && odd.insts.iter().any(|i| matches!(i, MInst::Lea { mem: AMode::Index { shift: 1, .. }, .. })));
        let xb = lower_ir("func @f(i64, i64, i64) -> i64 export {\nblock0(b: i64, idx: i64, fl: i64):\n  k2 = iconst.i64 2\n  off = ishl idx, k2\n  p1 = iadd b, off\n  v1 = load.i32 p1\n  brif fl, block1, block2\nblock1:\n  p2 = iadd b, off\n  store v1, p2+4\n  return idx\nblock2:\n  return idx\n}");
        assert_eq!(xb.insts.iter().filter(|i| matches!(i, MInst::Load { mem: AMode::Index { shift: 2, .. }, .. } | MInst::Store { mem: AMode::Index { shift: 2, .. }, .. })).count(), 2);
    }

    #[test]
    fn high_bit_masks_tags_finite_cmp_extracts_and_bitcast_stores() {
        // Shifted high-bit mask, store barrier, and logical shift zero check.
        let ir = "func @f(i64) -> i8 export {\nblock0(x: i64):\n  n = iconst.i64 62\n  k = iconst.i64 2\n  z = iconst.i64 0\n  y = ushr x, n\n  m = band y, k\n  c = icmp ne m, z\n  return c\n}";
        let c = lower_ir(ir);
        assert!(!c.insts.iter().any(|i| matches!(i, MInst::ShiftImm { .. })) && c.insts.iter().any(|i| matches!(i, MInst::Test { sz: Sz::Q, .. })));
        let c = lower_ir(&ir.replace("block0(x: i64):", "block0(p: i64):\n  x = load.i64 notrap p"));
        assert!(!c.insts.iter().any(|i| matches!(i, MInst::ShiftImm { .. } | MInst::Load { .. })) && c.insts.iter().any(|i| matches!(i, MInst::TestMemImm { sz: Sz::B, mem: AMode::Base { disp: 7, .. }, imm: 128 })));
        let tr = lower_ir(&ir.replace("block0(x: i64):", "block0(p: i64):\n  x = load.i64 p"));
        assert!(tr.insts.iter().any(|i| matches!(i, MInst::CmpMemImm { sz: Sz::Q, mem: AMode::Base { disp: 0, .. }, imm: 0 })) && !tr.insts.iter().any(|i| matches!(i, MInst::TestMemImm { .. } | MInst::ShiftImm { .. })));
        let sb = lower_ir("func @f(i64, i64) -> i8 export {\nblock0(p: i64, v: i64):\n  x = load.i64 p\n  n = iconst.i64 56\n  k = iconst.i64 160\n  z = iconst.i64 0\n  y = ushr x, n\n  m = band y, k\n  store v, p\n  c = icmp ne m, z\n  return c\n}");
        assert!(sb.insts.iter().any(|i| matches!(i, MInst::Load { .. })) && !sb.insts.iter().any(|i| matches!(i, MInst::TestMemImm { .. })));

        let lsh = "func @f(i64) -> i8 export {\nblock0(x: i64):\n  n = iconst.i64 48\n  z = iconst.i64 0\n  y = ushr x, n\n  c = icmp ne y, z\n  return c\n}";
        let c = lower_ir(&lsh.replace("block0(x: i64):", "block0(p: i64):\n  x = load.i64 notrap p"));
        assert!(!c.insts.iter().any(|i| matches!(i, MInst::ShiftImm { .. } | MInst::Load { .. })) && c.insts.iter().any(|i| matches!(i, MInst::TestMemImm { sz: Sz::W, mem: AMode::Base { disp: 6, .. }, imm: 65535 })));
        let tr = lower_ir(&lsh.replace("block0(x: i64):", "block0(p: i64):\n  x = load.i64 p"));
        assert!(tr.insts.iter().any(|i| matches!(i, MInst::Load { op: LoadOp::Q64, .. })) && !tr.insts.iter().any(|i| matches!(i, MInst::TestMemImm { sz: Sz::W, .. })));
        let hi = lower_ir(&lsh.replace("i64 48", "i64 28").replace("block0(x: i64):", "block0(a: i64):\n  q = trunc.i32 a\n  x = uext.i64 q"));
        assert!(!hi.insts.iter().any(|i| matches!(i, MInst::ShiftImm { .. })) && hi.insts.iter().any(|i| matches!(i, MInst::TestImm { sz: Sz::L, imm, .. } if *imm as u32 == 0xf000_0000)));
        assert!(lower_ir(&lsh.replace("i64 48", "i64 63")).insts.iter().any(|i| matches!(i, MInst::Test { sz: Sz::Q, .. })));
        assert!(!lower_ir(&lsh.replace("i64 48", "i64 64")).insts.iter().any(|i| matches!(i, MInst::TestImm { .. })));

        // High tag + guarded payload share a rotate.
        let tag_ir = "func @t(i64) -> i64 export {\nblock0(x: i64):\n  n = iconst.i64 48\n  tag = ushr x, n\n  k = iconst.i64 65532\n  ok = icmp eq tag, k\n  brif ok, block1, block2\nblock1:\n  m = iconst.i64 281474976710655\n  p = band x, m\n  v = load.i64 p+16\n  return v\nblock2:\n  return x\n}";
        let inv = tag_ir.replace("eq tag, k", "ne k, tag").replace("block1, block2", "block2, block1").replace("band x, m", "band m, x");
        for (src, exp) in [(tag_ir, Cc::E), (inv.as_str(), Cc::Ne)] {
            let c = lower_ir(src);
            let blk = |i: usize| &c.insts[c.mblocks[i].start as usize..c.mblocks[i].end as usize];
            let [.., MInst::ShiftImm { op: ShOp::Rol, sz: Sz::Q, rd, amt: 16, .. }, MInst::CmpImm { sz: Sz::W, rn, imm: 65532 }, MInst::CondBr { cc, .. }] = blk(0) else { panic!("{:?}", c.insts); };
            assert!(*cc == exp && rd == rn && matches!(blk(1), [MInst::ShiftImm { op: ShOp::Shr, sz: Sz::Q, rn, amt: 16, .. }, MInst::Load { .. }, ..] if rn == rd));
        }
        for bad in [tag_ir.replace("65532", "65536"), tag_ir.replace("281474976710655", "281474976710654"), tag_ir.replace("band x, m", "band k, m"), tag_ir.replace("return v", "r = iadd v, m\n  return r"), tag_ir.replace("return v", "r = iadd v, p\n  return r"), tag_ir.replace("return x", "return tag"), tag_ir.replace("block1, block2", "block2, block1"), tag_ir.replace("return x", "jump block1")] {
            assert!(!lower_ir(&bad).insts.iter().any(|i| matches!(i, MInst::ShiftImm { op: ShOp::Rol, .. })));
        }

        // Cond flags load fold, finite compare, scalar bitcast stores, narrow load uext, lane extract zero-ext.
        let cf = lower_ir("func @f(i64) -> i64 export {\nblock0(p: i64):\n  v = load.i8 p+4\n  brif v, block1, block2\nblock1:\n  a = iconst.i64 1\n  return a\nblock2:\n  b = iconst.i64 0\n  return b\n}");
        assert!(cf.insts.iter().any(|i| matches!(i, MInst::CmpMemImm { sz: Sz::B, imm: 0, .. })) && !cf.insts.iter().any(|i| matches!(i, MInst::Load { .. })));

        for (ty, inf, lim) in [("f32", "0x7f800000", 0xff00_0000u32), ("f64", "0x7ff0000000000000", 0xffe0_0000u32)] {
            for (cc, args) in [("lt", "abs, inf"), ("gt", "inf, abs")] {
                for br in [false, true] {
                    let ret = if br { "brif cmp, block1, block2\nblock1:\n  y = iconst.i8 1\n  return y\nblock2:\n  n = iconst.i8 0\n  return n" } else { "return cmp" };
                    let c = lower_feats(&format!("func @f({ty}) -> i8 export target_features \"avx2\" {{\nblock0(x: {ty}):\n  abs = fabs.{ty} x\n  inf = fconst.{ty} {inf}\n  cmp = fcmp {cc} {args}\n  {ret}\n}}"), "avx2");
                    assert!(c.insts.iter().any(|i| matches!(i, MInst::CmpImm { sz: Sz::L, imm, .. } if *imm == lim as i32)) && !c.insts.iter().any(|i| matches!(i, MInst::FCmp { .. } | MInst::FCmpMem { .. } | MInst::FConst { .. })));
                    assert!(if ty == "f64" { c.insts.iter().any(|i| matches!(i, MInst::VExtr { size: 2, lane: 1, .. })) } else { c.insts.iter().any(|i| matches!(i, MInst::XmmToGpr { sz: Sz::L, .. })) });
                }
            }
        }
        let fin = "func @f(f64) -> i8 export target_features \"avx2\" {\nblock0(x: f64):\n  abs = fabs.f64 x\n  inf = fconst.f64 0x7ff0000000000000\n  cmp = fcmp lt abs, inf\n  return cmp\n}";
        for neg in [fin.replace(" target_features \"avx2\"", ""), fin.replace("fcmp lt", "fcmp le"), fin.replace("0x7ff0000000000000", "0x7fefffffffffffff"), fin.replace("-> i8 export", "-> i8, f64 export").replace("return cmp", "return cmp, abs"), fin.replace("  abs = fabs.f64 x", "  sum = fadd x, x\n  abs = fabs.f64 sum")] {
            assert!(lower_feats(&neg, if neg.contains("avx2") { "avx2" } else { "" }).insts.iter().any(|i| matches!(i, MInst::FCmp { .. } | MInst::FCmpMem { .. })));
        }

        for (src, dst, exp) in [("f32", "i32", StoreOp::F32), ("f64", "i64", StoreOp::F64), ("i32", "f32", StoreOp::L32), ("i64", "f64", StoreOp::Q64)] {
            for (fl, single) in [("", true), ("volatile ", true), ("", false)] {
                let c = lower_ir(&format!("func @f(i64, {src}){} export {{\nblock0(p: i64, arg: {src}):\n  v = bitcast.{dst} arg\n  store {fl}v, p\n  return{}\n}}", if single { String::new() } else { format!(" -> {dst}") }, if single { "" } else { " v" }));
                let folded = fl.is_empty() && single;
                assert_eq!(c.insts.iter().any(|i| matches!(i, MInst::XmmToGpr { .. } | MInst::GprToXmm { .. })), !folded);
                if folded { assert!(c.insts.iter().any(|i| matches!(i, MInst::Store { op, .. } if *op == exp))); }
            }
        }

        assert!(!lower_ir("func @f(i64, i64) -> i64 export {\nblock0(p: i64, acc: i64):\n  b = load.i8 p\n  e = uext.i64 b\n  s = iadd acc, e\n  z = iconst.i64 0\n  r = select b, s, z\n  return r\n}").insts.iter().any(|i| matches!(i, MInst::Ext { .. })));
        for (shape, ty, size) in [("i8x16", "i8", 0), ("i16x8", "i16", 1), ("i32x4", "i32", 2)] {
            for feat in ["sse2", "sse4.1", "avx2"] {
                if feat == "sse2" && size != 1 { continue; }
                let d = lower_ir(&format!("func @f(v128) -> i64 export target_features \"{feat}\" {{\nblock0(v: v128):\n  a = extractlane.{shape} v, 1\n  b = uext.i64 a\n  return b\n}}"));
                assert!(d.insts.iter().any(|i| matches!(i, MInst::VExtr { size: s, .. } if *s == size)) && !d.insts.iter().any(|i| matches!(i, MInst::Ext { .. })) && d.alias.iter().any(|&a| a != super::super::NONE));
                let mu = lower_ir(&format!("func @f(v128, i64) -> i64 export target_features \"{feat}\" {{\nblock0(v: v128, acc: i64):\n  a = extractlane.{shape} v, 1\n  b = uext.i64 a\n  s = iadd acc, b\n  z = iconst.i64 0\n  r = select a, s, z\n  return r\n}}"));
                assert!(!mu.insts.iter().any(|i| matches!(i, MInst::Ext { .. })) && mu.alias.iter().any(|&a| a != super::super::NONE));
                let join = format!("func @f(v128, i32, {ty}) -> i64 export target_features \"{feat}\" {{\nblock0(v: v128, cond: i32, raw: {ty}):\n  a = extractlane.{shape} v, 1\n  brif cond, block1, block2\nblock1:\n  b = extractlane.{shape} v, 2\n  jump block3(b)\nblock2:\n  jump block3(a)\nblock3(x: {ty}):\n  r = uext.i64 x\n  return r\n}}");
                assert!(!lower_ir(&join).insts.iter().any(|i| matches!(i, MInst::Ext { .. })));
                assert!(lower_ir(&join.replace("jump block3(b)", "jump block3(raw)")).insts.iter().any(|i| matches!(i, MInst::Ext { signed: false, .. })));
                assert!(lower_ir(&join.replace("uext.i64", "sext.i64")).insts.iter().any(|i| matches!(i, MInst::Ext { signed: true, .. })));
            }
        }
    }

    #[test]
    fn f64x2_vpclmulqdq_f16c_and_win64_byval() {
        let c = lower_ir("func @f(f64, v128) -> f64 export {\nblock0(s: f64, v: v128):\n  sp = splat.f64x2 s\n  sum = vfadd.f64x2 sp, v\n  hi = extractlane.f64x2 sum, 1\n  return hi\n}");
        assert!(c.insts.iter().filter(|i| matches!(i, MInst::VUn { op: sse::MOVDDUP, .. })).count() == 1 && c.insts.iter().filter(|i| matches!(i, MInst::VExtrHiF64 { .. })).count() == 1 && !c.insts.iter().any(|i| matches!(i, MInst::VUnImm { op: sse::PSHUFD, .. })));

        // vpclmulqdq_256 selector masking & feature gating.
        for (suf, sel) in [(0x00u8, 0x00u8), (0x01, 0x01), (0x10, 0x10), (0x11, 0x11), (0xee, 0x00), (0xef, 0x01), (0xfe, 0x10), (0xff, 0x11)] {
            let ir = format!("decl @__forge_x86_vpclmulqdq_256_{suf}(v256, v256) -> v256 import\nfunc @t(v256, v256) -> v256 export {{\nblock0(x: v256, y: v256):\n  r = call @__forge_x86_vpclmulqdq_256_{suf}(x, y)\n  return r\n}}");
            let m = forge_ir::parse::parse_module(&ir).unwrap();
            let (_, f) = m.defined_funcs().next().unwrap();
            let mut c = super::super::LowerCtx { avx: true, vpclmulqdq: true, ymm: true, ..Default::default() };
            Lower { f, decls: &m.decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls && c.insts.iter().filter_map(|i| match i { MInst::VAluImm { op, wide: true, rn, rm, imm, .. } if *op == sse::PCLMULQDQ => Some((*imm, rn != rm)), _ => None }).collect::<Vec<_>>() == [(sel, true)]);
            for (avx, avx2) in [(true, true), (true, false), (false, false)] {
                let mut bad = super::super::LowerCtx { avx, avx2, ymm: avx, ..Default::default() };
                assert!(matches!(Lower { f, decls: &m.decls, c: &mut bad, darwin: true, cur_block: 0, cur_pos: 0 }.run(), Err(CodegenError::Unsupported(_))));
            }
        }

        // F16C extend/truncate load folding & rounding immediates.
        let low_f16c = |ir: &str| {
            let m = forge_ir::parse::parse_module(ir).unwrap();
            let (_, f) = m.defined_funcs().next().unwrap();
            let mut c = super::super::LowerCtx { avx: true, f16c: true, ymm: f.uses_v256(), ..Default::default() };
            Lower { f, decls: &m.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls);
            c.insts
        };
        let ext = |ty: &str, body: &str| {
            let w = if ty == "v256" { 256 } else { 128 };
            low_f16c(&format!("decl @__forge_x86_vcvtph2ps_{w}(v128) -> {ty} import nounwind\nfunc @f(i64, i64, f64) -> {ty} export {{\nblock0(p: i64, n: i64, d: f64):\n{body}\n  r = call @__forge_x86_vcvtph2ps_{w}(h)\n  return r\n}}"))
        };
        let i = ext("v128", "  x = load.f64 p+8\n  h = splat.f64x2 x");
        assert!(i.iter().any(|i| matches!(i, MInst::VUnMem { op: sse::VCVTPH2PS, mem: AMode::Base { disp: 8, .. }, .. })) && !i.iter().any(|i| matches!(i, MInst::VUn { op: sse::MOVDDUP, .. })));
        for b in ["  h = load.v128 p+8", "  x = load.v128 p+8\n  l = extractlane.i64x2 x, 0\n  h = splat.i64x2 l"] {
            assert!(ext("v128", b).iter().any(|i| matches!(i, MInst::VUnMem { op: sse::VCVTPH2PS, mem: AMode::Base { disp: 8, .. }, .. })));
        }
        assert!(ext("v256", "  h = load.v128 p+16").iter().any(|i| matches!(i, MInst::VUnMem { op: sse::VCVTPH2PS, wide: true, mem: AMode::Base { disp: 16, .. }, .. })));
        assert!(ext("v128", "  h = load.v128 volatile p").iter().any(|i| matches!(i, MInst::VUn { op: sse::VCVTPH2PS, .. })));
        let st = ext("v128", "  x = load.f64 p\n  store n, p\n  h = splat.f64x2 x");
        assert!(st.iter().any(|i| matches!(i, MInst::VUn { op: sse::VCVTPH2PS, .. })) && st.iter().any(|i| matches!(i, MInst::Load { .. })));
        for b in ["  h = splat.f64x2 d", "  h = splat.i64x2 n"] {
            let i = ext("v128", b);
            assert!(i.iter().filter(|i| matches!(i, MInst::VUn { op: sse::VCVTPH2PS, .. })).count() == 1 && !i.iter().any(|i| matches!(i, MInst::VUn { op: sse::MOVDDUP, .. })));
        }
        for (ty, w) in [("v128", 128), ("v256", 256)] {
            for r in [0u8, 1, 2, 3, 4, 8, 255] {
                let i = low_f16c(&format!("decl @__forge_x86_vcvtps2ph_{w}_{r}({ty}) -> v128 import nounwind\nfunc @f({ty}) -> v128 export {{\nblock0(x: {ty}):\n  r = call @__forge_x86_vcvtps2ph_{w}_{r}(x)\n  return r\n}}"));
                assert_eq!(i.iter().filter_map(|i| match i { MInst::Vcvtps2ph { wide, imm, .. } => Some((*wide, *imm)), _ => None }).collect::<Vec<_>>(), [(w == 256, r)]);
            }
        }

        // Win64 byval: copy to 16-byte aligned scratch slot, stack-arg const ptr still copies, never tail-called.
        let run_byval = |callee_params: &[AbiParam], caller_params: &[Type], tail: bool, const_last: bool| {
            let mut decls = ModuleDecls::default();
            let mut sig = Signature::new(&[], &[Type::I64]);
            sig.params = callee_params.to_vec();
            let callee = decls.declare_func("fill", sig, forge_ir::Linkage::Import);
            let mut f = Function::new("wrap", Signature::new(caller_params, &[Type::I64]));
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let e = b.create_block();
            let ps: Vec<Value> = caller_params.iter().map(|&ty| b.append_block_param(e, ty)).collect();
            b.switch_to_block(e);
            let mut args: Vec<Value> = (0..callee_params.len()).map(|i| ps[i.min(ps.len() - 1)]).collect();
            if const_last { *args.last_mut().unwrap() = b.iconst(Type::PTR, 4096); }
            let call = b.call(callee, &args, &[Type::I64]);
            let r = b.func.result(call, 0);
            let out = if tail { r } else { let one = b.iconst(Type::I64, 1); b.iadd(r, one) };
            b.ret(&[out]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx { win64: true, ..Default::default() };
            Lower { f: &f, decls: &decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
            c
        };
        let bv = |size, align| AbiParam { ty: Type::PTR, ext: ArgExt::None, purpose: ArgPurpose::ByVal { size, align } };
        let gp = AbiParam { ty: Type::I64, ext: ArgExt::None, purpose: ArgPurpose::Normal };
        let c1 = run_byval(&[bv(16, 16), gp], &[Type::I64], false, false);
        let (dst, src, len) = c1.insts.iter().find_map(|i| match i { MInst::MemInline { kind: MemKind::Copy, dst, src, len } => Some((*dst, *src, *len)), _ => None }).unwrap();
        let mov = |p| c1.insts.iter().find_map(|i| match i { MInst::Mov { rd, rm } if *rd == rr(p) => Some(*rm), _ => None });
        let is_slot0 = |r| c1.insts.iter().any(|i| matches!(i, MInst::Lea { rd, mem: AMode::Slot { slot: 0, off: 0 }, .. } if *rd == r));
        assert!(len == 16 && is_slot0(dst) && is_slot0(mov(RCX).unwrap()) && mov(RDX) == Some(src));

        let c2 = run_byval(&[gp, gp, gp, gp, bv(24, 4)], &[Type::I64], false, true);
        assert!(c2.extra_slots == [(24, 16)] && c2.insts.iter().any(|i| matches!(i, MInst::MemInline { kind: MemKind::Copy, len: 24, .. })) && !c2.insts.iter().any(|i| matches!(i, MInst::StoreImm { imm: 4096, mem: AMode::OutArg { off: 32 }, .. })));
        assert_eq!(run_byval(&[bv(24, 4), bv(200, 8)], &[Type::PTR, Type::PTR], false, false).extra_slots, [(24, 16), (200, 16)]);
        let c4 = run_byval(&[bv(8, 8)], &[Type::I64], true, false);
        assert!(!c4.insts.iter().any(|i| matches!(i, MInst::TailCall { .. } | MInst::TailCallInd { .. })) && c4.insts.iter().any(|i| matches!(i, MInst::Call { .. })));
    }

    #[test]
    fn switch_elf_calls_inline_memops_and_pair_copy() {
        use forge_codegen::{RelocKind, Triple};
        // Full-domain i8 switch -> 256-entry JumpTable without bounds check.
        let cases: Vec<_> = (0u8..=255).map(|k| format!("{k}: block{}", if k < 25 || k == 255 { (k % 5) + 1 } else { 6 })).collect();
        let arms: String = (1..=6).map(|k| format!("block{k}:\n  r{k} = iconst.i64 {k}\n  store r{k}, p+{}\n  return r{k}\n", (k - 1) * 8)).collect();
        let sw = lower_ir(&format!("func @sw(i8, i64) -> i64 export {{\nblock0(x: i8, p: i64):\n  switch x, block6 [{}]\n{arms}}}", cases.join(", ")));
        assert!(sw.insts.iter().any(|i| matches!(i, MInst::JumpTable { len: 256, .. })) && !sw.insts.iter().any(|i| matches!(i, MInst::CondBr { cc: Cc::A, .. })));

        // ELF rel32 vs GOT call policy.
        let isa = crate::isa(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
        let compile_elf = |ir: &str, drop_glue: Option<&str>| {
            let mut m = forge_ir::parse::parse_module(ir).unwrap();
            if let Some(nm) = drop_glue { let id = m.decls.func_by_name(nm).unwrap(); m.decls.funcs[id.index()].drop_glue = true; }
            let id = m.decls.func_by_name("caller").unwrap();
            isa.compile_function(&m.decls, m.bodies[id.index()].as_ref().unwrap(), &mut Default::default()).unwrap()
        };
        let check_relocs = |cf: &forge_codegen::CompiledFunction, kind: RelocKind| {
            assert!(!cf.relocs.is_empty());
            for r in &cf.relocs {
                assert_eq!(r.kind, kind);
                let at = r.offset as usize;
                if kind == RelocKind::X86CallPc32 { assert!(matches!(cf.code[at - 1], 0xe8 | 0xe9)); }
                else { assert!(matches!(cf.code[at - 2..at], [0xff, 0x15 | 0x25])); }
            }
        };
        let cf1 = compile_elf("decl @_RNvNtCscore9panicking5panic(i64) -> i64 import\ndecl @_ZN4core9panicking5panic17h0123456789abcdefE(i64) -> i64 import\ndecl @__rust_alloc(i64) -> i64 import\ndecl @__rdl_dealloc(i64) -> i64 import\ndecl @__rg_realloc(i64) -> i64 import\ndecl @rust_begin_unwind(i64) -> i64 import\ndecl @_Unwind_Resume(i64) -> i64 import\ndecl @cold_ext(i64) -> i64 import cold\ndecl @noreturn_ext(i64) import noreturn\nfunc @local_fn(i64) -> i64 local {\nblock0(x: i64):\n  return x\n}\nfunc @export_fn(i64) -> i64 export {\nblock0(x: i64):\n  return x\n}\nfunc @caller(i64) -> i64 export {\nblock0(x: i64):\n  a = call @local_fn(x)\n  b = call @export_fn(a)\n  c = call @_RNvNtCscore9panicking5panic(b)\n  d = call @_ZN4core9panicking5panic17h0123456789abcdefE(c)\n  e = call @__rust_alloc(d)\n  f = call @__rdl_dealloc(e)\n  g = call @__rg_realloc(f)\n  h = call @rust_begin_unwind(g)\n  i = call @_Unwind_Resume(h)\n  j = call @cold_ext(i)\n  z = iconst.i64 0\n  cond = icmp eq j, z\n  brif cond, block1, block2\nblock1:\n  call @noreturn_ext(j)\n  trap\nblock2:\n  r = call @_RNvNtCscore9panicking5panic(j)\n  return r\n}", None);
        assert_eq!(cf1.relocs.len(), 12);
        check_relocs(&cf1, RelocKind::X86CallPc32);
        for (ir, drop, kind) in [
            ("decl @malloc(i64) -> i64 import\nfunc @caller(i64, i64) -> i64 export {\nblock0(fl: i64, n: i64):\n  z = iconst.i64 0\n  c = icmp ne fl, z\n  brif c, block1, block2\nblock1: cold\n  p = call @malloc(n)\n  return p\nblock2:\n  return n\n}", None, RelocKind::X86CallPc32),
            ("decl @malloc(i64) -> i64 import\nfunc @caller(i64) -> i64 export cold {\nblock0(n: i64):\n  p = call @malloc(n)\n  return p\n}", None, RelocKind::X86CallPc32),
            ("decl @malloc(i64) -> i64 import\nfunc @caller(i64) -> i64 export {\n  opt_size s\nblock0(n: i64):\n  p = call @malloc(n)\n  return p\n}", None, RelocKind::X86CallPc32),
            ("func @caller(i128, i128) -> i128 export {\nblock0(a: i128, b: i128):\n  q = udiv a, b\n  return q\n}", None, RelocKind::X86CallPc32),
            ("decl @malloc(i64) -> i64 import\ndecl @free(i64) import\nfunc @caller(i64, i64, i64) export {\nblock0(src: i64, n: i64, u: i64):\n  dst = call @malloc(n)\n  memcpy dst, src, n\n  call @free(dst)\n  return\n}", None, RelocKind::X86GotPcRel32),
            ("func @caller(i64, i64, i64, i64) export {\nblock0(fl: i64, d: i64, s: i64, n: i64):\n  z = iconst.i64 0\n  c = icmp ne fl, z\n  brif c, block1, block2\nblock1: cold\n  memcpy d, s, n\n  return\nblock2:\n  return\n}", None, RelocKind::X86CallPc32),
            ("decl @custom_drop(i64) import\nfunc @caller(i64) export {\nblock0(p: i64):\n  call @custom_drop(p)\n  return\n}", Some("custom_drop"), RelocKind::X86CallPc32),
        ] { check_relocs(&compile_elf(ir, drop), kind); }

        // SSE2 movups inline memcpy/memmove & indexed/displaced folding.
        for (len, v128s, q64s) in [(16u32, 1usize, 0usize), (24, 1, 1), (32, 2, 0), (40, 2, 1), (48, 3, 0), (56, 3, 1), (112, 7, 0)] {
            let src = format!("func @f(i64, i64) export {{\nblock0(dst: i64, src: i64):\n  n = iconst.i64 {len}\n  memcpy dst, src, n\n  return\n}}");
            let c = lower_ir(&src);
            let want_v: Vec<i32> = (0..v128s as i32).map(|i| i * 16).collect();
            let want_q: Vec<i32> = if q64s == 1 { vec![v128s as i32 * 16] } else { vec![] };
            assert_eq!(c.insts.iter().filter_map(|i| match *i { MInst::Load { op: LoadOp::V128, mem: AMode::Base { disp, .. }, .. } => Some(disp), _ => None }).collect::<Vec<_>>(), want_v);
            assert_eq!(c.insts.iter().filter_map(|i| match *i { MInst::Load { op: LoadOp::Q64, mem: AMode::Base { disp, .. }, .. } => Some(disp), _ => None }).collect::<Vec<_>>(), want_q);
            assert_eq!(c.insts.iter().filter_map(|i| match *i { MInst::Store { op: StoreOp::Q64, mem: AMode::Base { disp, .. }, .. } => Some(disp), _ => None }).collect::<Vec<_>>(), want_q);
            let m = forge_ir::parse::parse_module(&src).unwrap();
            let cf = isa.compile_function(&m.decls, m.bodies[0].as_ref().unwrap(), &mut Default::default()).unwrap();
            assert!(cf.relocs.is_empty() && !cf.code.contains(&0xc4) && !cf.code.contains(&0xc5));
            assert_eq!((cf.code.windows(2).filter(|w| *w == [0x0f, 0x10]).count(), cf.code.windows(2).filter(|w| *w == [0x0f, 0x11]).count()), (v128s, v128s));
        }
        for (len, v128s, q64s) in [(24u32, 1usize, 1usize), (32, 2, 0), (40, 2, 1), (48, 3, 0), (56, 3, 1), (64, 4, 0)] {
            let src = format!("func @f(i64, i64) export {{\nblock0(dst: i64, src: i64):\n  n = iconst.i64 {len}\n  memmove dst, src, n\n  return\n}}");
            let c = lower_ir(&src);
            let (mut vl, mut vs, mut ql, mut qs) = (0, 0, 0, 0);
            for mi in &c.insts {
                match mi { MInst::Load { op: LoadOp::V128, .. } => { assert_eq!(vs + qs, 0); vl += 1; } MInst::Load { op: LoadOp::Q64, .. } => { assert_eq!(vs + qs, 0); ql += 1; } MInst::Store { op: StoreOp::V128, .. } => vs += 1, MInst::Store { op: StoreOp::Q64, .. } => qs += 1, _ => {} }
            }
            assert_eq!((vl, vs, ql, qs), (v128s, v128s, q64s, q64s));
            let m = forge_ir::parse::parse_module(&src).unwrap();
            assert!(isa.compile_function(&m.decls, m.bodies[0].as_ref().unwrap(), &mut Default::default()).unwrap().relocs.is_empty());
        }
        for len in [16u32, 24, 32, 48] {
            let ci = lower_ir(&format!("func @f(i64, i64, i64, i64) export {{\nblock0(d: i64, s: i64, di: i64, si: i64):\n  dp = iadd d, di\n  sp = iadd s, si\n  n = iconst.i64 {len}\n  memcpy dp, sp, n\n  return\n}}"));
            let chunks = (len / 16 + u32::from(len % 16 == 8)) as usize;
            assert!(!ci.insts.iter().any(|i| matches!(i, MInst::Alu { op: AluOp::Add, .. } | MInst::AluImm { op: AluOp::Add, .. })));
            assert_eq!((ci.insts.iter().filter(|i| matches!(i, MInst::Load { mem: AMode::Index { .. }, .. })).count(), ci.insts.iter().filter(|i| matches!(i, MInst::Store { mem: AMode::Index { .. }, .. })).count()), (chunks, chunks));
            let cd = lower_ir(&format!("func @f(i64, i64) export {{\nblock0(d: i64, s: i64):\n  c8 = iconst.i64 8\n  c16 = iconst.i64 16\n  dp = iadd d, c8\n  sp = iadd s, c16\n  n = iconst.i64 {len}\n  memcpy dp, sp, n\n  return\n}}"));
            assert!(!cd.insts.iter().any(|i| matches!(i, MInst::Alu { op: AluOp::Add, .. } | MInst::AluImm { op: AluOp::Add, .. })) && cd.insts.iter().any(|i| matches!(i, MInst::Load { op: LoadOp::V128, mem: AMode::Base { disp: 16, .. }, .. })) && cd.insts.iter().any(|i| matches!(i, MInst::Store { op: StoreOp::V128, mem: AMode::Base { disp: 8, .. }, .. })));
        }

        // pair_copy STLF guards, volatile guard, disjoint tag store interleaving, colored stack slots.
        for bad in [
            "func @f(i64, i64, i64, i64) export {\nblock0(d: i64, s: i64, a: i64, b: i64):\n  store a, s\n  store b, s+8\n  v0 = load.i64 s\n  v1 = load.i64 s+8\n  store v0, d\n  store v1, d+8\n  return\n}",
            "func @f(i64, i32, i64, i64, i8) export {\n  ss0 = slot 24 align 8\nblock0(d: i64, c: i32, a: i64, b: i64, tag: i8):\n  p = stack_addr ss0\n  brif c, block1, block2\nblock1:\n  store a, p+8\n  store b, p+16\n  jump block3\nblock2:\n  z = iconst.i64 0\n  store z, p+8\n  store z, p+16\n  jump block3\nblock3:\n  v0 = load.i64 notrap p+8\n  v1 = load.i64 notrap p+16\n  store tag, d\n  store v0, d+8\n  store v1, d+16\n  return\n}",
            "func @f(i64, i64) export {\nblock0(d: i64, s: i64):\n  a = load.i64 volatile s\n  b = load.i64 volatile s+8\n  store volatile a, d\n  store volatile b, d+8\n  return\n}",
        ] { assert!(!lower_ir(bad).insts.iter().any(|i| matches!(i, MInst::Load { op: LoadOp::V128, .. } | MInst::Store { op: StoreOp::V128, .. }))); }
        let cu = lower_ir("func @f(i64, i64, i64, i32) export {\nblock0(d: i64, s: i64, o: i64, a: i32):\n  store a, o\n  v0 = load.i64 s\n  v1 = load.i64 s+8\n  store v0, d\n  store v1, d+8\n  return\n}");
        assert!(cu.insts.iter().any(|i| matches!(i, MInst::Load { op: LoadOp::V128, .. })) && cu.insts.iter().any(|i| matches!(i, MInst::Store { op: StoreOp::V128, .. })));

        let loads: String = (0..14).map(|i| format!("  v{i} = load.i64 notrap p+{}\n", (i + 1) * 8)).collect();
        let stores: String = (0..14).map(|i| format!("  store v{i}, dst+{}\n", (i + 1) * 8)).collect();
        let ct = lower_ir(&format!("func @f(i64) export {{\n  ss0 = slot 120 align 8\nblock0(dst: i64):\n  p = stack_addr ss0\n  tag = load.i8 notrap p\n{loads}  store tag, dst\n{stores}  return\n}}"));
        assert_eq!((ct.insts.iter().filter(|i| matches!(i, MInst::Load { op: LoadOp::V128, .. })).count(), ct.insts.iter().filter(|i| matches!(i, MInst::Store { op: StoreOp::V128, .. })).count()), (7, 7));
        let (mut seen_l, mut interleaved) = (0usize, false);
        for mi in &ct.insts { match mi { MInst::Load { op: LoadOp::V128, .. } => seen_l += 1, MInst::Store { op: StoreOp::V128, .. } if seen_l == 1 => interleaved = true, _ => {} } }
        assert!(interleaved);

        let cs = lower_ir("func @f(i64, i64) export {\n  ss0 = slot 16 align 8\n  ss1 = slot 16 align 8\nblock0(d: i64, init: i64):\n  a = stack_addr ss0\n  x = stack_addr ss1\n  i0 = load.i64 init\n  i1 = load.i64 init+8\n  store i0, a\n  store i1, a+8\n  v0 = load.i64 notrap a\n  v1 = load.i64 notrap a+8\n  t = iconst.i64 153\n  store t, x\n  store v0, d\n  store v1, d+8\n  r = load.i64 notrap x\n  store r, d+16\n  return\n}");
        let st1 = cs.insts.iter().position(|mi| matches!(mi, MInst::Store { mem: AMode::Slot { slot: 1, .. }, .. } | MInst::StoreImm { mem: AMode::Slot { slot: 1, .. }, .. })).unwrap();
        assert!(!cs.insts[st1..].iter().any(|mi| matches!(mi, MInst::Load { mem: AMode::Slot { slot: 0, .. }, .. })));

        let ch = lower_ir("func @f(i64, i64) export {\n  ss0 = slot 32 align 16\n  ss1 = slot 48 align 16\nblock0(d: i64, init: i64):\n  a = stack_addr ss0\n  b = stack_addr ss1\n  i0 = load.i64 init\n  i1 = load.i64 init+8\n  i2 = load.i64 init+16\n  i3 = load.i64 init+24\n  store i0, a\n  store i1, a+8\n  store i2, a+16\n  store i3, a+24\n  v0 = load.i64 notrap a\n  v1 = load.i64 notrap a+8\n  v2 = load.i64 notrap a+16\n  v3 = load.i64 notrap a+24\n  store v0, b+8\n  store v1, b+16\n  store v2, b+24\n  store v3, b+32\n  w0 = load.i64 notrap b+8\n  store w0, d\n  w1 = load.i64 notrap b+16\n  store w1, d+8\n  w2 = load.i64 notrap b+24\n  store w2, d+16\n  w3 = load.i64 notrap b+32\n  store w3, d+24\n  return\n}");
        let last_l0 = ch.insts.iter().rposition(|mi| matches!(mi, MInst::Load { mem: AMode::Slot { slot: 0, .. }, .. })).unwrap();
        let first_s1 = ch.insts.iter().position(|mi| matches!(mi, MInst::Store { mem: AMode::Slot { slot: 1, .. }, .. })).unwrap();
        assert!(last_l0 < first_s1);
    }
}
