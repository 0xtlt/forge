//! Machine-level shrink-wrapping for SysV x86-64 (ELF & Mach-O).
//!
//! Disabled on Win64 SEH (`frame.win64`) and stack-protector functions
//! (`lc.canary_slot.is_some()`).

use forge_codegen::shrink_wrap::{self as sw, AliasMap, GuardSink, ShrinkWrapIsa, resolve_alias};
use forge_codegen::{Edit, OperandKind, PReg, PRegSet, Reg};

use super::Frame;
use crate::inst::{AMode, AluOp, MInst, Sz};
use crate::lower::LowerCtx;
use crate::regs::{self, RBP, RSP};

pub(super) type DeferredOp = sw::DeferredOp<MInst>;
pub(super) type ShrinkWrapPlan = sw::ShrinkWrapPlan<MInst, ()>;

struct X64ShrinkWrap<'a> {
    lc: &'a LowerCtx,
    callee_saved: PRegSet,
}

#[inline]
fn is_forbidden(p: PReg, callee_saved: PRegSet) -> bool {
    p == RSP || p == RBP || callee_saved.contains(p)
}

fn mem_of(mi: &MInst) -> Option<&AMode> {
    mi.mem()
}

fn mem_of_mut(mi: &mut MInst) -> Option<&mut AMode> {
    mi.mem_mut()
}

fn is_frame_or_call_op(mi: MInst) -> bool {
    matches!(
        mi,
        MInst::Call { .. }
            | MInst::CallInd { .. }
            | MInst::RawCall { .. }
            | MInst::Asm { .. }
            | MInst::Invoke { .. }
            | MInst::TailCall { .. }
            | MInst::TailCallInd { .. }
            | MInst::TailCallIndMem { .. }
            | MInst::TlsAddr { .. }
            | MInst::JumpTable { .. }
            | MInst::LoadFs { .. }
            | MInst::Trap { .. }
    )
}

impl ShrinkWrapIsa for X64ShrinkWrap<'_> {
    type Inst = MInst;
    type Imm = (Sz, u64);
    type Extra = ();

    fn callee_saved(&self) -> PRegSet {
        self.callee_saved
    }
    fn is_forbidden_reg(&self, p: PReg) -> bool {
        is_forbidden(p, self.callee_saved)
    }
    fn can_redirect_cs_gpr(&self, p: PReg) -> bool {
        self.callee_saved.contains(p) && p.0 < 16 && p != RBP && p != RSP
    }
    fn free_temps(&self, busy: PRegSet, sunk_srcs: PRegSet) -> Vec<PReg> {
        // `r10` is never an incoming SysV argument register.
        [regs::R10].into_iter().filter(|&p| !busy.contains(p) && !sunk_srcs.contains(p)).collect()
    }

    fn num_mblock_ids(&self) -> usize {
        self.lc.num_mblock_ids as usize
    }
    fn block_id(&self, li: usize) -> u32 {
        self.lc.mblocks[li].id
    }
    fn block_range(&self, li: usize) -> (u32, u32) {
        let mb = &self.lc.mblocks[li];
        (mb.start, mb.end)
    }
    fn inst(&self, i: u32) -> MInst {
        self.lc.insts[i as usize]
    }
    fn visit_operands(&self, mi: &mut MInst, f: &mut dyn FnMut(&mut Reg, OperandKind)) {
        mi.visit_operands(&self.lc.call_infos, &mut |r, k| f(r, k));
    }

    fn is_ret(&self, mi: MInst) -> bool {
        matches!(mi, MInst::Ret { .. })
    }
    fn invoke_pad(&self, mi: MInst) -> Option<u32> {
        match mi {
            MInst::Invoke { pad, .. } => Some(pad),
            _ => None,
        }
    }
    fn inst_succs(&self, mi: MInst, forward: &[u32], out: &mut Vec<u32>) -> bool {
        match mi {
            MInst::Jump { target } => out.push(forward[target as usize]),
            MInst::Invoke { normal, pad, .. } => out.extend([forward[normal as usize], forward[pad as usize]]),
            MInst::CondBr { taken, not_taken, .. } => out.extend([forward[taken as usize], forward[not_taken as usize]]),
            MInst::CmpBr3 { eq, lt, gt } => out.extend([forward[eq as usize], forward[lt as usize], forward[gt as usize]]),
            MInst::JumpTable { start, len, .. } => {
                for k in start..start + len {
                    out.push(forward[self.lc.jt_targets[k as usize] as usize]);
                }
            }
            MInst::Ret { .. } | MInst::TailCall { .. } | MInst::TailCallInd { .. } | MInst::TailCallIndMem { .. } | MInst::Trap { .. } => {}
            _ => return false,
        }
        true
    }
    fn make_jump(&self, target: u32) -> MInst {
        MInst::Jump { target }
    }
    fn jump_target(&self, mi: MInst) -> Option<u32> {
        match mi {
            MInst::Jump { target } => Some(target),
            _ => None,
        }
    }
    fn make_mov(&self, rd: PReg, rm: PReg) -> MInst {
        MInst::Mov { rd: Reg::preg(rd), rm: Reg::preg(rm) }
    }

    fn entry_inst_forbidden(&self, mi: MInst) -> bool {
        is_frame_or_call_op(mi)
            || matches!(mi, MInst::Ret { .. })
            || mem_of(&mi).is_some_and(|m| matches!(m, AMode::Slot { .. } | AMode::SlotIndex { .. } | AMode::OutArg { .. }))
    }
    fn ret_inst_forbidden(&self, mi: MInst) -> bool {
        is_frame_or_call_op(mi)
            || matches!(mi, MInst::StackAddr { .. })
            || mem_of(&mi).is_some_and(|m| matches!(m, AMode::Slot { .. } | AMode::SlotIndex { .. } | AMode::OutArg { .. } | AMode::InArg { .. }))
    }
    fn pre_inst_forbidden(&self, mi: MInst, deferred_only: PRegSet) -> bool {
        is_frame_or_call_op(mi)
            || matches!(mi, MInst::StackAddr { .. } | MInst::TlsLoad { .. } | MInst::TlsStore { .. })
            || matches!(
                mi,
                MInst::Ret { info }
                    if self.lc.call_infos[info as usize]
                        .uses
                        .iter()
                        .any(|p| is_forbidden(p, self.callee_saved) || deferred_only.contains(p))
            )
    }
    fn remat_inst_frame_free(&self, mut mi: MInst) -> bool {
        if matches!(mi, MInst::StackAddr { .. }) {
            return false;
        }
        let mut bad = false;
        mi.visit_operands(&self.lc.call_infos, &mut |r, _| {
            if r.is_virtual() || is_forbidden(r.to_preg(), self.callee_saved) {
                bad = true;
            }
        });
        !bad
    }
    fn rewrite_mem_operands(&self, mi: &mut MInst, alias: &AliasMap, deferred_only: PRegSet) -> bool {
        let Some(mem) = mem_of_mut(mi) else { return true };
        match mem {
            AMode::Base { base, .. } => {
                if base.is_virtual() { return false; }
                let p = base.to_preg();
                if deferred_only.contains(p) { return false; }
                let r = resolve_alias(p, alias);
                if is_forbidden(r, self.callee_saved) { return false; }
                *base = Reg::preg(r);
                true
            }
            AMode::Index { base, index, .. } => {
                for reg in [base, index] {
                    if reg.is_virtual() { return false; }
                    let p = reg.to_preg();
                    if deferred_only.contains(p) { return false; }
                    let r = resolve_alias(p, alias);
                    if is_forbidden(r, self.callee_saved) { return false; }
                    *reg = Reg::preg(r);
                }
                true
            }
            AMode::Slot { .. } | AMode::SlotIndex { .. } | AMode::OutArg { .. } | AMode::InArg { .. } => false,
        }
    }
    fn classify_guard_sink(&self, mi: MInst) -> GuardSink<MInst, (Sz, u64)> {
        match mi {
            MInst::Mov { rd, rm } if rd == rm => GuardSink::Skip,
            MInst::Mov { rd, rm } if !rd.is_virtual() && !rm.is_virtual() && self.callee_saved.contains(rd.to_preg()) => {
                GuardSink::Copy { rd: rd.to_preg(), src: rm.to_preg(), make_deferred: |rd, rm| MInst::Mov { rd, rm } }
            }
            MInst::MovImm { rd, .. }
            | MInst::FConst { rd, .. }
            | MInst::VConst { rd, .. }
            | MInst::VConst256 { rd, .. }
            | MInst::VConst512 { rd, .. }
            | MInst::SymbolAddr { rd, .. }
            | MInst::Load { rd, mem: AMode::InArg { .. }, .. }
                if !rd.is_virtual() && self.callee_saved.contains(rd.to_preg()) =>
            {
                let imm = match mi {
                    MInst::MovImm { sz, value, .. } => Some((sz, value)),
                    _ => None,
                };
                GuardSink::DeferredConst { rd: rd.to_preg(), imm }
            }
            MInst::StackAddr { rd, .. } if !rd.is_virtual() => GuardSink::StackAddr { rd: rd.to_preg() },
            _ => GuardSink::Normal,
        }
    }
    fn remat_imm(&self, mi: MInst) -> Option<(Sz, u64)> {
        match mi {
            MInst::MovImm { sz, value, .. } => Some((sz, value)),
            _ => None,
        }
    }
    fn simplify_ret_inst(&self, mi: &mut MInst, deferred_only: PRegSet, deferred_imm: &[Option<(Sz, u64)>; 64]) {
        let imm_of = |r: Reg| -> Option<(Sz, u64)> {
            if r.is_virtual() { return None; }
            let p = r.to_preg();
            (deferred_only.contains(p) && (p.0 as usize) < 64).then(|| deferred_imm[p.0 as usize]).flatten()
        };
        match *mi {
            MInst::Lea { sz, rd, mem: AMode::Index { base, index, shift, disp } } => {
                if imm_of(index).is_some_and(|(_, v)| v == 0) {
                    *mi = if disp == 0 && sz == Sz::Q { MInst::Mov { rd, rm: base } } else { MInst::Lea { sz, rd, mem: AMode::Base { base, disp } } };
                } else if shift == 0 && imm_of(base).is_some_and(|(_, v)| v == 0) {
                    *mi = if disp == 0 && sz == Sz::Q { MInst::Mov { rd, rm: index } } else { MInst::Lea { sz, rd, mem: AMode::Base { base: index, disp } } };
                }
            }
            MInst::Mov { rd, rm } => {
                if let Some((sz, value)) = imm_of(rm) {
                    *mi = MInst::MovImm { sz, rd, value };
                }
            }
            MInst::Alu { op: AluOp::Add | AluOp::Or | AluOp::Xor, sz: Sz::Q, flags: false, rd, rn, rm } => {
                if imm_of(rm).is_some_and(|(_, v)| v == 0) {
                    *mi = MInst::Mov { rd, rm: rn };
                } else if imm_of(rn).is_some_and(|(_, v)| v == 0) {
                    *mi = MInst::Mov { rd, rm };
                }
            }
            _ => {}
        }
    }
    fn allow_diamonds(&self) -> bool {
        true
    }
    fn track_fallthrough(&self) -> bool {
        true
    }
    fn drop_empty_trailing_trampolines(&self) -> bool {
        true
    }
}

pub(super) fn plan(
    lc: &LowerCtx,
    frame: &Frame,
    forward: &[u32],
    edits: &[Edit],
    remat_def: &[u32],
    live: &[usize],
) -> Option<ShrinkWrapPlan> {
    if !frame.needs_frame || frame.win64 || frame.win64_abi || lc.canary_slot.is_some() {
        return None;
    }
    debug_assert!(!regs::callee_saved().contains(RBP));
    let isa = X64ShrinkWrap { lc, callee_saved: regs::callee_saved() };
    sw::plan(&isa, lc.mblocks.len(), forward, edits, remat_def, live)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inst::{AluOp, CallInfo, Cc, Sz};
    use crate::lower::MBlock;
    use forge_codegen::{Loc, PReg, RegClass, RelocTarget};
    use forge_ir::FuncId;

    const RET: MInst = MInst::Ret { info: 0 };
    fn call() -> MInst { MInst::Call { target: RelocTarget::Func(FuncId::new(0)), info: 1 } }
    fn r(p: PReg) -> Reg { Reg::preg(p) }
    fn mov(d: PReg, m: PReg) -> MInst { MInst::Mov { rd: r(d), rm: r(m) } }
    fn addi(d: PReg, n: PReg, imm: i32) -> MInst { MInst::AluImm { op: AluOp::Add, sz: Sz::Q, flags: false, rd: r(d), rn: r(n), imm } }
    fn cmp0(n: PReg) -> MInst { MInst::CmpImm { sz: Sz::Q, rn: r(n), imm: 0 } }
    fn je(taken: u32, not_taken: u32) -> MInst { MInst::CondBr { cc: Cc::E, taken, not_taken } }

    fn test_frame() -> Frame {
        Frame {
            win64: false, win64_abi: false, msvc: false, avx: false, avx2: false, ymm: false, zmm: false,
            features: crate::X86Features::default(), needs_vzeroupper: false, xscratch: 15, needs_frame: true,
            fp: true, fp_bias: 0, saved: vec![regs::RBX], saved_xmm: Vec::new(), locals: 0, realign: 0,
            spill_off: Vec::new(), funclet: false, parent_slots: Vec::new(), unwind_help: None,
        }
    }

    fn plan_for(blocks: &[(u32, &[MInst])], edits: &[Edit]) -> (LowerCtx, Option<ShrinkWrapPlan>) {
        let mut lc = LowerCtx::default();
        lc.call_infos = vec![CallInfo { uses: PRegSet::EMPTY.with(regs::RAX), ..CallInfo::default() }, CallInfo::default()];
        let mut max_id = 0u32;
        for &(id, insts) in blocks {
            max_id = max_id.max(id + 1);
            let start = lc.insts.len() as u32;
            lc.insts.extend_from_slice(insts);
            lc.mblocks.push(MBlock { id, start, end: lc.insts.len() as u32, ..MBlock::default() });
        }
        lc.num_mblock_ids = max_id;
        let (fwd, live): (Vec<u32>, Vec<usize>) = ((0..max_id).collect(), (0..lc.mblocks.len()).collect());
        let p = plan(&lc, &test_frame(), &fwd, edits, &[], &live);
        (lc, p)
    }

    #[test]
    fn redirect_sink_deferred_union_and_remat_base_guards() {
        // Redirect -> sink -> redirect preserves rbx == rsi + 2 (12).
        let guard = [addi(regs::RBX, regs::RDI, 1), mov(regs::RBX, regs::RSI), addi(regs::RBX, regs::RBX, 2), cmp0(regs::RDX), je(1, 2)];
        let ret_blk = [mov(regs::RAX, regs::RSI), RET];
        let body = [call(), RET];
        if let (_, Some(p)) = plan_for(&[(0, &guard), (1, &ret_blk), (2, &body)], &[]) {
            let mut v = [0u64; 16];
            (v[regs::RDI.0 as usize], v[regs::RSI.0 as usize], v[regs::RDX.0 as usize]) = (100, 10, 1);
            for &(_, mi) in &p.pre_blocks[0].insts {
                match mi {
                    MInst::AluImm { op: AluOp::Add, rd, rn, imm, .. } => v[rd.to_preg().0 as usize] = v[rn.to_preg().0 as usize].wrapping_add(imm as i64 as u64),
                    MInst::Mov { rd, rm } => v[rd.to_preg().0 as usize] = v[rm.to_preg().0 as usize],
                    MInst::CmpImm { .. } | MInst::CondBr { .. } => {}
                    other => panic!("unexpected pre inst: {other:?}"),
                }
            }
            for op in &p.deferred {
                match *op {
                    DeferredOp::Inst(MInst::Mov { rd, rm }) => v[rd.to_preg().0 as usize] = v[rm.to_preg().0 as usize],
                    DeferredOp::Edit(Edit { from: Loc::Reg(s), to: Loc::Reg(d), .. }) => v[d.0 as usize] = v[s.0 as usize],
                    _ => panic!("unexpected deferred op"),
                }
            }
            assert_eq!(v[regs::RBX.0 as usize], 12);
        }

        // Early-return block reading register sunk in guard1 must refuse shrink-wrap.
        let g0 = [cmp0(regs::RDI), je(2, 1)];
        let g1_sink = [MInst::StackAddr { rd: r(regs::R10), slot: 0, off: 0 }, cmp0(regs::RSI), je(2, 3)];
        assert!(plan_for(&[(0, &g0), (1, &g1_sink), (2, &[mov(regs::RAX, regs::R10), RET]), (3, &body)], &[]).1.is_none());

        // RematBase edits in guard or early-return decline; in guard1 stop extension cleanly.
        let g_simple = [cmp0(regs::RDI), je(1, 2)];
        for e in [
            Edit { gap: 0, from: Loc::RematBase(0, Some(regs::RDI)), to: Loc::Reg(regs::R10), class: RegClass::Int },
            Edit { gap: 0, from: Loc::RematBase(0, None), to: Loc::Reg(regs::R10), class: RegClass::Int },
            Edit { gap: 2, from: Loc::RematBase(0, Some(regs::RSI)), to: Loc::Reg(regs::RAX), class: RegClass::Int },
        ] {
            assert!(plan_for(&[(0, &g_simple), (1, &ret_blk), (2, &body)], &[e]).1.is_none());
        }
        let g1 = [cmp0(regs::RSI), je(2, 3)];
        let e = [Edit { gap: 2, from: Loc::RematBase(0, Some(regs::R10)), to: Loc::Reg(regs::RCX), class: RegClass::Int }];
        let p = plan_for(&[(0, &g0), (1, &g1), (2, &ret_blk), (3, &body)], &e).1.expect("guard0 should shrink-wrap");
        assert!(p.post_blocks.contains(&1) && p.pre_blocks.iter().all(|pb| pb.edits.iter().all(|e| !matches!(e.from, Loc::RematBase(_, _)))));
    }

    #[test]
    fn tail_merge_fallthrough_cases() {
        let guard = [mov(regs::RBX, regs::RDI), cmp0(regs::RDI), je(2, 1)];
        let shared = [mov(regs::RAX, regs::RBX), RET];

        // 1: terminatorless prologue block falls through to shared_ret; shared_ret stays post + cloned pre.
        let p = plan_for(&[(0, &guard), (1, &[call()]), (2, &shared)], &[]).1.unwrap();
        assert_eq!(p.post_blocks, [1, 2]);
        assert_ne!(p.pre_forward[2], 2);

        // 2: hoisting prologue block past intervening block 3 keeps fallthrough chain [1, 2] contiguous.
        let (lc, p) = plan_for(&[(0, &guard), (3, &[call(), MInst::Jump { target: 2 }]), (1, &[call()]), (2, &shared)], &[]);
        let post_ids: Vec<u32> = p.unwrap().post_blocks.iter().map(|&li| lc.mblocks[li].id).collect();
        assert_eq!(post_ids, [1, 2, 3]);

        // 3: fallthrough into hoisted prologue block declines shrink-wrap.
        let pshared = [call(), cmp0(regs::RAX), je(3, 2)];
        assert!(plan_for(&[(0, &[cmp0(regs::RDI), je(2, 1)]), (3, &[call()]), (1, &pshared), (2, &[mov(regs::RAX, regs::RDI), RET])], &[]).1.is_none());

        // 4: terminatorless ret_prefix in pre_blocks gets an explicit Jump to ret_tail.
        let p = plan_for(&[(0, &[cmp0(regs::RDI), je(1, 3)]), (1, &[addi(regs::RAX, regs::RSI, 1)]), (2, &[RET]), (3, &[call(), RET])], &[]).1.unwrap();
        let ret_pb = p.pre_blocks.iter().find(|pb| pb.emit_label == 1).unwrap();
        assert!(matches!(ret_pb.insts.last(), Some(&(_, MInst::Jump { target: 2 }))));
    }
}
