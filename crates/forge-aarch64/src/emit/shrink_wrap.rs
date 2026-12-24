//! Machine-level shrink-wrapping for AArch64.
//!
//! Disabled on Windows ARM64 (`frame.ms`), variadic functions with register
//! save homes (`frame.varargs_home != 0`), and stack-protector functions
//! (`lc.canary_slot.is_some()`).

use forge_codegen::shrink_wrap::{self as sw, AliasMap, GuardSink, ShrinkWrapIsa, clear_alias_source, resolve_alias};
use forge_codegen::{Edit, OperandKind, PReg, PRegSet, Reg};

use super::{Frame, NONE, edge_csel};
use crate::inst::{AMode, MInst, Place};
use crate::lower::LowerCtx;
use crate::regs::{self, FP, LR, SP};

pub(super) type DeferredOp = sw::DeferredOp<MInst>;
pub(super) type ShrinkWrapPlan = sw::ShrinkWrapPlan<MInst, edge_csel::Select>;

struct A64ShrinkWrap<'a> {
    lc: &'a LowerCtx,
    selects: &'a [edge_csel::Select],
    callee_saved: PRegSet,
}

#[inline]
fn is_forbidden(p: PReg, callee_saved: PRegSet) -> bool {
    p == SP || p == FP || p == LR || callee_saved.contains(p)
}

fn is_frame_or_call_op(mi: MInst) -> bool {
    matches!(
        mi,
        MInst::Call { .. }
            | MInst::CallInd { .. }
            | MInst::Invoke { .. }
            | MInst::TailCall { .. }
            | MInst::TailCallInd { .. }
            | MInst::TlsAddr { .. }
            | MInst::JumpTable { .. }
            | MInst::Raw { .. }
            | MInst::VecLdSt { .. }
            | MInst::Trap { .. }
    )
}

impl ShrinkWrapIsa for A64ShrinkWrap<'_> {
    type Inst = MInst;
    type Imm = ();
    type Extra = edge_csel::Select;

    fn callee_saved(&self) -> PRegSet {
        self.callee_saved
    }
    fn is_forbidden_reg(&self, p: PReg) -> bool {
        is_forbidden(p, self.callee_saved)
    }
    fn can_redirect_cs_gpr(&self, p: PReg) -> bool {
        (19..=28).contains(&p.0)
    }
    fn free_temps(&self, busy: PRegSet, sunk_srcs: PRegSet) -> Vec<PReg> {
        (9..=15).rev().map(regs::x).filter(|&p| !busy.contains(p) && !sunk_srcs.contains(p)).collect()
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
            || matches!(
                mi,
                MInst::Ret { .. }
                    | MInst::Load { mem: AMode::Slot { .. } | AMode::OutArg { .. }, .. }
                    | MInst::Store { mem: AMode::Slot { .. } | AMode::OutArg { .. }, .. }
                    | MInst::LoadPair { mem: AMode::Slot { .. } | AMode::OutArg { .. }, .. }
                    | MInst::StorePair { mem: AMode::Slot { .. } | AMode::OutArg { .. }, .. }
                    | MInst::MemInline { dst: Place::Slot { .. }, .. }
                    | MInst::MemInline { src: Place::Slot { .. }, .. }
            )
    }
    fn ret_inst_forbidden(&self, mi: MInst) -> bool {
        is_frame_or_call_op(mi)
            || matches!(
                mi,
                MInst::StackAddr { .. }
                    | MInst::Load { mem: AMode::Slot { .. } | AMode::OutArg { .. } | AMode::InArg { .. }, .. }
                    | MInst::Store { mem: AMode::Slot { .. } | AMode::OutArg { .. } | AMode::InArg { .. }, .. }
                    | MInst::LoadPair { mem: AMode::Slot { .. } | AMode::OutArg { .. } | AMode::InArg { .. }, .. }
                    | MInst::StorePair { mem: AMode::Slot { .. } | AMode::OutArg { .. } | AMode::InArg { .. }, .. }
                    | MInst::MemInline { dst: Place::Slot { .. }, .. }
                    | MInst::MemInline { src: Place::Slot { .. }, .. }
            )
    }
    fn pre_inst_forbidden(&self, mi: MInst, deferred_only: PRegSet) -> bool {
        is_frame_or_call_op(mi)
            || matches!(mi, MInst::StackAddr { .. })
            || matches!(
                mi,
                MInst::Ret { info }
                    if self.lc.call_infos[info as usize]
                        .uses
                        .iter()
                        .any(|p| is_forbidden(p, self.callee_saved) || deferred_only.contains(p))
            )
    }
    fn remat_inst_frame_free(&self, mi: MInst) -> bool {
        if matches!(mi, MInst::StackAddr { .. }) {
            return false;
        }
        let mut bad = false;
        mi.visit_operands_ref(&self.lc.call_infos, |r, _| {
            if r.is_virtual() || is_forbidden(r.to_preg(), self.callee_saved) {
                bad = true;
            }
        });
        !bad
    }
    fn rewrite_mem_operands(&self, mi: &mut MInst, alias: &AliasMap, deferred_only: PRegSet) -> bool {
        let rw = |reg: &mut Reg| {
            if reg.is_virtual() { return false; }
            let p = reg.to_preg();
            if deferred_only.contains(p) { return false; }
            let r = resolve_alias(p, alias);
            if is_forbidden(r, self.callee_saved) { return false; }
            *reg = Reg::preg(r);
            true
        };
        match mi {
            MInst::Load { mem, .. }
            | MInst::Store { mem, .. }
            | MInst::LoadPair { mem, .. }
            | MInst::StorePair { mem, .. } => match mem {
                AMode::RegOff { rn, .. } => rw(rn),
                AMode::RegReg { rn, rm, .. } | AMode::RegExt { rn, rm, .. } => rw(rn) && rw(rm),
                AMode::Symbol { .. } => true,
                AMode::Slot { .. } | AMode::OutArg { .. } | AMode::InArg { .. } => false,
            },
            MInst::MemInline { dst, src, .. } => [dst, src].into_iter().all(|place| match place {
                Place::Reg(reg) => rw(reg),
                Place::Slot { .. } => false,
            }),
            _ => true,
        }
    }
    fn classify_guard_sink(&self, mi: MInst) -> GuardSink<MInst, ()> {
        match mi {
            MInst::Mov { rd, rm } if rd == rm => GuardSink::Skip,
            MInst::Mov { rd, rm } if !rd.is_virtual() && !rm.is_virtual() && self.callee_saved.contains(rd.to_preg()) => {
                GuardSink::Copy { rd: rd.to_preg(), src: rm.to_preg(), make_deferred: |rd, rm| MInst::Mov { rd, rm } }
            }
            MInst::FMov { rd, rn } if !rd.is_virtual() && !rn.is_virtual() && self.callee_saved.contains(rd.to_preg()) => {
                GuardSink::Copy { rd: rd.to_preg(), src: rn.to_preg(), make_deferred: |rd, rn| MInst::FMov { rd, rn } }
            }
            MInst::VMov { rd, rn } if !rd.is_virtual() && !rn.is_virtual() && self.callee_saved.contains(rd.to_preg()) => {
                GuardSink::Copy { rd: rd.to_preg(), src: rn.to_preg(), make_deferred: |rd, rn| MInst::VMov { rd, rn } }
            }
            MInst::LoadConst { rd, .. }
            | MInst::FpuLoadConst { rd, .. }
            | MInst::VecLoadConst { rd, .. }
            | MInst::SymbolAddr { rd, .. }
            | MInst::Load { rd, mem: AMode::InArg { .. }, .. }
                if !rd.is_virtual() && self.callee_saved.contains(rd.to_preg()) =>
            {
                GuardSink::DeferredConst { rd: rd.to_preg(), imm: None }
            }
            MInst::StackAddr { rd, .. } if !rd.is_virtual() => GuardSink::StackAddr { rd: rd.to_preg() },
            _ => GuardSink::Normal,
        }
    }

    fn ret_cand_extras(&self, start: u32, end: u32) -> bool {
        let mut sk = self.selects.partition_point(|s| s.gap < start);
        while sk < self.selects.len() && self.selects[sk].gap < end {
            if is_forbidden(self.selects[sk].dst, self.callee_saved) {
                return false;
            }
            sk += 1;
        }
        true
    }
    fn mark_block_extras(&self, start: u32, end: u32, busy: &mut PRegSet) {
        let mut sk = self.selects.partition_point(|s| s.gap < start);
        while sk < self.selects.len() && self.selects[sk].gap < end {
            busy.insert(self.selects[sk].dst);
            if let edge_csel::SelSrc::Reg(r) | edge_csel::SelSrc::Temp(r, _) = self.selects[sk].src {
                busy.insert(r);
            }
            sk += 1;
        }
    }
    fn process_guard_extras(
        &self,
        gap: u32,
        remat_def: &[u32],
        alias: &mut AliasMap,
        deferred_only: PRegSet,
        sunk_srcs: PRegSet,
        pinned_temps: PRegSet,
        owned_tmp: &AliasMap,
        out: &mut Vec<edge_csel::Select>,
    ) -> bool {
        let mut sk = self.selects.partition_point(|s| s.gap < gap);
        while sk < self.selects.len() && self.selects[sk].gap == gap {
            let mut s = self.selects[sk];
            sk += 1;
            let orig_dst = s.dst;
            let redirected = if let Some(tmp) = (orig_dst.0 < 64).then(|| owned_tmp[orig_dst.0 as usize]).flatten()
                && alias[orig_dst.0 as usize] == Some(tmp)
                && !deferred_only.contains(orig_dst)
                && !pinned_temps.contains(tmp)
            {
                s.dst = tmp;
                Some((orig_dst, tmp))
            } else if is_forbidden(orig_dst, self.callee_saved) || sunk_srcs.contains(orig_dst) || deferred_only.contains(orig_dst) {
                return false;
            } else {
                None
            };
            match s.src {
                edge_csel::SelSrc::Reg(r) => {
                    if deferred_only.contains(r) { return false; }
                    let real = resolve_alias(r, alias);
                    if is_forbidden(real, self.callee_saved) { return false; }
                    s.src = edge_csel::SelSrc::Reg(real);
                }
                edge_csel::SelSrc::Temp(t, v) => {
                    if is_forbidden(t, self.callee_saved) || sunk_srcs.contains(t) || deferred_only.contains(t) { return false; }
                    let di = remat_def.get(v as usize).copied().unwrap_or(NONE);
                    if di == NONE || !self.remat_inst_frame_free(self.lc.insts[di as usize]) { return false; }
                }
                edge_csel::SelSrc::Zero | edge_csel::SelSrc::One | edge_csel::SelSrc::Ones => {}
            }
            if let Some((d, tmp)) = redirected {
                alias[d.0 as usize] = Some(tmp);
            }
            out.push(s);
        }
        true
    }
    fn process_ret_extras(
        &self,
        gap: u32,
        remat_def: &[u32],
        alias: &mut AliasMap,
        deferred_only: PRegSet,
        out: &mut Vec<edge_csel::Select>,
    ) -> bool {
        let mut sk = self.selects.partition_point(|s| s.gap < gap);
        while sk < self.selects.len() && self.selects[sk].gap == gap {
            let mut s = self.selects[sk];
            sk += 1;
            if is_forbidden(s.dst, self.callee_saved) || deferred_only.contains(s.dst) {
                return false;
            }
            match s.src {
                edge_csel::SelSrc::Reg(r) => {
                    if deferred_only.contains(r) { return false; }
                    let real = resolve_alias(r, alias);
                    if is_forbidden(real, self.callee_saved) { return false; }
                    s.src = edge_csel::SelSrc::Reg(real);
                }
                edge_csel::SelSrc::Temp(t, v) => {
                    if is_forbidden(t, self.callee_saved) || deferred_only.contains(t) { return false; }
                    let di = remat_def.get(v as usize).copied().unwrap_or(NONE);
                    if di == NONE || !self.remat_inst_frame_free(self.lc.insts[di as usize]) { return false; }
                    clear_alias_source(alias, t);
                }
                edge_csel::SelSrc::Zero | edge_csel::SelSrc::One | edge_csel::SelSrc::Ones => {}
            }
            clear_alias_source(alias, s.dst);
            out.push(s);
        }
        true
    }
}

pub(super) fn plan(
    lc: &LowerCtx,
    frame: &Frame,
    forward: &[u32],
    edits: &[Edit],
    remat_def: &[u32],
    selects: &[edge_csel::Select],
    live: &[usize],
) -> Option<ShrinkWrapPlan> {
    if !frame.needs_frame || frame.ms || frame.varargs_home != 0 || lc.canary_slot.is_some() {
        return None;
    }
    let isa = A64ShrinkWrap { lc, selects, callee_saved: regs::callee_saved() };
    sw::plan(&isa, lc.mblocks.len(), forward, edits, remat_def, live)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inst::{AluOp, CallInfo, Cond, CondBrKind, Size};
    use crate::lower::MBlock;
    use forge_codegen::{Loc, RegClass, RelocTarget};
    use forge_ir::FuncId;

    fn frame() -> Frame {
        Frame { ms: false, probe_page: 16384, varargs_home: 0, needs_frame: true, pairs: vec![(regs::x(19), regs::x(20))], cs_size: 16, locals: 0, realign: 0, spill_base: 0 }
    }
    fn xr(r: u8) -> Reg { Reg::preg(regs::x(r)) }
    fn addi(rd: u8, rn: u8, imm: u16) -> MInst { MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd: xr(rd), rn: xr(rn), imm, lsl12: false } }
    fn cbz(r: u8, taken: u32, not_taken: u32) -> MInst { MInst::CondBr { kind: CondBrKind::Zero(xr(r), Size::X), taken, not_taken } }

    fn build(blocks: &[(u32, &[MInst])]) -> (LowerCtx, Vec<u32>, Vec<usize>) {
        let mut lc = LowerCtx::default();
        lc.call_infos.extend([
            CallInfo { uses: PRegSet::EMPTY.with(regs::x(0)), defs: PRegSet::EMPTY, clobbers: PRegSet::EMPTY },
            CallInfo { uses: PRegSet::EMPTY, defs: PRegSet::EMPTY, clobbers: PRegSet::EMPTY },
        ]);
        let mut max_id = 0u32;
        for &(id, insts) in blocks {
            max_id = max_id.max(id + 1);
            let start = lc.insts.len() as u32;
            lc.insts.extend_from_slice(insts);
            lc.mblocks.push(MBlock { id, start, end: lc.insts.len() as u32, ..MBlock::default() });
        }
        lc.num_mblock_ids = max_id;
        (lc, (0..max_id).collect(), (0..blocks.len()).collect())
    }

    fn sim(plan: &ShrinkWrapPlan, mut rv: [u64; 32], taken: bool) -> [u64; 32] {
        let (pb, mut sk) = (&plan.pre_blocks[0], 0usize);
        for &(orig_i, mi) in &pb.insts {
            while sk < pb.extras.len() && pb.extras[sk].gap <= orig_i {
                let s = pb.extras[sk];
                sk += 1;
                if taken {
                    rv[s.dst.0 as usize] = match s.src {
                        edge_csel::SelSrc::Reg(r) => rv[r.0 as usize],
                        edge_csel::SelSrc::Zero => 0, edge_csel::SelSrc::One => 1, edge_csel::SelSrc::Ones => u64::MAX,
                        edge_csel::SelSrc::Temp(_, _) => panic!("unexpected remat temp"),
                    };
                }
            }
            match mi {
                MInst::AluRRImm12 { op: AluOp::Add, rd, rn, imm, lsl12, .. } => {
                    rv[rd.to_preg().0 as usize] = rv[rn.to_preg().0 as usize].wrapping_add(if lsl12 { (imm as u64) << 12 } else { imm as u64 });
                }
                MInst::Mov { rd, rm } => rv[rd.to_preg().0 as usize] = rv[rm.to_preg().0 as usize],
                MInst::CondBr { .. } => {}
                other => panic!("unexpected pre inst: {other:?}"),
            }
        }
        for op in &plan.deferred {
            match *op {
                DeferredOp::Inst(MInst::Mov { rd, rm }) => rv[rd.to_preg().0 as usize] = rv[rm.to_preg().0 as usize],
                DeferredOp::Edit(Edit { from: Loc::Reg(s), to: Loc::Reg(d), .. }) => rv[d.0 as usize] = rv[s.0 as usize],
                _ => panic!("unexpected deferred op"),
            }
        }
        rv
    }

    #[test]
    fn redirect_sink_select_union_and_remat_base_soundness() {
        let ret_blk = [MInst::Mov { rd: xr(0), rm: xr(1) }, MInst::Ret { info: 0 }];
        let body = [MInst::Call { target: RelocTarget::Func(FuncId::new(0)), info: 1 }, MInst::Ret { info: 0 }];
        let fr = frame();

        // Redirect -> sink -> redirect preserves final value with a fresh temp.
        let (lc, fw, live) = build(&[(0, &[addi(19, 0, 1), MInst::Mov { rd: xr(19), rm: xr(1) }, addi(19, 19, 2), cbz(2, 1, 2)]), (1, &ret_blk), (2, &body)]);
        let p = plan(&lc, &fr, &fw, &[], &[], &[], &live).unwrap();
        let mut init = [0u64; 32];
        (init[0], init[1], init[2]) = (100, 10, 1);
        assert_eq!(sim(&p, init, false)[19], 12);

        // Edge select rejects stale owned_tmp after sink, redirects live owned_tmp.
        let (lc, fw, live) = build(&[(0, &[addi(19, 0, 1), MInst::Mov { rd: xr(19), rm: xr(1) }, cbz(2, 1, 2)]), (1, &ret_blk), (2, &body)]);
        let sel = [edge_csel::Select { gap: 2, dst: regs::x(19), src: edge_csel::SelSrc::Reg(regs::x(3)), cond: Cond::Eq }];
        assert!(plan(&lc, &fr, &fw, &[], &[], &sel, &live).is_none());

        let (lc, fw, live) = build(&[(0, &[addi(19, 0, 1), cbz(2, 1, 2)]), (1, &ret_blk), (2, &body)]);
        let sel = [edge_csel::Select { gap: 1, dst: regs::x(19), src: edge_csel::SelSrc::Reg(regs::x(3)), cond: Cond::Eq }];
        let p = plan(&lc, &fr, &fw, &[], &[], &sel, &live).unwrap();
        let mut init = [0u64; 32];
        (init[0], init[3]) = (100, 77);
        assert_eq!((sim(&p, init, true)[19], sim(&p, init, false)[19]), (77, 101));

        // Early return block unions deferred_only across guards.
        let (lc, fw, live) = build(&[
            (0, &[cbz(0, 2, 1)]), (1, &[MInst::StackAddr { rd: xr(9), slot: 0, off: 0 }, cbz(1, 2, 3)]),
            (2, &[MInst::Mov { rd: xr(0), rm: xr(9) }, MInst::Ret { info: 0 }]), (3, &body),
        ]);
        assert!(plan(&lc, &fr, &fw, &[], &[], &[], &live).is_none());

        // RematBase edits decline in guard/early-return and stop second guard extension.
        let (lc, fw, live) = build(&[(0, &[cbz(0, 1, 2)]), (1, &ret_blk), (2, &body)]);
        for ed in [
            Edit { gap: 0, from: Loc::RematBase(0, Some(regs::x(0))), to: Loc::Reg(regs::x(9)), class: RegClass::Int },
            Edit { gap: 0, from: Loc::RematBase(0, None), to: Loc::Reg(regs::x(9)), class: RegClass::Int },
            Edit { gap: 1, from: Loc::RematBase(0, Some(regs::x(1))), to: Loc::Reg(regs::x(0)), class: RegClass::Int },
        ] {
            assert!(plan(&lc, &fr, &fw, &[ed], &[], &[], &live).is_none());
        }
        let (lc2, fw2, live2) = build(&[(0, &[cbz(0, 2, 1)]), (1, &[cbz(1, 2, 3)]), (2, &ret_blk), (3, &body)]);
        let g1_ed = [Edit { gap: 1, from: Loc::RematBase(0, Some(regs::x(9))), to: Loc::Reg(regs::x(10)), class: RegClass::Int }];
        let p = plan(&lc2, &fr, &fw2, &g1_ed, &[], &[], &live2).unwrap();
        assert!(p.post_blocks.contains(&1) && p.pre_blocks.iter().all(|pb| pb.edits.iter().all(|e| !matches!(e.from, Loc::RematBase(_, _)))));
    }
}
