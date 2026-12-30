//! Single-pass local register assignment for eligible `-O0` functions.
//!
//! When [`RegAllocator::set_fast`] is active on a straightforward function
//! (standard 128-bit or narrower vectors, no upper register bank, no invoking
//! unwind terminators, no 1-input rematerialization bases, and normal fixed
//! physical-register pressure), this allocator assigns registers in a single
//! linear forward scan per basic block without building global live intervals,
//! splitting live ranges, or running iterative liveness/eviction passes:
//!
//! * **Block-local values** live purely inside their defining basic block and
//!   stay in physical registers until their final use (immediately releasing
//!   their register for two-address/move result reuse). If evicted by pressure
//!   or clobbered by a call while still live, they spill to a recycled
//!   block-local stack slot (or rematerialize via [`Loc::Remat`]).
//! * **Cross-block values and live block parameters** have a dedicated home
//!   location (either [`Loc::Remat`] for rematerializable constants or a fixed
//!   stack slot). At every block boundary, live cross-block values reside in
//!   their home locations; inside a block they are loaded into registers on
//!   demand and cached until clobbered, evicted, or block exit.
//! * **Edge arguments** are copied from their current register or home
//!   location into successor parameter slots before the block terminator using
//!   [`sequentialize_with_fanout`].
//!
//! Any function with unsupported constraints (wide 256/512-bit vectors, upper
//! vector banks, `INST_UNWINDS`, `EarlyDef` on a physical register, heavy
//! fixed-register pressure such as complex inline assembly, or malformed IR)
//! returns [`FastLocalOutcome::Fallback`] so [`RegAllocator::run`] executes
//! the full linear-scan allocator transparently.

use smallvec::SmallVec;

use super::{
    Edit, INST_IS_MOVE, INST_REUSE_COMMUTES, INST_REUSE_HINT, INST_UNWINDS, Loc, NO_CLOBBER,
    NO_REG, NONE, OperandKind, PREG_LIMIT, PReg, PRegSet, RaFunc, RaOutput, RegClass, VReg,
    sequentialize_with_fanout,
};

const VF_PARAM: u8 = 1 << 0;
const VF_CROSS: u8 = 1 << 1;
const VF_USED: u8 = 1 << 2;
const VF_REMAT: u8 = 1 << 3;

/// Result of attempting single-pass local `-O0` register assignment.
pub(super) enum FastLocalOutcome {
    /// Allocation completed and populated `out`.
    Allocated,
    /// Function requires the general linear-scan allocator.
    Fallback,
}

/// Reusable scratch buffers for single-pass local `-O0` allocation.
#[derive(Default)]
pub(super) struct FastLocalScratch {
    pred_count: Vec<u32>,
    def_block: Vec<u32>,
    def_inst: Vec<u32>,
    last_local_use: Vec<u32>,
    last_use_block: Vec<u32>,
    vreg_flags: Vec<u8>,
    home_slot: Vec<u32>,
    home_reg: Vec<u8>,
    cur_reg: Vec<u8>,
    stored: Vec<bool>,
    fixed_live_before: Vec<PRegSet>,
    fixed_live_after: Vec<PRegSet>,
    next_call_after: Vec<u32>,
    active_vregs: Vec<u32>,
    free_scalar_slots: Vec<u32>,
    free_vec_slots: Vec<u32>,
    dying_local: SmallVec<[u32; 8]>,
    pm_in: Vec<(Loc, Loc, RegClass)>,
    pm_work: Vec<(Loc, Loc, RegClass)>,
    pm_out: Vec<(Loc, Loc, RegClass)>,
    num_slots: u32,
    slot_hole: u32,
    vector_scratch_slot: u32,
}

impl FastLocalScratch {
    #[inline]
    fn alloc_slot(&mut self, class: RegClass, allow_recycle: bool) -> u32 {
        if class == RegClass::Vector {
            if allow_recycle && let Some(s) = self.free_vec_slots.pop() {
                return s;
            }
            if !self.num_slots.is_multiple_of(2) {
                debug_assert_eq!(self.slot_hole, NONE);
                self.slot_hole = self.num_slots;
                self.num_slots += 1;
            }
            let s = self.num_slots;
            self.num_slots += 2;
            s
        } else {
            if allow_recycle && let Some(s) = self.free_scalar_slots.pop() {
                return s;
            }
            if self.slot_hole != NONE {
                std::mem::replace(&mut self.slot_hole, NONE)
            } else {
                let s = self.num_slots;
                self.num_slots += 1;
                s
            }
        }
    }

    #[inline]
    fn ensure_home_slot(&mut self, v: usize, class: RegClass, preserve_spills: bool) -> u32 {
        let s = self.home_slot[v];
        if s != NONE {
            return s;
        }
        let is_local = self.vreg_flags[v] & (VF_CROSS | VF_PARAM) == 0;
        let slot = self.alloc_slot(class, is_local && !preserve_spills);
        self.home_slot[v] = slot;
        slot
    }

    #[inline]
    fn needed_at(&self, v: usize, inst_idx: u32) -> bool {
        if self.vreg_flags[v] & VF_CROSS != 0 {
            return true;
        }
        let last = self.last_local_use[v];
        last != NONE && last >= inst_idx
    }

    #[inline]
    fn needed_after(&self, v: usize, inst_idx: u32) -> bool {
        if self.vreg_flags[v] & VF_CROSS != 0 {
            return true;
        }
        let last = self.last_local_use[v];
        last != NONE && last > inst_idx
    }

    #[inline]
    fn spill_if_needed(
        &mut self,
        v: usize,
        reg: PReg,
        gap: u32,
        class: RegClass,
        preserve_spills: bool,
        edits: &mut Vec<Edit>,
    ) {
        if self.vreg_flags[v] & VF_REMAT != 0 || self.stored[v] {
            return;
        }
        let slot = self.ensure_home_slot(v, class, preserve_spills);
        edits.push(Edit { gap, from: Loc::Reg(reg), to: Loc::Stack(slot), class });
        self.stored[v] = true;
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn pick_or_evict(
        &mut self,
        bank: usize,
        env: &super::RegEnv,
        forbidden: PRegSet,
        prefer_avoid: PRegSet,
        prefer_set: PRegSet,
        hint: Option<PReg>,
        inst_idx: u32,
        use_evict: bool,
        f: &RaFunc,
        reg_owner: &mut [u32; PREG_LIMIT as usize],
        reg_tick: &[u32; PREG_LIMIT as usize],
        live_regs: &mut PRegSet,
        edits: &mut Vec<Edit>,
    ) -> Option<PReg> {
        let bank_regs = &env.allocatable[bank];

        // 0. Honor an explicit free hint register immediately (zero-cost copy/reuse)
        //    unless caller explicitly requested a preferred preservation set that excludes it.
        if let Some(h) = hint
            && !forbidden.contains(h)
            && !live_regs.contains(h)
            && (prefer_set.is_empty() || prefer_set.contains(h))
            && bank_regs.contains(&h)
        {
            return Some(h);
        }

        // 1. First free register not in `forbidden` (preferring `prefer_set`, then outside `prefer_avoid`).
        let mut fallback_non_avoid = None;
        let mut fallback_free = None;
        for &r in bank_regs {
            if forbidden.contains(r) || live_regs.contains(r) {
                continue;
            }
            if !prefer_set.is_empty() && prefer_set.contains(r) && !prefer_avoid.contains(r) {
                return Some(r);
            }
            if !prefer_avoid.contains(r) {
                if prefer_set.is_empty() {
                    return Some(r);
                }
                if fallback_non_avoid.is_none() {
                    fallback_non_avoid = Some(r);
                }
            } else if fallback_free.is_none() {
                fallback_free = Some(r);
            }
        }
        if let Some(r) = fallback_non_avoid.or(fallback_free) {
            return Some(r);
        }

        // 2. Evict an occupied register not in `forbidden`:
        //    priority: dead owner -> remat/already-stored owner -> least recently used.
        let mut best: Option<(u8, u32, PReg)> = None;
        for &r in bank_regs {
            if forbidden.contains(r) {
                continue;
            }
            let ov = reg_owner[r.index()];
            if ov == NONE {
                return Some(r);
            }
            let ovi = ov as usize;
            let alive = if use_evict {
                self.needed_at(ovi, inst_idx)
            } else {
                self.needed_after(ovi, inst_idx)
            };
            let tier = if !alive {
                0u8
            } else if self.vreg_flags[ovi] & VF_REMAT != 0 || self.stored[ovi] {
                1u8
            } else {
                2u8
            };
            let key = (tier, reg_tick[r.index()]);
            if best.is_none_or(|(bt, bk, _)| key < (bt, bk)) {
                best = Some((tier, reg_tick[r.index()], r));
                if tier == 0 {
                    break;
                }
            }
        }

        let (_, _, victim) = best?;
        let ov = reg_owner[victim.index()] as usize;
        let alive = if use_evict {
            self.needed_at(ov, inst_idx)
        } else {
            self.needed_after(ov, inst_idx)
        };
        if alive {
            let oclass = f.vreg_class[ov];
            self.spill_if_needed(ov, victim, inst_idx, oclass, f.preserve_spills, edits);
        }
        reg_owner[victim.index()] = NONE;
        self.cur_reg[ov] = NO_REG;
        live_regs.remove(victim);
        Some(victim)
    }

    /// Runs single-pass local register assignment if `f` is eligible.
    pub(super) fn try_run(
        &mut self,
        f: &RaFunc,
        env: &super::RegEnv,
        vector_scratch: bool,
        out: &mut RaOutput,
    ) -> FastLocalOutcome {
        // Gate out wide vectors (256/512-bit), upper vector banks, and 1-input remat bases.
        if env.vector_units != 2 || !f.upper.is_empty() || !f.remat_base.is_empty() {
            return FastLocalOutcome::Fallback;
        }
        let nb = f.blocks.len();
        let ni = f.insts.len();
        let nv = f.vreg_class.len();
        if nb == 0 {
            return FastLocalOutcome::Fallback;
        }

        let mut alloc_mask = [PRegSet::EMPTY; RegClass::NUM_BANKS];
        let mut allocatable = PRegSet::EMPTY;
        for (bank, regs) in env.allocatable.iter().enumerate() {
            for &p in regs {
                alloc_mask[bank].insert(p);
                allocatable.insert(p);
            }
        }

        // Pass 0: Validate structure, classify block-local vs cross-block vregs,
        // and reject complex unwind / non-monotonic layouts cleanly.
        self.pred_count.clear();
        self.pred_count.resize(nb, 0);
        let mut prev_end = 0u32;
        for (b, bl) in f.blocks.iter().enumerate() {
            if bl.inst_start >= bl.inst_end || bl.inst_start < prev_end {
                return FastLocalOutcome::Fallback;
            }
            prev_end = bl.inst_end;
            if bl.arg_len > 0 {
                if bl.succ_len != 1 {
                    return FastLocalOutcome::Fallback;
                }
                let s = f.succs[bl.succ_start as usize] as usize;
                if s >= nb || f.blocks[s].param_len != bl.arg_len {
                    return FastLocalOutcome::Fallback;
                }
            }
            for &s in f.block_succs(b) {
                let si = s as usize;
                if si >= nb {
                    return FastLocalOutcome::Fallback;
                }
                self.pred_count[si] += 1;
            }
        }
        // Check critical edges (matching general allocator's contract).
        for b in 0..nb {
            if f.blocks[b].succ_len > 1 {
                for &s in f.block_succs(b) {
                    if self.pred_count[s as usize] > 1 {
                        return FastLocalOutcome::Fallback;
                    }
                }
            }
        }

        self.def_block.clear();
        self.def_block.resize(nv, NONE);
        self.def_inst.clear();
        self.def_inst.resize(nv, NONE);
        self.last_local_use.clear();
        self.last_local_use.resize(nv, NONE);
        self.last_use_block.clear();
        self.last_use_block.resize(nv, NONE);
        self.vreg_flags.clear();
        self.vreg_flags.resize(nv, 0);

        for (b, bl) in f.blocks.iter().enumerate() {
            let bu = b as u32;
            for &p in f.block_params(b) {
                let pi = p.index();
                if pi >= nv || self.def_block[pi] != NONE {
                    return FastLocalOutcome::Fallback;
                }
                self.def_block[pi] = bu;
                self.vreg_flags[pi] |= VF_PARAM;
            }
            for i in bl.inst_start..bl.inst_end {
                let ri = &f.insts[i as usize];
                if ri.flags & INST_UNWINDS != 0 {
                    return FastLocalOutcome::Fallback;
                }
                let ops = f.inst_operands(i as usize);
                // First record Def/EarlyDef operands so same-instruction Def+Use
                // or use-before-def is detected reliably.
                for op in ops {
                    match op.kind {
                        OperandKind::Use => {}
                        OperandKind::EarlyDef => {
                            if op.reg.is_virtual() {
                                let vi = op.reg.as_vreg().unwrap().index();
                                if vi >= nv || self.def_block[vi] != NONE || self.last_use_block[vi] == bu {
                                    return FastLocalOutcome::Fallback;
                                }
                                self.def_block[vi] = bu;
                                self.def_inst[vi] = i;
                            } else if allocatable.contains(op.reg.to_preg()) {
                                // EarlyDef on an allocatable physical register (e.g. inline asm).
                                return FastLocalOutcome::Fallback;
                            }
                        }
                        OperandKind::Def => {
                            if let Some(v) = op.reg.as_vreg() {
                                let vi = v.index();
                                if vi >= nv || self.def_block[vi] != NONE || self.last_use_block[vi] == bu {
                                    return FastLocalOutcome::Fallback;
                                }
                                self.def_block[vi] = bu;
                                self.def_inst[vi] = i;
                            }
                        }
                    }
                }
                for op in ops {
                    if op.kind == OperandKind::Use
                        && let Some(v) = op.reg.as_vreg()
                    {
                        let vi = v.index();
                        if vi >= nv {
                            return FastLocalOutcome::Fallback;
                        }
                        self.vreg_flags[vi] |= VF_USED;
                        if self.def_block[vi] == bu {
                            // Use at the same instruction as its own def is invalid SSA.
                            if self.def_inst[vi] == i {
                                return FastLocalOutcome::Fallback;
                            }
                            self.last_local_use[vi] = i;
                        } else {
                            // Cross-block use (or defined in a later block).
                            if b == 0 {
                                // Used in entry block before definition -> invalid SSA.
                                return FastLocalOutcome::Fallback;
                            }
                            self.vreg_flags[vi] |= VF_CROSS;
                        }
                        self.last_use_block[vi] = bu;
                    }
                }
            }
            if bl.arg_len > 0 {
                let term = bl.inst_end - 1;
                let s = f.succs[bl.succ_start as usize] as usize;
                for (&a, &par) in f.block_args(b).iter().zip(f.block_params(s)) {
                    let ai = a.index();
                    let pi = par.index();
                    if ai >= nv || pi >= nv || f.vreg_class[ai] != f.vreg_class[pi] {
                        return FastLocalOutcome::Fallback;
                    }
                    self.vreg_flags[ai] |= VF_USED;
                    if self.def_block[ai] == bu {
                        if self.def_inst[ai] == term {
                            return FastLocalOutcome::Fallback;
                        }
                        self.last_local_use[ai] = term;
                    } else {
                        if b == 0 {
                            return FastLocalOutcome::Fallback;
                        }
                        self.vreg_flags[ai] |= VF_CROSS;
                    }
                    self.last_use_block[ai] = bu;
                }
            }
        }

        // Collect global physical-register usage/clobber summaries so eligible
        // cross-block vregs can keep a dedicated physical home register across
        // the whole function (avoiding stack frames and spill traffic on small
        // multi-block functions) while leaving scratch registers for locals.
        let mut all_clobbers_scalar = PRegSet::EMPTY;
        let mut any_clobber = false;
        let mut all_fixed_defs = PRegSet::EMPTY;
        let mut all_fixed_uses = PRegSet::EMPTY;
        let mut fixed_use_count = [0u32; PREG_LIMIT as usize];
        let mut has_arg_term_ops = false;
        for (b, bl) in f.blocks.iter().enumerate() {
            if bl.arg_len > 0 && f.insts[bl.inst_end as usize - 1].op_len > 0 {
                has_arg_term_ops = true;
            }
            for i in bl.inst_start..bl.inst_end {
                let ri = &f.insts[i as usize];
                if ri.clobber != NO_CLOBBER {
                    any_clobber = true;
                    all_clobbers_scalar = all_clobbers_scalar.union(f.clobbers[ri.clobber as usize]);
                }
                for op in f.inst_operands(i as usize) {
                    if let Some(p) = op.reg.as_preg()
                        && allocatable.contains(p)
                    {
                        if op.kind == OperandKind::Use {
                            all_fixed_uses.insert(p);
                            fixed_use_count[p.index()] = fixed_use_count[p.index()].saturating_add(1);
                        } else {
                            all_fixed_defs.insert(p);
                        }
                    }
                }
            }
            let _ = b;
        }
        let all_clobbers_vec = if any_clobber {
            all_clobbers_scalar.union(env.partially_saved)
        } else {
            PRegSet::EMPTY
        };

        // Verify every used vreg has a definition, classify remat/cross-block
        // vregs, assign global home registers where free registers remain, and
        // ensure no terminator defines a cross-block value.
        self.home_slot.clear();
        self.home_slot.resize(nv, NONE);
        self.home_reg.clear();
        self.home_reg.resize(nv, NO_REG);
        self.stored.clear();
        self.stored.resize(nv, false);
        self.num_slots = 0;
        self.slot_hole = NONE;
        self.vector_scratch_slot = NONE;
        self.free_scalar_slots.clear();
        self.free_vec_slots.clear();

        // Keep at least 4 allocatable registers free per bank for local operands.
        const MIN_LOCAL_REGS: usize = 4;
        let mut global_budget = [0usize; RegClass::NUM_BANKS];
        for bank in 0..RegClass::NUM_BANKS {
            global_budget[bank] = env.allocatable[bank].len().saturating_sub(MIN_LOCAL_REGS);
        }
        let mut global_reserved = PRegSet::EMPTY;

        for v in 0..nv {
            let flags = self.vreg_flags[v];
            if flags & VF_USED != 0 && self.def_block[v] == NONE {
                return FastLocalOutcome::Fallback;
            }
            let is_param = flags & VF_PARAM != 0;
            if is_param && flags & VF_USED == 0 {
                continue;
            }
            let is_remat = !is_param && f.remat.get(v).copied().unwrap_or(false);
            if is_remat {
                self.vreg_flags[v] |= VF_REMAT;
            }
            if is_param {
                self.vreg_flags[v] |= VF_CROSS;
            }
            if self.vreg_flags[v] & VF_CROSS == 0 {
                continue;
            }
            if !is_param {
                let db = self.def_block[v] as usize;
                let di = self.def_inst[v];
                // A terminator defining a cross-block value has no post-terminator gap.
                if di != NONE && di + 1 == f.blocks[db].inst_end {
                    return FastLocalOutcome::Fallback;
                }
            }
            if is_remat {
                continue;
            }

            // Try assigning a dedicated global home register when budget allows.
            let class = f.vreg_class[v];
            let bank = class.bank();
            let mut assigned_global = None;
            if global_budget[bank] > 0 && !(is_param && has_arg_term_ops) {
                let clob = if class == RegClass::Vector { all_clobbers_vec } else { all_clobbers_scalar };
                // Special case: entry-block copy from an incoming argument preg
                // (`mov v, preg`) that is never read or written elsewhere in the function.
                if !is_param
                    && self.def_block[v] == 0
                    && self.def_inst[v] != NONE
                {
                    let di = self.def_inst[v] as usize;
                    let ri = &f.insts[di];
                    let ops = f.inst_operands(di);
                    if ri.flags & INST_IS_MOVE != 0
                        && ops.len() == 2
                        && ops[0].kind == OperandKind::Def
                        && ops[0].reg.as_vreg() == Some(VReg(v as u32))
                        && ops[1].kind == OperandKind::Use
                        && let Some(p) = ops[1].reg.as_preg()
                        && alloc_mask[bank].contains(p)
                        && !global_reserved.contains(p)
                        && !clob.contains(p)
                        && !all_fixed_defs.contains(p)
                        && fixed_use_count[p.index()] == 1
                    {
                        assigned_global = Some(p);
                    }
                }
                if assigned_global.is_none() {
                    let blocked = global_reserved.union(clob).union(all_fixed_defs).union(all_fixed_uses);
                    for &p in &env.allocatable[bank] {
                        if !blocked.contains(p) {
                            assigned_global = Some(p);
                            break;
                        }
                    }
                }
            }

            if let Some(p) = assigned_global {
                self.home_reg[v] = p.0;
                global_reserved.insert(p);
                global_budget[bank] -= 1;
            } else {
                let slot = self.alloc_slot(class, false);
                self.home_slot[v] = slot;
                // Blocks may appear in non-RPO layout order (a consumer block
                // visited before `def_block[v]`). Mark every spilled cross-block
                // vreg as already present in its home slot so reloads in other
                // blocks never emit redundant stores; `def_inst[v]` resets
                // `self.stored[v] = false` so the definition itself is always
                // spilled to `home_slot[v]` before leaving `def_block[v]`.
                self.stored[v] = true;
            }
        }

        // Backward per-block physical-register liveness + next-call pass: O(|I| + |O|).
        self.fixed_live_before.clear();
        self.fixed_live_before.resize(ni, PRegSet::EMPTY);
        self.fixed_live_after.clear();
        self.fixed_live_after.resize(ni, PRegSet::EMPTY);
        self.next_call_after.clear();
        self.next_call_after.resize(ni, NONE);
        for (b, bl) in f.blocks.iter().enumerate() {
            let mut live = PRegSet::EMPTY;
            let mut next_call = NONE;
            for i in (bl.inst_start..bl.inst_end).rev() {
                self.fixed_live_after[i as usize] = live;
                self.next_call_after[i as usize] = next_call;
                let ri = &f.insts[i as usize];
                let ops = f.inst_operands(i as usize);
                for op in ops {
                    if op.kind != OperandKind::Use
                        && let Some(p) = op.reg.as_preg()
                        && allocatable.contains(p)
                    {
                        live.remove(p);
                    }
                }
                if ri.clobber != NO_CLOBBER {
                    next_call = i;
                    let cl = f.clobbers[ri.clobber as usize];
                    live = PRegSet([live.0[0] & !cl.0[0], live.0[1] & !cl.0[1]]);
                }
                for op in ops {
                    if op.kind == OperandKind::Use
                        && let Some(p) = op.reg.as_preg()
                        && allocatable.contains(p)
                    {
                        live.insert(p);
                    }
                }
                self.fixed_live_before[i as usize] = live;
            }
            // Non-entry blocks must not have incoming live physical registers.
            if b > 0 && !live.is_empty() {
                return FastLocalOutcome::Fallback;
            }
        }
        let callee_scalar = env.callee_saved.intersect(allocatable);
        let callee_vec = PRegSet([
            callee_scalar.0[0] & !env.partially_saved.0[0],
            callee_scalar.0[1] & !env.partially_saved.0[1],
        ]);

        // Pass 1: Single forward pass per block allocating registers & emitting edits.
        out.allocs.clear();
        out.allocs.resize(f.operands.len(), PReg(0));
        out.edits.clear();
        out.dead_remat_defs.clear();
        out.used = global_reserved;

        self.cur_reg.clear();
        self.cur_reg.resize(nv, NO_REG);
        self.active_vregs.clear();
        let mut reg_owner = [NONE; PREG_LIMIT as usize];
        let mut reg_tick = [0u32; PREG_LIMIT as usize];
        let mut tick = 0u32;
        let mut live_regs = PRegSet::EMPTY;
        let mut vreg_uses: SmallVec<[(usize, VReg); 8]> = SmallVec::new();
        let mut vreg_early_defs: SmallVec<[(usize, VReg); 4]> = SmallVec::new();
        let mut vreg_defs: SmallVec<[(usize, VReg); 4]> = SmallVec::new();

        for (b, bl) in f.blocks.iter().enumerate() {
            for i in bl.inst_start..bl.inst_end {
                let ri = &f.insts[i as usize];
                let op_start = ri.op_start as usize;
                let ops = &f.operands[op_start..op_start + ri.op_len as usize];
                let live_fixed_before = self.fixed_live_before[i as usize];
                let live_fixed_after = self.fixed_live_after[i as usize];
                let is_term = i + 1 == bl.inst_end;

                vreg_uses.clear();
                vreg_early_defs.clear();
                vreg_defs.clear();
                let mut fixed_defs = PRegSet::EMPTY;
                for (k, &op) in ops.iter().enumerate() {
                    let oi = op_start + k;
                    match op.reg.as_vreg() {
                        None => {
                            let p = op.reg.to_preg();
                            out.allocs[oi] = p;
                            if op.kind != OperandKind::Use && allocatable.contains(p) {
                                fixed_defs.insert(p);
                            }
                        }
                        Some(v) => match op.kind {
                            OperandKind::Use => vreg_uses.push((oi, v)),
                            OperandKind::EarlyDef => vreg_early_defs.push((oi, v)),
                            OperandKind::Def => vreg_defs.push((oi, v)),
                        },
                    }
                }

                let (clobbers, vec_clobbers) = if ri.clobber != NO_CLOBBER {
                    let cl = f.clobbers[ri.clobber as usize];
                    (cl, cl.union(env.partially_saved))
                } else {
                    (PRegSet::EMPTY, PRegSet::EMPTY)
                };

                // Step 2: Ensure all vreg Uses reside in physical registers at `gap = i`.
                let mut pinned_use_regs = live_fixed_before.union(global_reserved);
                for &(_, v) in &vreg_uses {
                    if self.home_reg[v.index()] != NO_REG {
                        continue;
                    }
                    let r = self.cur_reg[v.index()];
                    if r != NO_REG {
                        let pr = PReg(r);
                        debug_assert!(!live_fixed_before.contains(pr));
                        pinned_use_regs.insert(pr);
                        tick = tick.wrapping_add(1);
                        reg_tick[r as usize] = tick;
                    }
                }

                // Direct fixed-register hint for `mov preg, vreg` reloads.
                let use_reload_hint = if ri.flags & INST_IS_MOVE != 0
                    && ops.len() == 2
                    && ops[0].kind == OperandKind::Def
                    && ops[1].kind == OperandKind::Use
                {
                    ops[0].reg.as_preg().filter(|&p| allocatable.contains(p))
                } else {
                    None
                };

                for &(oi, v) in &vreg_uses {
                    let vi = v.index();
                    let pr = if self.home_reg[vi] != NO_REG {
                        PReg(self.home_reg[vi])
                    } else if self.cur_reg[vi] != NO_REG {
                        PReg(self.cur_reg[vi])
                    } else {
                        let class = f.vreg_class[vi];
                        let bank = class.bank();
                        let prefer_avoid = if self.needed_after(vi, i) {
                            if class == RegClass::Vector { vec_clobbers } else { clobbers }
                        } else {
                            PRegSet::EMPTY
                        };
                        let Some(r) = self.pick_or_evict(
                            bank,
                            env,
                            pinned_use_regs,
                            prefer_avoid,
                            PRegSet::EMPTY,
                            use_reload_hint,
                            i,
                            true,
                            f,
                            &mut reg_owner,
                            &reg_tick,
                            &mut live_regs,
                            &mut out.edits,
                        ) else {
                            out.allocs.clear();
                            out.edits.clear();
                            out.num_spill_slots = 0;
                            out.used = PRegSet::EMPTY;
                            return FastLocalOutcome::Fallback;
                        };
                        let from = if self.vreg_flags[vi] & VF_REMAT != 0 {
                            Loc::Remat(v.0)
                        } else {
                            debug_assert_ne!(self.home_slot[vi], NONE);
                            Loc::Stack(self.home_slot[vi])
                        };
                        out.edits.push(Edit { gap: i, from, to: Loc::Reg(r), class });
                        reg_owner[r.index()] = v.0;
                        self.cur_reg[vi] = r.0;
                        live_regs.insert(r);
                        out.used.insert(r);
                        pinned_use_regs.insert(r);
                        tick = tick.wrapping_add(1);
                        reg_tick[r.index()] = tick;
                        self.active_vregs.push(v.0);
                        r
                    };
                    out.allocs[oi] = pr;
                }

                // Step 5 (before terminator executes): flush unstored cross-block defs
                // and emit edge moves for block arguments into successor param slots.
                if is_term {
                    for r in live_regs.iter() {
                        let ov = reg_owner[r.index()] as usize;
                        if self.vreg_flags[ov] & VF_CROSS != 0 {
                            let class = f.vreg_class[ov];
                            self.spill_if_needed(ov, r, i, class, f.preserve_spills, &mut out.edits);
                        }
                    }
                    if bl.arg_len > 0 {
                        let s = f.succs[bl.succ_start as usize] as usize;
                        self.pm_in.clear();
                        for (&a, &par) in f.block_args(b).iter().zip(f.block_params(s)) {
                            let pi = par.index();
                            if self.vreg_flags[pi] & VF_USED == 0 {
                                continue;
                            }
                            let ai = a.index();
                            let class = f.vreg_class[pi];
                            let from = if self.home_reg[ai] != NO_REG {
                                Loc::Reg(PReg(self.home_reg[ai]))
                            } else if self.cur_reg[ai] != NO_REG {
                                Loc::Reg(PReg(self.cur_reg[ai]))
                            } else if self.vreg_flags[ai] & VF_REMAT != 0 {
                                Loc::Remat(a.0)
                            } else {
                                debug_assert_ne!(self.home_slot[ai], NONE);
                                Loc::Stack(self.home_slot[ai])
                            };
                            let to = if self.home_reg[pi] != NO_REG {
                                Loc::Reg(PReg(self.home_reg[pi]))
                            } else {
                                Loc::Stack(self.home_slot[pi])
                            };
                            if from != to {
                                self.pm_in.push((from, to, class));
                            }
                        }
                        if !self.pm_in.is_empty() {
                            self.pm_out.clear();
                            sequentialize_with_fanout(&self.pm_in, &mut self.pm_work, &mut self.pm_out);
                            for k in 0..self.pm_out.len() {
                                let (mut from, mut to, class) = self.pm_out[k];
                                if !vector_scratch
                                    && class == RegClass::Vector
                                    && (from == Loc::Scratch || to == Loc::Scratch)
                                {
                                    if self.vector_scratch_slot == NONE {
                                        self.vector_scratch_slot = self.alloc_slot(RegClass::Vector, false);
                                    }
                                    let vs = Loc::Stack(self.vector_scratch_slot);
                                    if from == Loc::Scratch {
                                        from = vs;
                                    }
                                    if to == Loc::Scratch {
                                        to = vs;
                                    }
                                }
                                out.edits.push(Edit { gap: i, from, to, class });
                            }
                        }
                    }
                }

                // Step 3.1: Spill and detach any live vreg whose register is clobbered
                // or written as a fixed physical Def by instruction `i`.
                let destroyed_scalar = clobbers.union(fixed_defs);
                let destroyed_vec = vec_clobbers.union(fixed_defs);
                if !destroyed_vec.is_empty() && !live_regs.is_empty() {
                    let check = live_regs.intersect(destroyed_vec);
                    for r in check.iter() {
                        let ov = reg_owner[r.index()] as usize;
                        let class = f.vreg_class[ov];
                        let destroyed = if class == RegClass::Vector { destroyed_vec } else { destroyed_scalar };
                        if destroyed.contains(r) {
                            if self.needed_after(ov, i) {
                                self.spill_if_needed(ov, r, i, class, f.preserve_spills, &mut out.edits);
                            }
                            reg_owner[r.index()] = NONE;
                            self.cur_reg[ov] = NO_REG;
                            live_regs.remove(r);
                        }
                    }
                }

                // Step 3.2: Release registers of block-local Use vregs that die at `i`
                // so normal `Def`s can immediately reuse them (free two-address / move coalescing).
                self.dying_local.clear();
                for &(_, v) in &vreg_uses {
                    let vi = v.index();
                    if self.vreg_flags[vi] & VF_CROSS == 0 && self.last_local_use[vi] == i {
                        let r = self.cur_reg[vi];
                        if r != NO_REG {
                            reg_owner[r as usize] = NONE;
                            self.cur_reg[vi] = NO_REG;
                            live_regs.remove(PReg(r));
                        }
                        if !f.preserve_spills && self.home_slot[vi] != NONE && !self.dying_local.contains(&v.0) {
                            self.dying_local.push(v.0);
                        }
                    }
                }
                // Also track block-local args whose final use is this block's edge.
                if is_term && bl.arg_len > 0 && !f.preserve_spills {
                    for &a in f.block_args(b) {
                        let ai = a.index();
                        if self.vreg_flags[ai] & VF_CROSS == 0
                            && self.last_local_use[ai] == i
                            && self.home_slot[ai] != NONE
                            && !self.dying_local.contains(&a.0)
                        {
                            self.dying_local.push(a.0);
                        }
                    }
                }

                // Step 3.3: Allocate `EarlyDef` vregs (cannot overlap any Use, fixed preg, or clobber).
                let mut assigned_defs = PRegSet::EMPTY;
                for &(oi, v) in &vreg_early_defs {
                    let vi = v.index();
                    if self.home_reg[vi] != NO_REG {
                        let r = PReg(self.home_reg[vi]);
                        out.allocs[oi] = r;
                        assigned_defs.insert(r);
                        continue;
                    }
                    let class = f.vreg_class[vi];
                    let bank = class.bank();
                    let cl = if class == RegClass::Vector { vec_clobbers } else { clobbers };
                    let forbidden = pinned_use_regs
                        .union(live_fixed_after)
                        .union(fixed_defs)
                        .union(assigned_defs)
                        .union(cl);
                    let next_call = self.next_call_after[i as usize];
                    let crosses_call = self.vreg_flags[vi] & VF_REMAT == 0
                        && self.last_local_use[vi] != NONE
                        && next_call != NONE
                        && next_call < self.last_local_use[vi];
                    let prefer_set = if crosses_call {
                        if class == RegClass::Vector { callee_vec } else { callee_scalar }
                    } else {
                        PRegSet::EMPTY
                    };
                    let Some(r) = self.pick_or_evict(
                        bank,
                        env,
                        forbidden,
                        PRegSet::EMPTY,
                        prefer_set,
                        None,
                        i,
                        false,
                        f,
                        &mut reg_owner,
                        &reg_tick,
                        &mut live_regs,
                        &mut out.edits,
                    ) else {
                        out.allocs.clear();
                        out.edits.clear();
                        out.num_spill_slots = 0;
                        out.used = PRegSet::EMPTY;
                        return FastLocalOutcome::Fallback;
                    };
                    out.allocs[oi] = r;
                    out.used.insert(r);
                    assigned_defs.insert(r);
                    self.stored[vi] = false;
                    if self.needed_after(vi, i) {
                        reg_owner[r.index()] = v.0;
                        self.cur_reg[vi] = r.0;
                        live_regs.insert(r);
                        tick = tick.wrapping_add(1);
                        reg_tick[r.index()] = tick;
                        self.active_vregs.push(v.0);
                    }
                }

                // Step 3.4: Allocate `Def` vregs (may reuse dying Use registers or move/reuse hints).
                for &(oi, v) in &vreg_defs {
                    let vi = v.index();
                    if self.home_reg[vi] != NO_REG {
                        let r = PReg(self.home_reg[vi]);
                        out.allocs[oi] = r;
                        assigned_defs.insert(r);
                        continue;
                    }
                    let class = f.vreg_class[vi];
                    let bank = class.bank();
                    let cl = if class == RegClass::Vector { vec_clobbers } else { clobbers };
                    let forbidden = live_fixed_after
                        .union(fixed_defs)
                        .union(assigned_defs)
                        .union(global_reserved)
                        .union(cl);
                    let mut hint = None;
                    if oi == op_start
                        && ri.flags & (INST_IS_MOVE | INST_REUSE_HINT) != 0
                        && ops.len() >= 2
                        && ops[1].kind == OperandKind::Use
                    {
                        let h1 = out.allocs[op_start + 1];
                        if alloc_mask[bank].contains(h1) && !forbidden.contains(h1) && !live_regs.contains(h1) {
                            hint = Some(h1);
                        } else if ri.flags & INST_REUSE_COMMUTES != 0
                            && ops.len() >= 3
                            && ops[2].kind == OperandKind::Use
                        {
                            let h2 = out.allocs[op_start + 2];
                            if alloc_mask[bank].contains(h2) && !forbidden.contains(h2) && !live_regs.contains(h2) {
                                hint = Some(h2);
                            }
                        }
                    }
                    let next_call = self.next_call_after[i as usize];
                    let crosses_call = self.vreg_flags[vi] & VF_REMAT == 0
                        && self.last_local_use[vi] != NONE
                        && next_call != NONE
                        && next_call < self.last_local_use[vi];
                    let prefer_set = if crosses_call {
                        if class == RegClass::Vector { callee_vec } else { callee_scalar }
                    } else {
                        PRegSet::EMPTY
                    };
                    let Some(r) = self.pick_or_evict(
                        bank,
                        env,
                        forbidden,
                        PRegSet::EMPTY,
                        prefer_set,
                        hint,
                        i,
                        false,
                        f,
                        &mut reg_owner,
                        &reg_tick,
                        &mut live_regs,
                        &mut out.edits,
                    ) else {
                        out.allocs.clear();
                        out.edits.clear();
                        out.num_spill_slots = 0;
                        out.used = PRegSet::EMPTY;
                        return FastLocalOutcome::Fallback;
                    };
                    out.allocs[oi] = r;
                    out.used.insert(r);
                    assigned_defs.insert(r);
                    self.stored[vi] = false;
                    if self.needed_after(vi, i) {
                        reg_owner[r.index()] = v.0;
                        self.cur_reg[vi] = r.0;
                        live_regs.insert(r);
                        tick = tick.wrapping_add(1);
                        reg_tick[r.index()] = tick;
                        self.active_vregs.push(v.0);
                    }
                }

                // Recycle stack slots of strictly block-local vregs whose final use
                // completed at instruction `i` (any reuse can only write at gap >= i + 1).
                if !self.dying_local.is_empty() {
                    for k in 0..self.dying_local.len() {
                        let vi = self.dying_local[k] as usize;
                        let slot = std::mem::replace(&mut self.home_slot[vi], NONE);
                        if slot != NONE {
                            if f.vreg_class[vi] == RegClass::Vector {
                                self.free_vec_slots.push(slot);
                            } else {
                                self.free_scalar_slots.push(slot);
                            }
                        }
                    }
                    self.dying_local.clear();
                }
            }

            // End of block `b`: clear block-local register ownership in O(active_vregs).
            for &v in &self.active_vregs {
                let vi = v as usize;
                let r = self.cur_reg[vi];
                if r != NO_REG {
                    reg_owner[r as usize] = NONE;
                    self.cur_reg[vi] = NO_REG;
                }
            }
            self.active_vregs.clear();
            live_regs = PRegSet::EMPTY;
        }

        out.num_spill_slots = self.num_slots;
        FastLocalOutcome::Allocated
    }
}
