//! Target-independent machine-level shrink-wrapping planner.

use std::collections::VecDeque;

use crate::{Edit, Loc, OperandKind, PReg, PRegSet, Reg};

const NONE: u32 = u32::MAX;
const MAX_GUARD_BLOCKS: usize = 8;
const MAX_CLONE_INSTS: usize = 16;

/// `FORGE_NO_SHRINK_WRAP=1` disables machine-level shrink-wrapping.
pub fn enabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !*OFF.get_or_init(|| std::env::var_os("FORGE_NO_SHRINK_WRAP").is_some_and(|v| v != "0"))
}

pub enum DeferredOp<I> {
    Inst(I),
    Edit(Edit),
}

pub struct PreBlock<I, E = ()> {
    pub orig_li: usize,
    pub emit_label: u32,
    pub edits: Vec<Edit>,
    pub extras: Vec<E>,
    pub insts: Vec<(u32, I)>,
}

pub struct ShrinkWrapPlan<I, E = ()> {
    pub pre_blocks: Vec<PreBlock<I, E>>,
    pub deferred: Vec<DeferredOp<I>>,
    pub post_blocks: Vec<usize>,
    pub prologue_label: u32,
    pub total_labels: usize,
    pub pre_forward: Vec<u32>,
}

pub type AliasMap = [Option<PReg>; 64];

#[inline]
pub fn resolve_alias(p: PReg, alias: &AliasMap) -> PReg {
    if (p.0 as usize) < 64 { alias[p.0 as usize].unwrap_or(p) } else { p }
}

#[inline]
pub fn clear_alias_source(alias: &mut AliasMap, src: PReg) {
    for slot in alias.iter_mut() {
        if *slot == Some(src) {
            *slot = None;
        }
    }
}

/// How an instruction in a guard block interacts with deferred sinking.
pub enum GuardSink<I, Imm> {
    /// Self-copy to drop silently.
    Skip,
    /// Pure register copy into a callee-saved register `rd` from `src`.
    Copy { rd: PReg, src: PReg, make_deferred: fn(Reg, Reg) -> I },
    /// Pure constant / symbol / in-arg load into a callee-saved register `rd`.
    DeferredConst { rd: PReg, imm: Option<Imm> },
    /// `StackAddr` writing `rd`.
    StackAddr { rd: PReg },
    /// Ordinary instruction executed before the prologue.
    Normal,
}

/// ISA-specific instruction classification and rewriting hooks for [`plan`].
pub trait ShrinkWrapIsa {
    type Inst: Copy;
    type Imm: Copy + PartialEq;
    type Extra;

    fn callee_saved(&self) -> PRegSet;
    fn is_forbidden_reg(&self, p: PReg) -> bool;
    fn can_redirect_cs_gpr(&self, p: PReg) -> bool;
    fn free_temps(&self, busy: PRegSet, sunk_srcs: PRegSet) -> Vec<PReg>;

    fn num_mblock_ids(&self) -> usize;
    fn block_id(&self, li: usize) -> u32;
    fn block_range(&self, li: usize) -> (u32, u32);
    fn inst(&self, i: u32) -> Self::Inst;
    fn visit_operands(&self, mi: &mut Self::Inst, f: &mut dyn FnMut(&mut Reg, OperandKind));

    fn is_ret(&self, mi: Self::Inst) -> bool;
    fn invoke_pad(&self, mi: Self::Inst) -> Option<u32>;
    /// Push forwarded successors of `mi` into `out`; return `true` if `mi` is a terminator.
    fn inst_succs(&self, mi: Self::Inst, forward: &[u32], out: &mut Vec<u32>) -> bool;
    fn make_jump(&self, target: u32) -> Self::Inst;
    fn jump_target(&self, mi: Self::Inst) -> Option<u32>;
    fn make_mov(&self, rd: PReg, rm: PReg) -> Self::Inst;

    fn entry_inst_forbidden(&self, mi: Self::Inst) -> bool;
    fn ret_inst_forbidden(&self, mi: Self::Inst) -> bool;
    fn pre_inst_forbidden(&self, mi: Self::Inst, deferred_only: PRegSet) -> bool;
    fn remat_inst_frame_free(&self, mi: Self::Inst) -> bool;
    fn rewrite_mem_operands(&self, mi: &mut Self::Inst, alias: &AliasMap, deferred_only: PRegSet) -> bool;
    fn classify_guard_sink(&self, mi: Self::Inst) -> GuardSink<Self::Inst, Self::Imm>;
    fn remat_imm(&self, _mi: Self::Inst) -> Option<Self::Imm> {
        None
    }
    fn simplify_ret_inst(&self, _mi: &mut Self::Inst, _deferred_only: PRegSet, _deferred_imm: &[Option<Self::Imm>; 64]) {}

    fn allow_diamonds(&self) -> bool {
        false
    }
    fn track_fallthrough(&self) -> bool {
        false
    }
    fn drop_empty_trailing_trampolines(&self) -> bool {
        false
    }

    fn ret_cand_extras(&self, _start: u32, _end: u32) -> bool {
        true
    }
    fn mark_block_extras(&self, _start: u32, _end: u32, _busy: &mut PRegSet) {}
    #[allow(clippy::too_many_arguments)]
    fn process_guard_extras(
        &self,
        _gap: u32,
        _remat_def: &[u32],
        _alias: &mut AliasMap,
        _deferred_only: PRegSet,
        _sunk_srcs: PRegSet,
        _pinned_temps: PRegSet,
        _owned_tmp: &AliasMap,
        _out: &mut Vec<Self::Extra>,
    ) -> bool {
        true
    }
    fn process_ret_extras(
        &self,
        _gap: u32,
        _remat_def: &[u32],
        _alias: &mut AliasMap,
        _deferred_only: PRegSet,
        _out: &mut Vec<Self::Extra>,
    ) -> bool {
        true
    }
}

type GuardTemps<'a, I> = (&'a mut PRegSet, &'a PRegSet, &'a mut Vec<PReg>, &'a mut AliasMap, &'a mut Vec<DeferredOp<I>>);

fn rewrite_pre_inst<T: ShrinkWrapIsa>(
    isa: &T,
    mi: &mut T::Inst,
    alias: &mut AliasMap,
    deferred_only: PRegSet,
    mut guard_temps: Option<GuardTemps<'_, T::Inst>>,
) -> bool {
    if isa.pre_inst_forbidden(*mi, deferred_only) || !isa.rewrite_mem_operands(mi, alias, deferred_only) {
        return false;
    }
    let mut cs_def: Option<PReg> = None;
    let mut def_count = 0usize;
    let mut has_early_def = false;
    let mut probe = *mi;
    isa.visit_operands(&mut probe, &mut |r, kind| {
        if r.is_virtual() {
            return;
        }
        let p = r.to_preg();
        match kind {
            OperandKind::Def => {
                def_count += 1;
                if isa.can_redirect_cs_gpr(p) {
                    cs_def = Some(p);
                }
            }
            OperandKind::EarlyDef => {
                def_count += 1;
                has_early_def = true;
            }
            OperandKind::Use => {}
        }
    });
    let redirect: Option<(PReg, PReg)> = if let (Some(d), Some((sunk_srcs, pinned_temps, free_temps, owned_tmp, deferred))) =
        (cs_def, guard_temps.as_mut())
        && def_count == 1
        && !has_early_def
        && !deferred_only.contains(d)
    {
        if let Some(existing) = owned_tmp[d.0 as usize]
            && alias[d.0 as usize] == Some(existing)
            && !pinned_temps.contains(existing)
        {
            Some((d, existing))
        } else if let Some(tmp) = free_temps.pop() {
            owned_tmp[d.0 as usize] = Some(tmp);
            sunk_srcs.insert(tmp);
            deferred.push(DeferredOp::Inst(isa.make_mov(d, tmp)));
            Some((d, tmp))
        } else {
            None
        }
    } else {
        None
    };

    let mut bad = false;
    let mut defs = PRegSet::EMPTY;
    let mut early_defs = PRegSet::EMPTY;
    let mut uses = PRegSet::EMPTY;
    let sunk_check = guard_temps.as_ref().map(|g| *g.0);
    isa.visit_operands(mi, &mut |r, kind| {
        if r.is_virtual() {
            bad = true;
            return;
        }
        let p = r.to_preg();
        match kind {
            OperandKind::Use => {
                if deferred_only.contains(p) {
                    bad = true;
                    return;
                }
                let mapped = resolve_alias(p, alias);
                if isa.is_forbidden_reg(mapped) {
                    bad = true;
                    return;
                }
                *r = Reg::preg(mapped);
                uses.insert(mapped);
            }
            OperandKind::Def | OperandKind::EarlyDef => {
                if kind == OperandKind::Def
                    && let Some((d, tmp)) = redirect
                    && p == d
                {
                    *r = Reg::preg(tmp);
                    defs.insert(tmp);
                    return;
                }
                if isa.is_forbidden_reg(p) || deferred_only.contains(p) || sunk_check.is_some_and(|s| s.contains(p)) {
                    bad = true;
                    return;
                }
                defs.insert(p);
                if kind == OperandKind::EarlyDef {
                    early_defs.insert(p);
                }
            }
        }
    });
    if bad || early_defs.iter().any(|p| uses.contains(p)) {
        return false;
    }
    if let Some((d, tmp)) = redirect {
        alias[d.0 as usize] = Some(tmp);
    } else if guard_temps.is_none() {
        for d in defs.iter() {
            clear_alias_source(alias, d);
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn analyze_guard_block<T: ShrinkWrapIsa>(
    isa: &T,
    li: usize,
    emit_label: u32,
    edits: &[Edit],
    remat_def: &[u32],
    alias: &mut AliasMap,
    deferred_only: &mut PRegSet,
    deferred_imm: &mut [Option<T::Imm>; 64],
    sunk_srcs: &mut PRegSet,
    pinned_temps: &mut PRegSet,
    free_temps: &mut Vec<PReg>,
    owned_tmp: &mut AliasMap,
    deferred: &mut Vec<DeferredOp<T::Inst>>,
) -> Option<PreBlock<T::Inst, T::Extra>> {
    let (start, end) = isa.block_range(li);
    if end <= start {
        return None;
    }
    let callee_saved = isa.callee_saved();
    let mut pre_edits = Vec::new();
    let mut pre_extras = Vec::new();
    let mut pre_insts = Vec::with_capacity((end - start) as usize);
    let mut ek = edits.partition_point(|e| e.gap < start);

    for i in start..end {
        while ek < edits.len() && edits[ek].gap == i {
            let mut e = edits[ek];
            ek += 1;
            match (e.from, e.to) {
                (Loc::Reg(src), Loc::Reg(dst)) if callee_saved.contains(dst) => {
                    if deferred_only.contains(src) {
                        return None;
                    }
                    let real_src = resolve_alias(src, alias);
                    if isa.is_forbidden_reg(real_src) {
                        return None;
                    }
                    e.from = Loc::Reg(real_src);
                    deferred.push(DeferredOp::Edit(e));
                    if (dst.0 as usize) < 64 {
                        alias[dst.0 as usize] = Some(real_src);
                        owned_tmp[dst.0 as usize] = None;
                        deferred_imm[dst.0 as usize] = None;
                    }
                    deferred_only.remove(dst);
                    sunk_srcs.insert(real_src);
                    pinned_temps.insert(real_src);
                    continue;
                }
                (Loc::Reg(src), Loc::Stack(_)) => {
                    if deferred_only.contains(src) {
                        return None;
                    }
                    let real_src = resolve_alias(src, alias);
                    if isa.is_forbidden_reg(real_src) {
                        return None;
                    }
                    e.from = Loc::Reg(real_src);
                    deferred.push(DeferredOp::Edit(e));
                    sunk_srcs.insert(real_src);
                    pinned_temps.insert(real_src);
                    continue;
                }
                (Loc::Remat(v), Loc::Reg(dst)) if callee_saved.contains(dst) => {
                    deferred.push(DeferredOp::Edit(e));
                    if (dst.0 as usize) < 64 {
                        alias[dst.0 as usize] = None;
                        owned_tmp[dst.0 as usize] = None;
                        let di = remat_def.get(v as usize).copied().unwrap_or(NONE);
                        deferred_imm[dst.0 as usize] = if di != NONE { isa.remat_imm(isa.inst(di)) } else { None };
                    }
                    deferred_only.insert(dst);
                    continue;
                }
                (Loc::Remat(_), Loc::Stack(_)) => {
                    deferred.push(DeferredOp::Edit(e));
                    continue;
                }
                _ => {}
            }
            match e.from {
                Loc::Reg(src) => {
                    if deferred_only.contains(src) {
                        return None;
                    }
                    let real = resolve_alias(src, alias);
                    if isa.is_forbidden_reg(real) {
                        return None;
                    }
                    e.from = Loc::Reg(real);
                }
                Loc::Stack(_) | Loc::RematBase(_, _) => return None,
                Loc::Remat(v) => {
                    let di = remat_def.get(v as usize).copied().unwrap_or(NONE);
                    if di == NONE || !isa.remat_inst_frame_free(isa.inst(di)) {
                        return None;
                    }
                }
                Loc::Scratch => {}
            }
            match e.to {
                Loc::Reg(dst) => {
                    if isa.is_forbidden_reg(dst) || sunk_srcs.contains(dst) || deferred_only.contains(dst) {
                        return None;
                    }
                }
                Loc::Stack(_) | Loc::Remat(_) | Loc::RematBase(_, _) => return None,
                Loc::Scratch => {}
            }
            pre_edits.push(e);
        }

        if !isa.process_guard_extras(i, remat_def, alias, *deferred_only, *sunk_srcs, *pinned_temps, owned_tmp, &mut pre_extras) {
            return None;
        }

        let mut mi = isa.inst(i);
        match isa.classify_guard_sink(mi) {
            GuardSink::Skip => continue,
            GuardSink::Copy { rd, src, make_deferred } => {
                if deferred_only.contains(src) {
                    return None;
                }
                let real_src = resolve_alias(src, alias);
                if isa.is_forbidden_reg(real_src) {
                    return None;
                }
                deferred.push(DeferredOp::Inst(make_deferred(Reg::preg(rd), Reg::preg(real_src))));
                if (rd.0 as usize) < 64 {
                    alias[rd.0 as usize] = Some(real_src);
                    owned_tmp[rd.0 as usize] = None;
                    deferred_imm[rd.0 as usize] = None;
                }
                deferred_only.remove(rd);
                sunk_srcs.insert(real_src);
                pinned_temps.insert(real_src);
                continue;
            }
            GuardSink::DeferredConst { rd, imm } => {
                deferred.push(DeferredOp::Inst(mi));
                if (rd.0 as usize) < 64 {
                    alias[rd.0 as usize] = None;
                    owned_tmp[rd.0 as usize] = None;
                    deferred_imm[rd.0 as usize] = imm;
                }
                deferred_only.insert(rd);
                continue;
            }
            GuardSink::StackAddr { rd } if !sunk_srcs.contains(rd) => {
                if isa.is_forbidden_reg(rd) && !callee_saved.contains(rd) {
                    return None;
                }
                deferred.push(DeferredOp::Inst(mi));
                if (rd.0 as usize) < 64 {
                    alias[rd.0 as usize] = None;
                    owned_tmp[rd.0 as usize] = None;
                    deferred_imm[rd.0 as usize] = None;
                }
                deferred_only.insert(rd);
                continue;
            }
            GuardSink::StackAddr { .. } | GuardSink::Normal => {}
        }

        if !rewrite_pre_inst(isa, &mut mi, alias, *deferred_only, Some((sunk_srcs, pinned_temps, free_temps, owned_tmp, deferred))) {
            return None;
        }
        pre_insts.push((i, mi));
    }

    Some(PreBlock { orig_li: li, emit_label, edits: pre_edits, extras: pre_extras, insts: pre_insts })
}

#[allow(clippy::too_many_arguments)]
fn analyze_ret_block<T: ShrinkWrapIsa>(
    isa: &T,
    li: usize,
    emit_label: u32,
    edits: &[Edit],
    remat_def: &[u32],
    mut alias: AliasMap,
    deferred_only: PRegSet,
    deferred_imm: &[Option<T::Imm>; 64],
) -> Option<(PreBlock<T::Inst, T::Extra>, AliasMap)> {
    let (start, end) = isa.block_range(li);
    if end <= start {
        return None;
    }
    let mut pre_edits = Vec::new();
    let mut pre_extras = Vec::new();
    let mut pre_insts = Vec::with_capacity((end - start) as usize);
    let mut ek = edits.partition_point(|e| e.gap < start);

    for i in start..end {
        while ek < edits.len() && edits[ek].gap == i {
            let mut e = edits[ek];
            ek += 1;
            match e.from {
                Loc::Reg(src) => {
                    if deferred_only.contains(src) {
                        return None;
                    }
                    let real = resolve_alias(src, &alias);
                    if isa.is_forbidden_reg(real) {
                        return None;
                    }
                    e.from = Loc::Reg(real);
                }
                Loc::Stack(_) | Loc::RematBase(_, _) => return None,
                Loc::Remat(v) => {
                    let di = remat_def.get(v as usize).copied().unwrap_or(NONE);
                    if di == NONE || !isa.remat_inst_frame_free(isa.inst(di)) {
                        return None;
                    }
                }
                Loc::Scratch => {}
            }
            match e.to {
                Loc::Reg(dst) => {
                    if isa.is_forbidden_reg(dst) || deferred_only.contains(dst) {
                        return None;
                    }
                    clear_alias_source(&mut alias, dst);
                }
                Loc::Stack(_) | Loc::Remat(_) | Loc::RematBase(_, _) => return None,
                Loc::Scratch => {}
            }
            pre_edits.push(e);
        }

        if !isa.process_ret_extras(i, remat_def, &mut alias, deferred_only, &mut pre_extras) {
            return None;
        }

        let mut mi = isa.inst(i);
        isa.simplify_ret_inst(&mut mi, deferred_only, deferred_imm);
        if !rewrite_pre_inst(isa, &mut mi, &mut alias, deferred_only, None) {
            return None;
        }
        pre_insts.push((i, mi));
    }

    Some((PreBlock { orig_li: li, emit_label, edits: pre_edits, extras: pre_extras, insts: pre_insts }, alias))
}

fn block_ret_candidate<T: ShrinkWrapIsa>(isa: &T, li: usize, edits: &[Edit], remat_def: &[u32]) -> bool {
    let (start, end) = isa.block_range(li);
    if end <= start {
        return false;
    }
    for i in start..end {
        let mut mi = isa.inst(i);
        if isa.ret_inst_forbidden(mi) {
            return false;
        }
        let mut bad = false;
        isa.visit_operands(&mut mi, &mut |r, kind| {
            if r.is_virtual() || (matches!(kind, OperandKind::Def | OperandKind::EarlyDef) && isa.is_forbidden_reg(r.to_preg())) {
                bad = true;
            }
        });
        if bad {
            return false;
        }
    }
    let mut ek = edits.partition_point(|e| e.gap < start);
    while ek < edits.len() && edits[ek].gap < end {
        let e = edits[ek];
        if matches!(e.from, Loc::Stack(_) | Loc::RematBase(_, _))
            || matches!(e.to, Loc::Stack(_) | Loc::Remat(_) | Loc::RematBase(_, _))
        {
            return false;
        }
        if let Loc::Reg(dst) = e.to
            && isa.is_forbidden_reg(dst)
        {
            return false;
        }
        if let Loc::Remat(v) = e.from {
            let di = remat_def.get(v as usize).copied().unwrap_or(NONE);
            if di == NONE || !isa.remat_inst_frame_free(isa.inst(di)) {
                return false;
            }
        }
        ek += 1;
    }
    isa.ret_cand_extras(start, end)
}

fn push_unique(v: &mut Vec<u32>, x: u32) {
    if !v.contains(&x) {
        v.push(x);
    }
}

/// Plans shrink-wrapping for `live` machine blocks using `isa`.
pub fn plan<T: ShrinkWrapIsa>(
    isa: &T,
    num_mblocks: usize,
    forward: &[u32],
    edits: &[Edit],
    remat_def: &[u32],
    live: &[usize],
) -> Option<ShrinkWrapPlan<T::Inst, T::Extra>> {
    if !enabled() || live.len() < 2 {
        return None;
    }
    // Zero-allocation fast reject on entry block and presence of a `Ret` candidate.
    {
        let (es, ee) = isa.block_range(live[0]);
        if ee <= es {
            return None;
        }
        for i in es..ee {
            if isa.entry_inst_forbidden(isa.inst(i)) {
                return None;
            }
        }
        let has_ret_cand = live[1..].iter().any(|&li| {
            let (s, e) = isa.block_range(li);
            e > s && isa.is_ret(isa.inst(e - 1)) && block_ret_candidate(isa, li, edits, remat_def)
        });
        if !has_ret_cand {
            return None;
        }
    }

    let num_ids = isa.num_mblock_ids();
    let entry_id = isa.block_id(live[0]);

    let mut index_of = vec![NONE; num_ids];
    for &li in live {
        index_of[isa.block_id(li) as usize] = li as u32;
    }
    let mut pads = vec![false; num_ids];
    for li in 0..num_mblocks {
        let (s, e) = isa.block_range(li);
        if e > s
            && let Some(pad) = isa.invoke_pad(isa.inst(e - 1))
        {
            pads[forward[pad as usize] as usize] = true;
        }
    }

    let mut succs: Vec<Vec<u32>> = vec![Vec::new(); num_ids];
    let mut preds: Vec<Vec<u32>> = vec![Vec::new(); num_ids];
    let mut fallthrough = vec![NONE; num_ids];
    let track_ft = isa.track_fallthrough();
    let mut tmp = Vec::new();
    for (pos, &li) in live.iter().enumerate() {
        let id = isa.block_id(li);
        let (s, e) = isa.block_range(li);
        let mut has_term = false;
        for i in s..e {
            tmp.clear();
            if isa.inst_succs(isa.inst(i), forward, &mut tmp) {
                has_term = true;
            }
            for &tgt in &tmp {
                push_unique(&mut succs[id as usize], tgt);
            }
        }
        if track_ft && !has_term {
            let &next_li = live.get(pos + 1)?;
            let next_id = forward[isa.block_id(next_li) as usize];
            fallthrough[id as usize] = next_id;
            push_unique(&mut succs[id as usize], next_id);
        }
        for &s in &succs[id as usize] {
            push_unique(&mut preds[s as usize], id);
        }
    }

    if !preds[entry_id as usize].is_empty() || pads[entry_id as usize] {
        return None;
    }

    let mut ret_cand = vec![false; num_ids];
    for &li in live {
        let id = isa.block_id(li) as usize;
        if !pads[id] && block_ret_candidate(isa, li, edits, remat_def) {
            ret_cand[id] = true;
        }
    }
    let mut ret_only = vec![false; num_ids];
    for &li in live {
        let id = isa.block_id(li) as usize;
        let (_, e) = isa.block_range(li);
        if ret_cand[id] && isa.is_ret(isa.inst(e - 1)) {
            ret_only[id] = true;
        }
    }
    for _ in 0..4 {
        let mut changed = false;
        for &li in live {
            let id = isa.block_id(li) as usize;
            if ret_cand[id] && !ret_only[id] && !succs[id].is_empty() && succs[id].iter().all(|&s| ret_only[s as usize]) {
                ret_only[id] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    if ret_only[entry_id as usize] {
        return None;
    }

    let mut busy_temps = PRegSet::EMPTY;
    let mark_block_temps = |li: usize, busy: &mut PRegSet| {
        let (s, e) = isa.block_range(li);
        for i in s..e {
            let mut mi = isa.inst(i);
            isa.visit_operands(&mut mi, &mut |r, _| {
                if !r.is_virtual() {
                    busy.insert(r.to_preg());
                }
            });
        }
        let mut ek = edits.partition_point(|ed| ed.gap < s);
        while ek < edits.len() && edits[ek].gap < e {
            for loc in [edits[ek].from, edits[ek].to] {
                match loc {
                    Loc::Reg(p) | Loc::RematBase(_, Some(p)) => busy.insert(p),
                    Loc::Stack(_) | Loc::Scratch | Loc::Remat(_) | Loc::RematBase(_, None) => {}
                }
            }
            ek += 1;
        }
        isa.mark_block_extras(s, e, busy);
    };
    for &li in live {
        if ret_only[isa.block_id(li) as usize] {
            mark_block_temps(li, &mut busy_temps);
        }
    }

    let mut guards: Vec<u32> = Vec::new();
    let mut guard_blocks: Vec<PreBlock<T::Inst, T::Extra>> = Vec::new();
    let mut guard_aliases: Vec<AliasMap> = Vec::new();
    let mut guard_deferred_only: Vec<PRegSet> = Vec::new();
    let mut guard_deferred_imm: Vec<[Option<T::Imm>; 64]> = Vec::new();
    let mut guard_deferred_len: Vec<usize> = Vec::new();
    let mut in_guards = vec![false; num_ids];

    let mut alias: AliasMap = [None; 64];
    let mut owned_tmp: AliasMap = [None; 64];
    let mut deferred_only = PRegSet::EMPTY;
    let mut deferred_imm: [Option<T::Imm>; 64] = [None; 64];
    let mut sunk_srcs = PRegSet::EMPTY;
    let mut pinned_temps = PRegSet::EMPTY;
    let mut deferred: Vec<DeferredOp<T::Inst>> = Vec::new();

    let mut cur = entry_id;
    let mut any_ret = false;
    let mut best: Option<(usize, u32)> = None;

    while guards.len() < MAX_GUARD_BLOCKS {
        let li = index_of[cur as usize];
        if li == NONE || pads[cur as usize] {
            break;
        }
        mark_block_temps(li as usize, &mut busy_temps);
        let mut free_temps = isa.free_temps(busy_temps, sunk_srcs);
        let saved_def_len = deferred.len();
        let Some(mut pb) = analyze_guard_block(
            isa,
            li as usize,
            cur,
            edits,
            remat_def,
            &mut alias,
            &mut deferred_only,
            &mut deferred_imm,
            &mut sunk_srcs,
            &mut pinned_temps,
            &mut free_temps,
            &mut owned_tmp,
            &mut deferred,
        ) else {
            deferred.truncate(saved_def_len);
            break;
        };
        if fallthrough[cur as usize] != NONE {
            let last_i = isa.block_range(li as usize).1 - 1;
            pb.insts.push((last_i, isa.make_jump(fallthrough[cur as usize])));
        }

        guards.push(cur);
        in_guards[cur as usize] = true;
        guard_blocks.push(pb);
        guard_aliases.push(alias);
        guard_deferred_only.push(deferred_only);
        guard_deferred_imm.push(deferred_imm);
        guard_deferred_len.push(deferred.len());

        let mut others: [u32; 2] = [NONE; 2];
        let mut other_count = 0usize;
        for &s in &succs[cur as usize] {
            if ret_only[s as usize] {
                any_ret = true;
            } else {
                if other_count < 2 {
                    others[other_count] = s;
                }
                other_count += 1;
            }
        }
        if other_count == 1 {
            let next_other = others[0];
            if next_other == NONE || in_guards[next_other as usize] || index_of[next_other as usize] == NONE {
                break;
            }
            if any_ret {
                best = Some((guards.len(), next_other));
            }
            if !ret_only[next_other as usize] && preds[next_other as usize].iter().all(|&p| in_guards[p as usize]) {
                cur = next_other;
            } else {
                break;
            }
        } else if other_count == 2 && isa.allow_diamonds() {
            let (s0, s1) = (others[0], others[1]);
            let mut arms: Vec<u32> = Vec::new();
            let mut join = NONE;
            if s0 != s1
                && !in_guards[s0 as usize]
                && !in_guards[s1 as usize]
                && !pads[s0 as usize]
                && !pads[s1 as usize]
                && index_of[s0 as usize] != NONE
                && index_of[s1 as usize] != NONE
            {
                if preds[s0 as usize].len() == 1
                    && preds[s0 as usize][0] == cur
                    && preds[s1 as usize].len() == 1
                    && preds[s1 as usize][0] == cur
                    && succs[s0 as usize].len() == 1
                    && succs[s1 as usize].len() == 1
                    && succs[s0 as usize][0] == succs[s1 as usize][0]
                {
                    let j = succs[s0 as usize][0];
                    if j != cur
                        && !in_guards[j as usize]
                        && !ret_only[j as usize]
                        && !pads[j as usize]
                        && index_of[j as usize] != NONE
                        && preds[j as usize].iter().all(|&p| p == s0 || p == s1 || in_guards[p as usize])
                    {
                        arms.extend([s0, s1]);
                        join = j;
                    }
                } else if preds[s0 as usize].len() == 1
                    && preds[s0 as usize][0] == cur
                    && succs[s0 as usize].len() == 1
                    && succs[s0 as usize][0] == s1
                    && preds[s1 as usize].iter().all(|&p| p == cur || p == s0 || in_guards[p as usize])
                {
                    arms.push(s0);
                    join = s1;
                } else if preds[s1 as usize].len() == 1
                    && preds[s1 as usize][0] == cur
                    && succs[s1 as usize].len() == 1
                    && succs[s1 as usize][0] == s0
                    && preds[s0 as usize].iter().all(|&p| p == cur || p == s1 || in_guards[p as usize])
                {
                    arms.push(s1);
                    join = s0;
                }
            }
            if join == NONE || guards.len() + arms.len() >= MAX_GUARD_BLOCKS {
                break;
            }
            let saved_def_len = deferred.len();
            let mut arm_pbs: Vec<(u32, PreBlock<T::Inst, T::Extra>)> = Vec::with_capacity(arms.len());
            let mut arms_ok = true;
            for &arm in &arms {
                let arm_li = index_of[arm as usize];
                let (mut arm_alias, mut arm_deferred_only, mut arm_deferred_imm) = (alias, deferred_only, deferred_imm);
                let (mut arm_sunk, mut arm_pinned, mut arm_owned) = (sunk_srcs, pinned_temps, owned_tmp);
                let mut arm_free: Vec<PReg> = Vec::new();
                let Some(mut apb) = analyze_guard_block(
                    isa,
                    arm_li as usize,
                    arm,
                    edits,
                    remat_def,
                    &mut arm_alias,
                    &mut arm_deferred_only,
                    &mut arm_deferred_imm,
                    &mut arm_sunk,
                    &mut arm_pinned,
                    &mut arm_free,
                    &mut arm_owned,
                    &mut deferred,
                ) else {
                    arms_ok = false;
                    break;
                };
                if deferred.len() != saved_def_len
                    || arm_alias != alias
                    || arm_deferred_only != deferred_only
                    || arm_deferred_imm != deferred_imm
                {
                    arms_ok = false;
                    break;
                }
                if fallthrough[arm as usize] != NONE {
                    let last_i = isa.block_range(arm_li as usize).1 - 1;
                    apb.insts.push((last_i, isa.make_jump(fallthrough[arm as usize])));
                }
                arm_pbs.push((arm, apb));
            }
            if !arms_ok {
                deferred.truncate(saved_def_len);
                break;
            }
            for (arm, apb) in arm_pbs {
                mark_block_temps(index_of[arm as usize] as usize, &mut busy_temps);
                guards.push(arm);
                in_guards[arm as usize] = true;
                guard_blocks.push(apb);
                guard_aliases.push(alias);
                guard_deferred_only.push(deferred_only);
                guard_deferred_imm.push(deferred_imm);
                guard_deferred_len.push(deferred.len());
            }
            if any_ret {
                best = Some((guards.len(), join));
            }
            cur = join;
        } else {
            break;
        }
    }

    let (guard_len, prologue_block) = best?;
    guards.truncate(guard_len);
    guard_blocks.truncate(guard_len);
    guard_aliases.truncate(guard_len);
    guard_deferred_only.truncate(guard_len);
    guard_deferred_imm.truncate(guard_len);
    deferred.truncate(guard_deferred_len[guard_len - 1]);
    in_guards.fill(false);
    for &g in &guards {
        in_guards[g as usize] = true;
    }

    let mut ret_closure: Vec<u32> = Vec::new();
    let mut in_ret = vec![false; num_ids];
    for &g in guards.iter().rev() {
        let mut queue: VecDeque<u32> = VecDeque::new();
        for &s in &succs[g as usize] {
            if ret_only[s as usize] && !in_ret[s as usize] {
                in_ret[s as usize] = true;
                queue.push_back(s);
            }
        }
        while let Some(r) = queue.pop_front() {
            ret_closure.push(r);
            for &s in &succs[r as usize] {
                if ret_only[s as usize] && !in_ret[s as usize] {
                    in_ret[s as usize] = true;
                    queue.push_back(s);
                }
            }
        }
    }
    if ret_closure.is_empty() {
        return None;
    }

    let mut body_reachable = vec![false; num_ids];
    let mut stack = vec![prologue_block];
    body_reachable[prologue_block as usize] = true;
    while let Some(b) = stack.pop() {
        for &s in &succs[b as usize] {
            if !body_reachable[s as usize] {
                body_reachable[s as usize] = true;
                stack.push(s);
            }
        }
    }
    let mut clone_insts = 0usize;
    for &r in &ret_closure {
        if body_reachable[r as usize] {
            let (s, e) = isa.block_range(index_of[r as usize] as usize);
            clone_insts += (e - s) as usize;
            if clone_insts > MAX_CLONE_INSTS {
                return None;
            }
        }
    }

    let prologue_label = num_ids as u32;
    let mut next_label = prologue_label + 1;
    let mut clone_label = vec![NONE; num_ids];
    for &r in &ret_closure {
        if body_reachable[r as usize] {
            clone_label[r as usize] = next_label;
            next_label += 1;
        }
    }

    let mut ret_in_alias: Vec<Option<AliasMap>> = vec![None; num_ids];
    let mut ret_in_deferred: Vec<PRegSet> = vec![PRegSet::EMPTY; num_ids];
    let mut ret_in_imm: Vec<Option<[Option<T::Imm>; 64]>> = vec![None; num_ids];
    fn intersect_arr<X: PartialEq>(a: &mut [Option<X>; 64], b: &[Option<X>; 64]) {
        for k in 0..64 {
            if a[k] != b[k] {
                a[k] = None;
            }
        }
    }
    for (gi, &g) in guards.iter().enumerate() {
        for &s in &succs[g as usize] {
            if in_ret[s as usize] {
                match &mut ret_in_alias[s as usize] {
                    Some(cur) => intersect_arr(cur, &guard_aliases[gi]),
                    slot => *slot = Some(guard_aliases[gi]),
                }
                match &mut ret_in_imm[s as usize] {
                    Some(cur) => intersect_arr(cur, &guard_deferred_imm[gi]),
                    slot => *slot = Some(guard_deferred_imm[gi]),
                }
                ret_in_deferred[s as usize] = ret_in_deferred[s as usize].union(guard_deferred_only[gi]);
            }
        }
    }
    let mut ret_in_deg = vec![0usize; num_ids];
    for &r in &ret_closure {
        for &s in &succs[r as usize] {
            if in_ret[s as usize] {
                ret_in_deg[s as usize] += 1;
            }
        }
    }
    let mut topo_q: VecDeque<u32> = ret_closure.iter().copied().filter(|&r| ret_in_deg[r as usize] == 0).collect();
    let mut ret_rewritten: Vec<Option<PreBlock<T::Inst, T::Extra>>> = (0..num_ids).map(|_| None).collect();
    let mut visited_ret = 0usize;
    while let Some(r) = topo_q.pop_front() {
        visited_ret += 1;
        let in_al = ret_in_alias[r as usize]?;
        let def_only = ret_in_deferred[r as usize];
        let in_imm = ret_in_imm[r as usize].unwrap_or([None; 64]);
        let lbl = if clone_label[r as usize] != NONE { clone_label[r as usize] } else { r };
        let (mut pb, out_al) = analyze_ret_block(isa, index_of[r as usize] as usize, lbl, edits, remat_def, in_al, def_only, &in_imm)?;
        if fallthrough[r as usize] != NONE {
            let last_i = isa.block_range(index_of[r as usize] as usize).1 - 1;
            pb.insts.push((last_i, isa.make_jump(fallthrough[r as usize])));
        }
        ret_rewritten[r as usize] = Some(pb);
        for &s in &succs[r as usize] {
            if in_ret[s as usize] {
                match &mut ret_in_alias[s as usize] {
                    Some(cur) => intersect_arr(cur, &out_al),
                    slot => *slot = Some(out_al),
                }
                match &mut ret_in_imm[s as usize] {
                    Some(cur) => intersect_arr(cur, &in_imm),
                    slot => *slot = Some(in_imm),
                }
                ret_in_deferred[s as usize] = ret_in_deferred[s as usize].union(def_only);
                ret_in_deg[s as usize] -= 1;
                if ret_in_deg[s as usize] == 0 {
                    topo_q.push_back(s);
                }
            }
        }
    }
    if visited_ret != ret_closure.len() {
        return None;
    }

    let mut pre_forward = forward[..num_ids].to_vec();
    for dst in &mut pre_forward {
        let t = *dst;
        if t == prologue_block {
            *dst = prologue_label;
        } else if (t as usize) < num_ids && clone_label[t as usize] != NONE {
            *dst = clone_label[t as usize];
        }
    }
    for l in num_ids as u32..next_label {
        pre_forward.push(l);
    }

    if isa.drop_empty_trailing_trampolines() {
        while guard_blocks.len() > 1 {
            let is_empty_trampoline = guard_blocks.last().is_some_and(|pb| {
                pb.edits.is_empty()
                    && matches!(pb.insts.as_slice(), [(_, mi)] if isa.jump_target(*mi).is_some_and(|t| pre_forward[t as usize] == prologue_label))
            });
            if !is_empty_trampoline {
                break;
            }
            let dropped = guard_blocks.pop().unwrap().emit_label;
            for dst in &mut pre_forward {
                if *dst == dropped {
                    *dst = prologue_label;
                }
            }
        }
    }

    let mut pre_blocks = Vec::with_capacity(guard_blocks.len() + ret_closure.len());
    pre_blocks.extend(guard_blocks);
    for &r in &ret_closure {
        pre_blocks.push(ret_rewritten[r as usize].take()?);
    }

    let mut post_blocks = Vec::with_capacity(live.len());
    let mut placed = vec![false; num_ids];
    let mut cur = prologue_block;
    while cur != NONE && !placed[cur as usize] {
        let li = index_of[cur as usize];
        if li == NONE || in_guards[cur as usize] || (in_ret[cur as usize] && !body_reachable[cur as usize]) {
            return None;
        }
        post_blocks.push(li as usize);
        placed[cur as usize] = true;
        cur = fallthrough[cur as usize];
    }
    for &li in live {
        let id = isa.block_id(li);
        if placed[id as usize] || in_guards[id as usize] || (in_ret[id as usize] && !body_reachable[id as usize]) {
            continue;
        }
        post_blocks.push(li);
    }
    if track_ft {
        for (pos, &li) in post_blocks.iter().enumerate() {
            let ft = fallthrough[isa.block_id(li) as usize];
            if ft != NONE && post_blocks.get(pos + 1).is_none_or(|&n| forward[isa.block_id(n) as usize] != ft) {
                return None;
            }
        }
    }

    Some(ShrinkWrapPlan {
        pre_blocks,
        deferred,
        post_blocks,
        prologue_label,
        total_labels: next_label as usize,
        pre_forward,
    })
}
