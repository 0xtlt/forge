//! Copy optimizations for moves of large values (`memcpy`).
//!
//! * **Call-slot (`sret`) elision** ([`elide_call_slots`]): writes `sret` calls directly
//!   into the destination slot when the temporary has no other uses and `dst` is untouched.
//! * **Slot merging** ([`merge_slots`], [`merge_renamed_slots`]): rewrites accesses of a
//!   non-escaping temporary slot `S` copied whole into `D+k` (straight-line or loop-built)
//!   to address `D+k` directly.
//! * **Return-slot building** ([`merge_into_return_slot`]): builds a `noalias` `sret` result
//!   directly in the caller's return slot across branches and loops.
//! * **Join-copy pushing** ([`push_join_copies`]): pushes a join-head slot copy into
//!   unconditional predecessors to expose self-copies and forwarding.
//! * **Build in place** ([`build_in_place`]): sinks dominating stores / single bulk write of
//!   a non-escaping slot to its single `memcpy` out.
//! * **Copy forwarding** ([`forward`]): forwards loads and copies from `B` to `A` after
//!   `memcpy B, A, n` while neither range is clobbered.
//! * **Narrow copies** ([`narrow_copies`]): splits copies out of non-escaping slots to only
//!   their written byte ranges so uninitialized padding is skipped.

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::alias::{AliasInfo, Base, Loc, decompose, loc};
use crate::util::*;

/// Stack slot that `v` derives from via `StackAddr` and constant `iadd`/`isub`
/// offsets, matching `AliasInfo`'s `slot_of` walk.
fn direct_slot_of(f: &Function, mut v: Value, resolved: bool) -> Option<StackSlot> {
    let is_iconst = |x: Value| matches!(f.value_inst_data(x), Some(InstData::Iconst { .. }));
    for _ in 0..64 {
        if !resolved {
            v = f.resolve(v);
        }
        let d = f.value_inst_data(v)?;
        match *d {
            InstData::StackAddr { slot, .. } => return Some(slot),
            InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                if is_iconst(y) {
                    v = x;
                } else if is_iconst(x) {
                    v = y;
                } else {
                    return None;
                }
            }
            InstData::Binary { op: BinaryOp::Isub, args: [x, y] } if is_iconst(y) => {
                v = x;
            }
            _ => return None,
        }
    }
    None
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    // Each transformation starts from a copy with a known, nonzero length.
    // Collect candidate signals without building CFG or alias facts first.
    let resolved = crate::util::pipe_operands_resolved(f);
    let has_slots = !f.slots.is_empty();
    let entry = f.layout.first().copied();
    let mut copy_count = 0u32;
    let mut has_load = false;
    let mut may_forward = false;
    let mut copy_dsts: SmallVec<[(Inst, Loc); 16]> = SmallVec::new();
    let mut has_slot_to_slot = false;
    let mut slot_to_slot_src_mask = 0u64;
    let mut slot_to_slot_src_high = false;
    let mut has_rename_cand = false;
    let mut has_sret_call = false;
    let return_slot = return_slot_of(f);
    let mut has_return_cand = false;
    let mut slot_src_mask = 0u64;
    let mut slot_src_high = false;
    let mut narrow_src_mask = 0u64;
    let mut narrow_src_high = false;
    let mut entry_escaped = 0u64;
    for &b in &f.layout {
        let is_entry = has_slots && Some(b) == entry;
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Load { flags, .. } if !flags.contains(MemFlags::VOLATILE) => {
                    has_load = true;
                }
                InstData::MemOp { kind: MemOpKind::Copy, args: [d, s, n] } => {
                    if let Some(len) = const_len(f, n) {
                        copy_count += 1;
                        let dl = loc(f, d, 0, len);
                        let sl = loc(f, s, 0, len);
                        if dl.base != Base::Unknown
                            && sl.base != Base::Unknown
                            && !(dl.base == sl.base && dl.overlaps(&sl, f.ptr_32))
                            && !may_forward
                        {
                            if copy_dsts.len() < 16 {
                                copy_dsts.push((i, dl));
                            } else {
                                may_forward = true;
                            }
                        }
                        if has_slots {
                            match sl.base {
                                Base::Slot(ss) => {
                                    has_return_cand |= return_slot.is_some_and(|ret| is_return_copy(f, ret, &dl, &sl));
                                    if ss.index() < 64 {
                                        slot_src_mask |= 1u64 << ss.index();
                                    } else {
                                        slot_src_high = true;
                                    }
                                    if len >= NARROW_MIN_SAVED as u64 {
                                        if ss.index() < 64 {
                                            narrow_src_mask |= 1u64 << ss.index();
                                        } else {
                                            narrow_src_high = true;
                                        }
                                    }
                                    if let Base::Slot(sd) = dl.base
                                        && ss != sd
                                    {
                                        has_slot_to_slot = true;
                                        if ss.index() < 64 {
                                            slot_to_slot_src_mask |= 1u64 << ss.index();
                                        } else {
                                            slot_to_slot_src_high = true;
                                        }
                                        if !has_rename_cand && sl.off == 0 && dl.off == 0 {
                                            let (ssz, sal) = (f.slots[ss.index()].size, f.slots[ss.index()].align);
                                            let (dsz, dal) = (f.slots[sd.index()].size, f.slots[sd.index()].align);
                                            if ssz >= MERGE_RENAME_MIN && len == u64::from(ssz) && ssz == dsz && sal == dal {
                                                has_rename_cand = true;
                                            }
                                        }
                                    }
                                }
                                Base::Unknown => slot_src_high = true,
                                _ => {}
                            }
                        }
                    }
                }
                InstData::Call { callee, args } if has_slots => {
                    if !has_sret_call
                        && cx.decls.func(callee).sig.params.iter().any(|p| p.purpose == ArgPurpose::StructReturn)
                    {
                        has_sret_call = true;
                    }
                    if is_entry {
                        for &a in f.list(args) {
                            if let Some(s) = direct_slot_of(f, a, resolved)
                                && s.index() < 64
                            {
                                entry_escaped |= 1u64 << s.index();
                            }
                        }
                    }
                }
                InstData::CallIndirect { callee, args, .. } if is_entry => {
                    if let Some(s) = direct_slot_of(f, callee, resolved)
                        && s.index() < 64
                    {
                        entry_escaped |= 1u64 << s.index();
                    }
                    for &a in f.list(args) {
                        if let Some(s) = direct_slot_of(f, a, resolved)
                            && s.index() < 64
                        {
                            entry_escaped |= 1u64 << s.index();
                        }
                    }
                }
                InstData::Return { args } if is_entry => {
                    for &a in f.list(args) {
                        if let Some(s) = direct_slot_of(f, a, resolved)
                            && s.index() < 64
                        {
                            entry_escaped |= 1u64 << s.index();
                        }
                    }
                }
                InstData::Store { value, .. } if is_entry => {
                    if let Some(s) = direct_slot_of(f, value, resolved)
                        && s.index() < 64
                    {
                        entry_escaped |= 1u64 << s.index();
                    }
                }
                _ => {}
            }
        }
    }
    if copy_count == 0 {
        return false;
    }
    let has_unescaped_slot_src = has_slots && (slot_src_high || (slot_src_mask & !entry_escaped) != 0);
    let has_narrow_cand = has_slots && (narrow_src_high || (narrow_src_mask & !entry_escaped) != 0);
    let has_merge_slot_cand = has_slots && (slot_to_slot_src_high || (slot_to_slot_src_mask & !entry_escaped) != 0);
    if !may_forward && !copy_dsts.is_empty() && (has_load || copy_count >= 2) {
        'fwd_scan: for &b in &f.layout {
            for &i in f.block_insts(b) {
                match *f.inst(i) {
                    InstData::Load { ty, flags, addr, offset } if !flags.contains(MemFlags::VOLATILE) => {
                        let l = loc(f, addr, offset as i64, ty.bytes() as u64);
                        if l.base != Base::Unknown && copy_dsts.iter().any(|(_, dl)| dl.covers(&l)) {
                            may_forward = true;
                            break 'fwd_scan;
                        }
                    }
                    InstData::MemOp { kind: MemOpKind::Copy, args: [_, s, n] } if copy_count >= 2 => {
                        if let Some(len) = const_len(f, n) {
                            let sl = loc(f, s, 0, len);
                            if sl.base != Base::Unknown
                                && copy_dsts.iter().any(|(ci, dl)| *ci != i && dl.covers(&sl))
                            {
                                may_forward = true;
                                break 'fwd_scan;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    if !has_slots {
        if !may_forward {
            return false;
        }
        let ana = crate::util::analyses_rpo(f);
        let shared = AliasInfo::try_shared(f, true);
        let owned;
        let alias: &AliasInfo = match &shared {
            Some(s) => s,
            None => {
                owned = AliasInfo::shared_recycled(f, ana.rpo(), cx, true);
                &owned
            }
        };
        return forward(f, cx, alias, &ana);
    }
    // Call-slot (`sret`) elision and slot merging first: forwarding would turn
    // reads of the final destination into reads of the temporary and keep it alive.
    let mut changed = has_slot_to_slot && has_sret_call && elide_call_slots(f, cx);
    if changed {
        crate::alias::forget_shared();
    }
    if (has_merge_slot_cand || changed) && merge_slots(f) {
        changed = true;
    }
    if (has_rename_cand || changed) && merge_renamed_slots(f, cx) {
        changed = true;
        crate::alias::forget_shared();
    }
    if has_return_cand && merge_into_return_slot(f, cx, !changed) {
        changed = true;
        crate::alias::forget_shared();
    }
    if has_slot_to_slot && push_join_copies(f) {
        changed = true;
        crate::alias::forget_shared();
        if has_sret_call && elide_call_slots(f, cx) {
            crate::alias::forget_shared();
        }
    }
    if !changed && !has_unescaped_slot_src && !may_forward {
        return false;
    }
    let ana = crate::util::analyses_rpo(f);
    let shared = AliasInfo::try_shared(f, !changed);
    let mut owned = None;
    let alias_ref: &AliasInfo = match &shared {
        Some(s) => s,
        None => owned.insert(AliasInfo::shared_recycled(f, ana.rpo(), cx, !changed)),
    };
    let built = (changed || has_unescaped_slot_src) && build_in_place(f, cx, alias_ref, &ana);
    if built {
        drop(shared);
        changed = true;
        owned = Some(AliasInfo::shared_recycled(f, ana.rpo(), cx, false));
        let alias = owned.as_ref().unwrap();
        if forward(f, cx, alias, &ana) {
            let (escaped, slots) = AliasInfo::slots(f);
            narrow_copies(f, &escaped, &slots);
            return true;
        }
        return narrow_copies(f, &alias.escaped, &alias.slot_of) || changed;
    }
    // Only reuse the slot facts while the instructions that produced them
    // are unchanged. Forwarding can introduce a new address or remove a copy.
    if (changed || may_forward) && forward(f, cx, alias_ref, &ana) {
        drop(shared);
        let (escaped, slots) = AliasInfo::slots(f);
        narrow_copies(f, &escaped, &slots);
        return true;
    }
    ((changed || has_narrow_cand) && narrow_copies(f, &alias_ref.escaped, &alias_ref.slot_of)) || changed
}

/// Pushes a join-head slot-to-slot `memcpy` into unconditional predecessors when it
/// cancels a reverse copy or exposes forwarding in nearly all predecessors.
fn block_head_slot_copy(f: &Function, j: Block) -> Option<(usize, Inst)> {
    for (idx, &i) in f.block_insts(j).iter().enumerate() {
        match *f.inst(i) {
            InstData::Iconst { .. }
            | InstData::Fconst { .. }
            | InstData::Vconst { .. }
            | InstData::StackAddr { .. }
            | InstData::SymbolAddr { .. }
            | InstData::TlsAddr { .. }
            | InstData::Unary { .. }
            | InstData::Icmp { .. }
            | InstData::Fcmp { .. }
            | InstData::Select { .. } => {}
            InstData::Binary { op, .. } if !matches!(op, BinaryOp::Sdiv | BinaryOp::Udiv | BinaryOp::Srem | BinaryOp::Urem) => {}
            InstData::MemOp { kind: MemOpKind::Copy, args: [dv, sv, nv] } => {
                let len = const_len(f, nv)?;
                if len < 16 {
                    return None;
                }
                let (Base::Slot(sd), _) = decompose(f, dv, 0) else { return None };
                let (Base::Slot(ss), _) = decompose(f, sv, 0) else { return None };
                return (sd != ss).then_some((idx, i));
            }
            _ => break,
        }
    }
    None
}

fn push_join_copies(f: &mut Function) -> bool {
    // Needs at least two predecessors jumping into a join block.
    if f.layout.len() < 3 {
        return false;
    }
    // Quick check without building CFG: is there any non-entry block whose
    // leading memory op is a >= 16-byte slot-to-slot copy?
    if !f.layout.iter().skip(1).any(|&j| block_head_slot_copy(f, j).is_some()) {
        return false;
    }
    let mut changed = false;
    for _ in 0..4 {
        let cfg = forge_ir::analysis::Cfg::compute(f);
        let mut step = false;
        let layout: Vec<Block> = f.layout.clone();
        for j in layout {
            let preds = cfg.preds(j);
            if preds.len() < 2 || preds.len() > 8 {
                continue;
            }
            if preds.iter().any(|&p| {
                p == j
                    || !matches!(
                        f.terminator(p).map(|t| f.inst(t)),
                        Some(InstData::Jump { dest }) if dest.block == j
                    )
            }) {
                continue;
            }
            let Some((cidx, ci)) = block_head_slot_copy(f, j) else { continue };
            let InstData::MemOp { kind: MemOpKind::Copy, args: [dv, sv, nv] } = *f.inst(ci) else { continue };
            let Some(len) = const_len(f, nv) else { continue };
            let (Base::Slot(sd), doff) = decompose(f, dv, 0) else { continue };
            let (Base::Slot(ss), soff) = decompose(f, sv, 0) else { continue };
            let (Ok(doff32), Ok(soff32)) = (i32::try_from(doff), i32::try_from(soff)) else { continue };
            let dl = Loc { base: Base::Slot(sd), off: doff, size: len };
            let sl = Loc { base: Base::Slot(ss), off: soff, size: len };

            // Check that no predecessor ends `sd` or `ss` before jumping to `j`,
            // and count how many predecessors have a reverse copy or forwardable copy.
            let mut has_reverse = false;
            let mut fwd_count = 0usize;
            let mut ok = true;
            for &p in preds {
                let pinsts = f.block_insts(p);
                let mut found_pred_copy = false;
                for &pi in pinsts.iter().rev().skip(1) {
                    match *f.inst(pi) {
                        InstData::Lifetime { kind: LifetimeKind::End, slot } if slot == sd || slot == ss => {
                            ok = false;
                            break;
                        }
                        InstData::Lifetime { .. }
                        | InstData::Iconst { .. }
                        | InstData::Fconst { .. }
                        | InstData::Vconst { .. }
                        | InstData::StackAddr { .. }
                        | InstData::SymbolAddr { .. }
                        | InstData::TlsAddr { .. }
                        | InstData::Unary { .. }
                        | InstData::Binary { .. }
                        | InstData::Icmp { .. }
                        | InstData::Fcmp { .. }
                        | InstData::Select { .. } => continue,
                        InstData::MemOp { kind: MemOpKind::Copy, args: [pd, ps, pn] } => {
                            if let Some(plen) = const_len(f, pn)
                                && plen >= len
                            {
                                let pdl = loc(f, pd, 0, plen);
                                let psl = loc(f, ps, 0, plen);
                                if pdl.covers(&sl) {
                                    let k = sl.off - pdl.off;
                                    let mapped = Loc { base: psl.base, off: psl.off + k, size: len };
                                    if mapped == dl {
                                        has_reverse = true;
                                        fwd_count += 1;
                                        found_pred_copy = true;
                                    } else if psl.base != Base::Unknown && psl.base != Base::Slot(ss) {
                                        fwd_count += 1;
                                        found_pred_copy = true;
                                    }
                                }
                            }
                            break;
                        }
                        _ => break,
                    }
                }
                if !ok {
                    break;
                }
                let _ = found_pred_copy;
            }
            if !ok || (!has_reverse && fwd_count + 1 < preds.len()) {
                continue;
            }

            // Push `memcpy(sd+doff, ss+soff, len)` right before `Jump` in every predecessor of `j`.
            let pty = f.ptr_ty();
            let pred_list: SmallVec<[Block; 8]> = preds.iter().copied().collect();
            for p in pred_list {
                let (di, daddr) = make1(f, InstData::StackAddr { slot: sd, offset: doff32 }, pty);
                let (si, saddr) = make1(f, InstData::StackAddr { slot: ss, offset: soff32 }, pty);
                let (ni, nval) = make_const(f, pty, len as u128).unwrap();
                let copy_inst = f.make_inst(InstData::MemOp { kind: MemOpKind::Copy, args: [daddr, saddr, nval] }, &[]);
                let pinsts = &mut f.blocks[p.index()].insts;
                let term = pinsts.pop().unwrap();
                pinsts.extend([di, si, ni, copy_inst, term]);
            }
            f.blocks[j.index()].insts.remove(cidx);
            changed = true;
            step = true;
            break;
        }
        if !step {
            break;
        }
    }
    changed
}

#[derive(Copy, Clone)]
struct Fact {
    /// Bytes `dst` hold the same contents as `src_loc`...
    dst: Loc,
    src_loc: Loc,
    /// ...which starts at this address value.
    src: Value,
    /// The source's slot, when a lifetime marker of it came since the
    /// copy: reading the source past it needs the slot unscoped.
    unscope: Option<StackSlot>,
}

const MAX_FACTS: usize = 16;

/// All of slot `s`.
fn whole_slot(f: &Function, s: StackSlot) -> Loc {
    Loc { base: Base::Slot(s), off: 0, size: u64::from(f.slots[s.index()].size) }
}

fn const_len(f: &Function, v: Value) -> Option<u64> {
    iconst_of(f, v).map(|(_, k)| k as u64).filter(|&n| n > 0 && n < (1 << 30))
}

fn forward(f: &mut Function, cx: &PassCtx, alias: &AliasInfo, ana: &Analyses) -> bool {
    let cfg = &ana.cfg;
    let rpo = ana.rpo();
    let mut end_facts: Vec<SmallVec<[Fact; 4]>> = vec![SmallVec::new(); f.blocks.len()];
    let mut changed = false;
    let mut unscope: SmallVec<[StackSlot; 4]> = SmallVec::new();
    let mut used = |fa: &Fact| {
        if let Some(s) = fa.unscope
            && !unscope.contains(&s)
        {
            unscope.push(s);
        }
    };
    for &b in rpo {
        let preds = cfg.preds(b);
        let mut facts: SmallVec<[Fact; 4]> = match preds {
            [p] if *p != b && !end_facts[p.index()].is_empty() => end_facts[p.index()].clone(),
            _ => SmallVec::new(),
        };
        let mut idx = 0;
        while idx < f.blocks[b.index()].insts.len() {
            let i = f.blocks[b.index()].insts[idx];
            let d = f.inst(i);
            if facts.is_empty() && !matches!(*d, InstData::MemOp { kind: MemOpKind::Copy, .. }) {
                idx += 1;
                continue;
            }
            match *d {
                InstData::Load { ty, flags, addr, offset } if !facts.is_empty() && !flags.contains(MemFlags::VOLATILE) => {
                    let l = loc(f, addr, offset as i64, ty.bytes() as u64);
                    if let Some(fa) = facts.iter().find(|fa| fa.dst.covers(&l)) {
                        let k = l.off - fa.dst.off;
                        if let Ok(k) = i32::try_from(k) {
                            let mut flags = flags.without(MemFlags::STACK).without(MemFlags::ALIGNED).without(MemFlags::ALIGN16);
                            if !matches!(fa.src_loc.base, Base::Slot(_)) {
                                // Dereferenceable here, but not necessarily
                                // wherever a speculating pass may move it.
                                flags = flags.without(MemFlags::NOTRAP);
                            }
                            f.insts[i.index()] = InstData::Load { ty, flags, addr: fa.src, offset: k };
                            used(fa);
                            changed = true;
                        }
                    }
                }
                InstData::Store { addr, offset, value, .. } if !facts.is_empty() => {
                    let l = loc(f, addr, offset as i64, f.value_type(value).bytes() as u64);
                    facts.retain(|fa| !alias.may_alias(&l, &fa.dst) && !alias.may_alias(&l, &fa.src_loc));
                }
                InstData::MemOp { kind, args: [d, s, n] } => {
                    let len = const_len(f, n);
                    let dl = loc(f, d, 0, len.unwrap_or(u64::MAX));
                    if !facts.is_empty()
                        && kind == MemOpKind::Copy
                        && let Some(len) = len
                    {
                        let sl = loc(f, s, 0, len);
                        if let Some(fa) = facts.iter().find(|fa| fa.dst.covers(&sl)).copied() {
                            let k = sl.off - fa.dst.off;
                            let nsl = Loc { base: fa.src_loc.base, off: fa.src_loc.off + k, size: len };
                            if !alias.may_alias(&dl, &nsl) || dl == nsl {
                                used(&fa);
                                let ns = if k == 0 {
                                    fa.src
                                } else {
                                    let ptr_ty = f.ptr_ty();
                                    let (ci, c) = make_const(f, ptr_ty, k as u64 as u128).unwrap();
                                    let (ai, a) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [fa.src, c] }, ptr_ty);
                                    f.blocks[b.index()].insts.insert(idx, ai);
                                    f.blocks[b.index()].insts.insert(idx, ci);
                                    idx += 2;
                                    a
                                };
                                if dl == nsl {
                                    // Copying a range onto itself.
                                    f.blocks[b.index()].insts.remove(idx);
                                    changed = true;
                                    continue;
                                }
                                f.insts[i.index()] = InstData::MemOp { kind, args: [d, ns, n] };
                                changed = true;
                            }
                        }
                    }
                    // The destination changes.
                    if !facts.is_empty() {
                        facts.retain(|fa| !alias.may_alias(&dl, &fa.dst) && !alias.may_alias(&dl, &fa.src_loc));
                    }
                    if kind == MemOpKind::Copy
                        && let Some(len) = len
                        && let InstData::MemOp { args: [_, s, _], .. } = *f.inst(i)
                    {
                        let sl = loc(f, s, 0, len);
                        if !alias.may_alias(&dl, &sl) && dl.base != Base::Unknown && sl.base != Base::Unknown {
                            if facts.len() == MAX_FACTS {
                                facts.remove(0);
                            }
                            facts.push(Fact { dst: dl, src_loc: sl, src: s, unscope: None });
                        }
                    }
                }
                ref d if d.is_call() => {
                    if cx.attrs.is_some() {
                        facts.retain(|fa| !alias.call_may_write(f, cx, i, &fa.dst) && !alias.call_may_write(f, cx, i, &fa.src_loc));
                    } else {
                        facts.retain(|fa| !alias.call_may_touch(&fa.dst) && !alias.call_may_touch(&fa.src_loc));
                    }
                }
                // A marker ends what its slot held. A copy into it is gone;
                // a copy out of it still holds what the slot did, which the
                // slot keeps when it has no markers (`x = move t;
                // StorageDead(t)`, then reads of `x` read `t`).
                InstData::Lifetime { slot, .. } => {
                    let wl = whole_slot(f, slot);
                    facts.retain(|fa| {
                        if alias.may_alias(&fa.dst, &wl) {
                            return false;
                        }
                        if fa.src_loc.base == Base::Slot(slot) {
                            fa.unscope = Some(slot);
                            return true;
                        }
                        !alias.may_alias(&fa.src_loc, &wl)
                    });
                }
                // A synchronizing atomic (an acquire load, a fence) may make
                // the writes of another thread visible: what the copy holds need
                // not be what its source reads after it.
                ref d if d.writes_memory() || d.is_sync_barrier() => facts.clear(),
                _ => {}
            }
            idx += 1;
        }
        if !facts.is_empty() {
            end_facts[b.index()] = facts;
        }
    }
    if !unscope.is_empty() {
        crate::util::drop_lifetimes_where(f, |s| unscope.contains(&s));
    }
    changed
}

/// Blocks looked at between a copy into a temporary and the copy out of it.
const COPY_IN_REGION: usize = 24;

/// Is `src` left as it is from the copy into slot `slot` at `from` (block,
/// position) to the copy out of it at `to`? `from`'s block dominates
/// `to`'s. The writes of the slot itself are not looked at: they move.
#[allow(clippy::too_many_arguments)]
fn source_kept(
    f: &Function,
    cx: &PassCtx,
    alias: &AliasInfo,
    cfg: &forge_ir::analysis::Cfg,
    slot_of: &dyn Fn(&Function, Value) -> Option<StackSlot>,
    slot: StackSlot,
    src: &Loc,
    from: (Block, usize),
    to: (Block, usize),
    crosses_own_marker: &std::cell::Cell<bool>,
) -> bool {
    let clobbers = |i: Inst| -> bool {
        match *f.inst(i) {
            InstData::Store { addr, offset, value, .. } => {
                slot_of(f, addr) != Some(slot) && alias.may_alias(&loc(f, addr, offset as i64, f.value_type(value).bytes() as u64), src)
            }
            InstData::MemOp { args: [d, _, n], .. } => {
                slot_of(f, d) != Some(slot) && alias.may_alias(&loc(f, d, 0, const_len(f, n).unwrap_or(u64::MAX)), src)
            }
            ref d if d.is_call() => {
                if cx.attrs.is_some() {
                    alias.call_may_write(f, cx, i, src)
                } else {
                    alias.call_may_touch(src)
                }
            }
            // Past a marker of the source's own slot (the temporary that
            // dies right after it is moved), the source still holds its
            // bytes once the caller unscopes it.
            InstData::Lifetime { slot: x, .. } if src.base == Base::Slot(x) => {
                crosses_own_marker.set(true);
                false
            }
            InstData::Lifetime { slot: x, .. } => x != slot && alias.may_alias(&whole_slot(f, x), src),
            ref d => d.writes_memory() || d.is_sync_barrier(),
        }
    };
    let ((ob, k), (b, mpos)) = (from, to);
    if ob == b {
        return !f.block_insts(b)[k + 1..mpos].iter().any(|&i| clobbers(i));
    }
    // The blocks on the paths from `ob` to `b`: backwards from `b`, every
    // path meets `ob`. Coming back to `b` first means the copy out runs
    // again without the copy in.
    let mut region: SmallVec<[Block; 16]> = SmallVec::new();
    let mut work: SmallVec<[Block; 16]> = cfg.preds(b).iter().copied().collect();
    while let Some(x) = work.pop() {
        if x == ob || region.contains(&x) {
            continue;
        }
        if x == b || region.len() >= COPY_IN_REGION {
            return false;
        }
        region.push(x);
        work.extend(cfg.preds(x).iter().copied());
    }
    // A call that unwinds into the region wrote what it wrote before it
    // left: `call_may_write` only speaks of the calls that return.
    let unwinds_in = |x: Block| match f.terminator(x).map(|t| f.inst(t)) {
        Some(&InstData::Invoke { unwind, .. }) => unwind.block == b || region.contains(&unwind.block),
        _ => false,
    };
    if unwinds_in(ob) || region.iter().any(|&x| unwinds_in(x)) {
        return false;
    }
    !f.block_insts(ob)[k + 1..].iter().any(|&i| clobbers(i))
        && !region.iter().any(|&x| f.block_insts(x).iter().any(|&i| clobbers(i)))
        && !f.block_insts(b)[..mpos].iter().any(|&i| clobbers(i))
}

/// See the module docs ("build in place").
fn build_in_place(f: &mut Function, cx: &PassCtx, alias: &AliasInfo, ana: &Analyses) -> bool {
    let (escaped, slots) = (&alias.escaped, &alias.slot_of);
    let ns = f.slots.len();
    if escaped.count() == ns {
        return false;
    }
    // Per slot: the single copy out of it, and whether it is otherwise read;
    // the single bulk write into it.
    let mut bulk_in: Vec<Option<(Block, Inst)>> = vec![None; ns];
    let mut copy_out: Vec<Option<(Block, Inst)>> = vec![None; ns];
    let mut bad = BitSet::new(ns);
    let slot_of = |f: &Function, v: Value| {
        let s = slots.get(f.resolve(v).index()).copied().unwrap_or(StackSlot::INVALID);
        (s.is_valid() && !escaped.contains(s.index())).then_some(s)
    };
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Load { addr, .. } => {
                    if let Some(s) = slot_of(f, addr) {
                        bad.insert(s.index());
                    }
                }
                InstData::Store { flags, addr, .. } => {
                    // The access itself is observable: changing its address
                    // or moving it past another volatile access is invalid.
                    if flags.contains(MemFlags::VOLATILE) && let Some(s) = slot_of(f, addr) {
                        bad.insert(s.index());
                    }
                }
                InstData::MemOp { kind, args: [d, s, n] } => {
                    if let Some(sd) = slot_of(f, d) {
                        // One fill or copy from elsewhere may write the slot.
                        if !matches!(kind, MemOpKind::Copy | MemOpKind::Set)
                            || const_len(f, n).is_none()
                            || bulk_in[sd.index()].is_some()
                            || (kind == MemOpKind::Copy && slot_of(f, s) == Some(sd))
                        {
                            bad.insert(sd.index());
                        } else {
                            bulk_in[sd.index()] = Some((b, i));
                        }
                    }
                    if kind != MemOpKind::Set && let Some(ss) = slot_of(f, s) {
                        if kind != MemOpKind::Copy || const_len(f, n).is_none() || copy_out[ss.index()].is_some() {
                            bad.insert(ss.index());
                        } else {
                            copy_out[ss.index()] = Some((b, i));
                        }
                    }
                }
                InstData::StackAddr { .. } | InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. } => {}
                // An atomic access reads or writes the slot where it is.
                _ => f.for_each_arg(i, |v| {
                    if let Some(s) = slot_of(f, v) {
                        bad.insert(s.index());
                    }
                }),
            }
        }
    }
    if !(0..ns).any(|s| !bad.contains(s) && copy_out[s].is_some()) {
        return false;
    }
    let ana_dom = crate::util::analyses_dom(f);
    let dt = ana_dom.dt();
    let mut changed = false;
    let mut fresh: Option<AliasInfo> = None;
    let mut fresh_stale = false;
    // Sources read past their own lifetime markers by a committed rewrite.
    let mut unscope: SmallVec<[StackSlot; 4]> = SmallVec::new();
    for s in 0..ns {
        if bad.contains(s) {
            continue;
        }
        let Some((b, mc)) = copy_out[s] else { continue };
        let InstData::MemOp { args: [d, src, n], .. } = *f.inst(mc) else { continue };
        let len = const_len(f, n).unwrap();
        let sl = loc(f, src, 0, len);
        let dl = loc(f, d, 0, len);
        // (An earlier slot's rewrite may have moved this copy.)
        let Some(mpos) = f.block_insts(b).iter().position(|&x| x == mc) else { continue };
        if !dt.is_reachable(b) {
            continue;
        }
        // Every store into the slot must dominate `b` (or write unread bytes outside `sl`).
        // Sinking dominating stores in RPO+inst order preserves last-writer semantics at `b`.
        let mut stores: Vec<(u32, usize, Inst, Block)> = Vec::new();
        let mut unread: SmallVec<[(Inst, Block); 2]> = SmallVec::new();
        let mut ok = true;
        for &ob in &f.layout {
            for (k, &i) in f.block_insts(ob).iter().enumerate() {
                if let InstData::Store { addr, offset, value, .. } = *f.inst(i)
                    && slot_of(f, addr).is_some_and(|x| x.index() == s)
                {
                    let l = loc(f, addr, offset as i64, f.value_type(value).bytes() as u64);
                    let before = if ob == b { k < mpos } else { dt.is_reachable(ob) && dt.dominates(ob, b) };
                    if before && sl.covers(&l) {
                        stores.push((dt.rpo_index[ob.index()], k, i, ob));
                    } else if matches!(sl.base, Base::Slot(_)) && l.base == sl.base && !l.overlaps(&sl, f.ptr_32) {
                        unread.push((i, ob));
                    } else {
                        ok = false;
                    }
                }
            }
        }
        if !ok {
            continue;
        }
        // The bulk write and its offset in the destination.
        let mut bulk_write: Option<(Inst, i64)> = None;
        let mut crossed: Option<StackSlot> = None;
        if let Some((ob, mi)) = bulk_in[s] {
            let Some(k) = f.block_insts(ob).iter().position(|&x| x == mi) else { continue };
            let InstData::MemOp { kind, args: [md, ms, mn] } = *f.inst(mi) else { continue };
            let Some(mlen) = const_len(f, mn) else { continue };
            let ml = loc(f, md, 0, mlen);
            let before = if ob == b { k < mpos } else { dt.is_reachable(ob) && dt.dominates(ob, b) };
            if !before || !sl.covers(&ml) {
                continue;
            }
            if kind == MemOpKind::Copy {
                // None of the writes moved to the destination may clobber
                // the copy's source. Recompute alias facts after rewrites
                // that may have introduced addresses.
                let src_loc = loc(f, ms, 0, mlen);
                let alias = if fresh_stale {
                    fresh.get_or_insert_with(|| AliasInfo::compute_with_order_cx(f, ana.rpo(), Some(cx)))
                } else {
                    alias
                };
                let crosses = std::cell::Cell::new(false);
                if alias.may_alias(&dl, &src_loc)
                    || !source_kept(f, cx, alias, &ana.cfg, &slot_of, StackSlot(s as u32), &src_loc, (ob, k), (b, mpos), &crosses)
                {
                    continue;
                }
                if crosses.get()
                    && let Base::Slot(x) = src_loc.base
                {
                    crossed = Some(x);
                }
            }
            stores.push((dt.rpo_index[ob.index()], k, mi, ob));
            bulk_write = Some((mi, ml.off - sl.off));
        }
        if stores.is_empty() {
            // Nothing writes the slot: the copy moves uninitialized bytes
            // (`[MaybeUninit::uninit(); N]` moved into the struct that holds
            // it: the 4 KB of stack scratch of every stable sort).
            f.blocks[b.index()].insts.retain(|&x| x != mc);
            for &(i, ob) in &unread {
                f.blocks[ob.index()].insts.retain(|&x| x != i);
            }
            changed = true;
            fresh = None;
            fresh_stale = true;
            continue;
        }
        stores.sort_unstable_by_key(|&(ci, k, ..)| (ci, k));
        let mut new: Vec<(Inst, InstData)> = Vec::new();
        for &(_, _, i, _) in &stores {
            let InstData::Store { flags, value, addr, offset } = *f.inst(i) else {
                // The bulk write into the slot: placed below.
                new.push((i, *f.inst(i)));
                continue;
            };
            let l = loc(f, addr, offset as i64, 0);
            let Ok(rel) = i32::try_from(l.off - sl.off) else { break };
            let flags = flags.without(MemFlags::STACK).without(MemFlags::ALIGNED).without(MemFlags::ALIGN16);
            new.push((i, InstData::Store { flags, value, addr: d, offset: rel }));
        }
        if new.len() != stores.len() {
            continue;
        }
        for (i, ob) in stores.iter().map(|&(_, _, i, ob)| (i, ob)).chain(unread.iter().copied()) {
            f.blocks[ob.index()].insts.retain(|&x| x != i);
        }
        let mut order: Vec<Inst> = Vec::with_capacity(new.len() + 2);
        for (i, data) in new {
            match (data, bulk_write) {
                (InstData::MemOp { kind, args: [_, ms, mn] }, Some((mi, rel))) if mi == i => {
                    let to = if rel == 0 {
                        d
                    } else {
                        let ptr_ty = f.ptr_ty();
                        let (ci, c) = make_const(f, ptr_ty, rel as u64 as u128).unwrap();
                        let (ai, a) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [d, c] }, ptr_ty);
                        order.extend([ci, ai]);
                        a
                    };
                    f.insts[i.index()] = InstData::MemOp { kind, args: [to, ms, mn] };
                }
                _ => f.insts[i.index()] = data,
            }
            order.push(i);
        }
        let pos = f.block_insts(b).iter().position(|&x| x == mc).unwrap();
        f.blocks[b.index()].insts.splice(pos..pos + 1, order);
        unscope.extend(crossed);
        changed = true;
        fresh = None;
        fresh_stale = true;
    }
    if !unscope.is_empty() {
        crate::util::drop_lifetimes_where(f, |s| unscope.contains(&s));
    }
    changed
}

/// Bytes a copy out of a slot must leave behind before it is split into
/// its written ranges, and the ranges it may be split into.
const NARROW_MIN_SAVED: i64 = 32;
const NARROW_PARTS: usize = 3;
/// Written ranges no further apart than this are copied as one.
const NARROW_GAP: i64 = 8;
/// The longest range that is expanded into loads and stores, and the bytes
/// each further range beyond that must save.
const NARROW_INLINE: i64 = 64;
const NARROW_CALL: i64 = 256;

/// See the module docs ("narrow copies").
fn narrow_copies(f: &mut Function, escaped: &BitSet, slots: &[StackSlot]) -> bool {
    if escaped.count() == f.slots.len() {
        return false;
    }
    let slot_of = |f: &Function, v: Value| {
        let s = slots.get(f.resolve(v).index()).copied().unwrap_or(StackSlot::INVALID);
        (s.is_valid() && !escaped.contains(s.index())).then_some(s)
    };
    // Per slot, the byte ranges written anywhere in the function; `None`
    // when a write has no constant place or size. (The address of a slot
    // that does not escape is only used by this function's accesses.)
    let mut written: Vec<Option<Vec<(i128, i128)>>> = vec![Some(Vec::new()); f.slots.len()];
    let mut copies: Vec<(Block, Inst)> = Vec::new();
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            let (addr, offset, size) = match *f.inst(i) {
                InstData::Load { .. } | InstData::StackAddr { .. } => continue,
                // An address computed from a slot's.
                InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. } => continue,
                InstData::Store { addr, offset, value, .. } => (addr, offset as i64, Some(f.value_type(value).bytes() as u64)),
                InstData::MemOp { kind, args: [d, src, n] } => {
                    let len = const_len(f, n);
                    if kind == MemOpKind::Copy && len.is_some() && slot_of(f, src).is_some() {
                        copies.push((b, i));
                    }
                    (d, 0, len)
                }
                // Atomic accesses and whatever else takes the address.
                _ => {
                    f.for_each_arg(i, |v| {
                        if let Some(s) = slot_of(f, v) {
                            written[s.index()] = None;
                        }
                    });
                    continue;
                }
            };
            let Some(s) = slot_of(f, addr) else { continue };
            match (decompose(f, addr, offset), size) {
                ((Base::Slot(x), off), Some(n)) if x == s => {
                    if let Some(w) = &mut written[s.index()] {
                        w.push((i128::from(off), i128::from(off) + i128::from(n)));
                    }
                }
                _ => written[s.index()] = None,
            }
        }
    }
    let mut changed = false;
    for (b, mc) in copies {
        let InstData::MemOp { args: [d, src, n], .. } = *f.inst(mc) else { continue };
        let len = const_len(f, n).unwrap() as i64;
        let Some(s) = slot_of(f, src) else { continue };
        let (Base::Slot(x), k) = decompose(f, src, 0) else { continue };
        let Some(w) = &written[s.index()] else { continue };
        if x != s {
            continue;
        }
        // The written bytes of the copied range, from its start. i128: a
        // derived address may sit near either end of i64, outside the slot.
        let (start, end) = (i128::from(k), i128::from(k) + i128::from(len));
        let mut parts: Vec<(i64, i64)> = w
            .iter()
            .filter_map(|&(a, e)| {
                let a = a.clamp(start, end) - start;
                let e = e.clamp(start, end) - start;
                (a < e).then_some((a as i64, e as i64))
            })
            .collect();
        parts.sort_unstable();
        let mut merged: SmallVec<[(i64, i64); 4]> = SmallVec::new();
        for (a, e) in parts {
            match merged.last_mut() {
                Some(l) if a <= l.1 + NARROW_GAP => l.1 = l.1.max(e),
                _ => merged.push((a, e)),
            }
        }
        let kept: i64 = merged.iter().map(|&(a, e)| e - a).sum();
        if merged.len() > NARROW_PARTS || len - kept < NARROW_MIN_SAVED {
            continue;
        }
        // A range of up to `NARROW_INLINE` bytes becomes loads and stores;
        // a longer one stays a call, and a second call costs what copying
        // a few hundred bytes does.
        let calls = merged.iter().filter(|&&(a, e)| e - a > NARROW_INLINE).count() as i64;
        if calls > 1 && len - kept < NARROW_CALL * (calls - 1) {
            continue;
        }
        let ptr_ty = f.ptr_ty();
        let mut new: Vec<Inst> = Vec::new();
        for &(a, e) in &merged {
            let (dp, sp) = if a == 0 {
                (d, src)
            } else {
                let (ci, c) = make_const(f, ptr_ty, a as u128).unwrap();
                let (di, dv) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [d, c] }, ptr_ty);
                let (si, sv) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [src, c] }, ptr_ty);
                new.extend([ci, di, si]);
                (dv, sv)
            };
            let (li, lv) = make_const(f, ptr_ty, (e - a) as u128).unwrap();
            new.push(li);
            new.push(f.make_inst(InstData::MemOp { kind: MemOpKind::Copy, args: [dp, sp, lv] }, &[]));
        }
        let pos = f.block_insts(b).iter().position(|&x| x == mc).unwrap();
        f.blocks[b.index()].insts.splice(pos..pos + 1, new);
        changed = true;
    }
    changed
}

/// Scans of [`merge_slots`] per run: a chain of `k` temporaries needs
/// about `k / 2` of them.
const MERGE_SCANS: usize = 6;
/// Blocks looked at on the paths that leave a merge's region early.
const MERGE_SIDE_BLOCKS: usize = 48;

/// See the module docs ("slot merging").
fn merge_slots(f: &mut Function) -> bool {
    let mut changed = false;
    for _ in 0..MERGE_SCANS {
        if !merge_scan(f, !changed) {
            break;
        }
        changed = true;
    }
    changed
}

/// May `i`, an instruction that is not one of the merged slot's accesses,
/// read or write the range `dl` of slot `ds`? `d_escaped`: something else
/// than this function's own accesses may hold the slot's address by then.
fn touches_slot(f: &Function, i: Inst, ds: StackSlot, dl: &Loc, d_escaped: bool) -> bool {
    let hit = |l: Loc| match l.base {
        Base::Slot(x) => x == ds && l.overlaps(dl, f.ptr_32),
        Base::Sym(_) | Base::Tls(_) => false,
        Base::Val(_) | Base::Unknown => d_escaped,
    };
    match *f.inst(i) {
        InstData::Load { ty, addr, offset, .. } => hit(loc(f, addr, offset as i64, ty.bytes() as u64)),
        InstData::Store { addr, offset, value, .. } => hit(loc(f, addr, offset as i64, f.value_type(value).bytes() as u64)),
        InstData::MemOp { kind, args: [d, s, n] } => {
            let len = const_len(f, n).unwrap_or(u64::MAX);
            hit(loc(f, d, 0, len)) || (kind != MemOpKind::Set && hit(loc(f, s, 0, len)))
        }
        InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } | InstData::Return { .. } | InstData::Trap { .. } | InstData::Invoke { .. } => false,
        // Accesses nothing; [`merge_scan`] looks at the destination's own.
        InstData::Lifetime { .. } => false,
        ref d if d.is_pure() => false,
        _ => {
            // A call that is given the slot, an atomic access to it.
            let mut used = false;
            f.for_each_arg(i, |v| used |= matches!(crate::alias::decompose(f, v, 0).0, Base::Slot(x) if x == ds));
            used || d_escaped
        }
    }
}

/// Per block, the smallest reverse-postorder number among the blocks it
/// can reach (itself included): a block cannot reach one with a smaller
/// number than that. `None` when the fixpoint takes too long.
fn lowest_reachable(cfg: &forge_ir::analysis::Cfg, rpo: &[Block], nblocks: usize) -> Option<(Vec<u32>, Vec<u32>)> {
    let mut num = vec![u32::MAX; nblocks];
    for (k, &b) in rpo.iter().enumerate() {
        num[b.index()] = k as u32;
    }
    let mut low = num.clone();
    for _ in 0..16 {
        let mut changed = false;
        for &b in rpo.iter().rev() {
            let mut m = low[b.index()];
            for &s in cfg.succs(b) {
                m = m.min(low[s.index()]);
            }
            if m != low[b.index()] {
                low[b.index()] = m;
                changed = true;
            }
        }
        if !changed {
            return Some((num, low));
        }
    }
    None
}

fn merge_scan(f: &mut Function, untouched: bool) -> bool {
    // The candidates: constant-size copies from a slot into another slot.
    let mut cands: Vec<(Block, u32, Inst)> = Vec::new();
    for &b in &f.layout {
        for (k, &i) in f.block_insts(b).iter().enumerate() {
            if let InstData::MemOp { kind: MemOpKind::Copy, args: [d, s, n] } = *f.inst(i)
                && const_len(f, n).is_some()
                && let (Base::Slot(ss), _) = crate::alias::decompose(f, s, 0)
                && let (Base::Slot(sd), _) = crate::alias::decompose(f, d, 0)
                && ss != sd
            {
                cands.push((b, k as u32, i));
            }
        }
    }
    if cands.is_empty() {
        return false;
    }
    let ana = crate::util::analyses_rpo(f);
    let (escaped, slot_of) = AliasInfo::shared_slots(f, untouched);
    let ns = f.slots.len();
    let mut is_src = BitSet::new(ns);
    let mut is_dst = BitSet::new(ns);
    let mut any = false;
    for &(_, _, i) in &cands {
        let InstData::MemOp { args: [d, s, _], .. } = *f.inst(i) else { unreachable!() };
        if let (Base::Slot(ss), _) = crate::alias::decompose(f, s, 0)
            && !escaped.contains(ss.index())
        {
            is_src.insert(ss.index());
            any = true;
            if let (Base::Slot(sd), _) = crate::alias::decompose(f, d, 0)
                && escaped.contains(sd.index())
            {
                is_dst.insert(sd.index());
            }
        }
    }
    if !any {
        return false;
    }
    let slot = |f: &Function, v: Value| slot_of.get(f.resolve(v).index()).copied().unwrap_or(StackSlot::INVALID);
    // Every access of the candidate sources (their addresses do not escape:
    // loads, stores, memops and atomics are all there is), and where the
    // address of an escaping destination is used for something else than
    // an access of this function.
    let mut accesses: Vec<Vec<(Block, u32, Inst)>> = vec![Vec::new(); ns];
    let mut esc_sites: Vec<Vec<(Block, u32)>> = vec![Vec::new(); ns];
    for &b in &f.layout {
        for (k, &i) in f.block_insts(b).iter().enumerate() {
            let d = f.inst(i);
            match d {
                InstData::StackAddr { .. } | InstData::Iconst { .. } => continue,
                // An address computation.
                InstData::Binary { .. } if slot(f, f.first_result(i)).is_valid() => continue,
                _ => {}
            }
            let mut seen = StackSlot::INVALID;
            f.for_each_arg(i, |v| {
                let s = slot(f, v);
                if !s.is_valid() {
                    return;
                }
                if is_src.contains(s.index()) && s != seen {
                    accesses[s.index()].push((b, k as u32, i));
                    seen = s;
                }
                if is_dst.contains(s.index()) {
                    let address_only = match *d {
                        InstData::Load { .. } => true,
                        InstData::Store { value, .. } => slot(f, value) != s,
                        InstData::MemOp { args, .. } => slot(f, args[2]) != s,
                        _ => false,
                    };
                    if !address_only && esc_sites[s.index()].last() != Some(&(b, k as u32)) {
                        esc_sites[s.index()].push((b, k as u32));
                    }
                }
            });
        }
    }
    let cfg = &ana.cfg;
    let mut reach: Option<Option<(Vec<u32>, Vec<u32>)>> = None;
    let mut dirty = BitSet::new(ns);
    let mut removed: Vec<Inst> = Vec::new();
    // New address instructions, each to be placed before its user.
    let mut placed: rustc_hash::FxHashMap<Inst, SmallVec<[Inst; 2]>> = rustc_hash::FxHashMap::default();
    let mut touched_blocks: Vec<Block> = Vec::new();
    let mut seen_blocks = BitSet::new(f.blocks.len());
    let mut unscope: SmallVec<[StackSlot; 2]> = SmallVec::new();
    'cand: for &(b, mpos, mc) in &cands {
        let InstData::MemOp { args: [d, src, n], .. } = *f.inst(mc) else { unreachable!() };
        let len = const_len(f, n).unwrap();
        let sl = loc(f, src, 0, len);
        let dl = loc(f, d, 0, len);
        let (Base::Slot(ss), Base::Slot(ds)) = (sl.base, dl.base) else { continue };
        if !is_src.contains(ss.index()) || dirty.contains(ss.index()) || dirty.contains(ds.index()) {
            continue;
        }
        // The straight-line chain of single predecessors ending at `b`
        // (see `build_in_place`).
        let mut chain: SmallVec<[Block; 8]> = SmallVec::new();
        chain.push(b);
        let mut cur = b;
        while let [p] = cfg.preds(cur) {
            if *p == b || chain.contains(p) || chain.len() > 64 {
                break;
            }
            chain.push(*p);
            cur = *p;
        }
        chain.reverse();
        let last = chain.len() - 1;
        // The other accesses of the source, in execution order: all on the
        // chain, before the copy, inside the copied range.
        let mut accs: SmallVec<[(usize, u32, Inst); 16]> = SmallVec::new();
        for &(ab, ak, ai) in &accesses[ss.index()] {
            if ai == mc {
                continue;
            }
            match chain.iter().position(|&c| c == ab) {
                Some(ci) if ab != b || ak < mpos => accs.push((ci, ak, ai)),
                _ => continue 'cand,
            }
        }
        if accs.is_empty() {
            // Never written: the copy moves uninitialized bytes.
            removed.push(mc);
            dirty.insert(ss.index());
            dirty.insert(ds.index());
            if !touched_blocks.contains(&b) {
                touched_blocks.push(b);
            }
            continue;
        }
        accs.sort_unstable_by_key(|&(ci, k, _)| (ci, k));
        let (first_ci, first_k, _) = accs[0];
        let head = chain[first_ci];
        // The destination's address escapes somewhere. Where that cannot
        // run before the first access (it is not in the region and cannot
        // reach it: typically the code after the copy, and the cleanup
        // that drops the destination), nothing else holds the address
        // while the region runs.
        let mut d_escaped = escaped.contains(ds.index());
        if d_escaped {
            let r = reach.get_or_insert_with(|| lowest_reachable(cfg, ana.rpo(), f.blocks.len()));
            if let Some((num, low)) = r {
                let head_num = num[head.index()];
                // After the copy, in its block: harmless unless the block
                // leads back to the first access.
                let after_copy = cfg.succs(b).iter().all(|s| low[s.index()] > head_num);
                d_escaped = !esc_sites[ds.index()].iter().all(|&(eb, ek)| match chain.iter().position(|&c| c == eb) {
                    Some(ci) if ci >= first_ci => ci == last && ek > mpos && after_copy,
                    _ => low[eb.index()] > head_num,
                });
            }
        }
        // What each access becomes; reads must see bytes written before
        // them on the chain (not what an earlier run of the chain left).
        // i128: a derived address may sit near either end of i64.
        let rel = |l: &Loc| i32::try_from(i128::from(dl.off) + (i128::from(l.off) - i128::from(sl.off))).ok();
        // The other operand of a copy into or out of the source.
        let other_ok = |l: Loc| match l.base {
            Base::Slot(x) => x != ss && !(x == ds && l.overlaps(&dl, f.ptr_32)),
            Base::Sym(_) | Base::Tls(_) => true,
            Base::Val(_) | Base::Unknown => !d_escaped,
        };
        let mut writes: SmallVec<[Loc; 16]> = SmallVec::new();
        // (instruction, operand index for a memop, new offset)
        let mut plan: SmallVec<[(Inst, u8, i32); 16]> = SmallVec::new();
        for &(_, _, ai) in &accs {
            match *f.inst(ai) {
                InstData::Load { ty, flags, addr, offset } if !flags.contains(MemFlags::VOLATILE) => {
                    let l = loc(f, addr, offset as i64, ty.bytes() as u64);
                    if !sl.covers(&l) || !writes.iter().any(|w| w.covers(&l)) {
                        continue 'cand;
                    }
                    let Some(r) = rel(&l) else { continue 'cand };
                    plan.push((ai, 0, r));
                }
                InstData::Store { flags, addr, offset, value } if !flags.contains(MemFlags::VOLATILE) => {
                    let l = loc(f, addr, offset as i64, f.value_type(value).bytes() as u64);
                    if !sl.covers(&l) {
                        continue 'cand;
                    }
                    let Some(r) = rel(&l) else { continue 'cand };
                    writes.push(l);
                    plan.push((ai, 0, r));
                }
                InstData::MemOp { kind, args: [md, ms, mn] } => {
                    let Some(mlen) = const_len(f, mn) else { continue 'cand };
                    let ml = loc(f, md, 0, mlen);
                    if ml.base == sl.base {
                        // Written; the source is somewhere else.
                        if !sl.covers(&ml) || (kind != MemOpKind::Set && !other_ok(loc(f, ms, 0, mlen))) {
                            continue 'cand;
                        }
                        let Some(r) = rel(&ml) else { continue 'cand };
                        writes.push(ml);
                        plan.push((ai, 0, r));
                    } else {
                        // Copied out before the final copy.
                        if kind == MemOpKind::Set {
                            continue 'cand;
                        }
                        let rl = loc(f, ms, 0, mlen);
                        if !sl.covers(&rl) || !writes.iter().any(|w| w.covers(&rl)) || !other_ok(ml) {
                            continue 'cand;
                        }
                        let Some(r) = rel(&rl) else { continue 'cand };
                        plan.push((ai, 1, r));
                    }
                }
                _ => continue 'cand,
            }
        }
        // Nothing else reads or writes the destination range from the
        // first access to the copy. When the only destination marker in
        // between is `lifetime_start` on a whole-slot copy (the usual MIR
        // order: build temp, start dst, copy), hoist `lifetime_start` before
        // the first access so `lifetime_end` stays intact for slot coloring.
        let whole_dst = dl.off == 0 && dl.size == u64::from(f.slots[ds.index()].size);
        let mut dst_starts: SmallVec<[(Block, Inst); 2]> = SmallVec::new();
        let mut unscope_dst = false;
        let mut next = 0;
        for ci in first_ci..=last {
            let insts = f.block_insts(chain[ci]);
            let from = if ci == first_ci { first_k as usize } else { 0 };
            let to = if ci == last { mpos as usize } else { insts.len() };
            for &i in &insts[from..to] {
                if next < accs.len() && accs[next].2 == i {
                    next += 1;
                    continue;
                }
                if let InstData::Lifetime { kind, slot } = *f.inst(i)
                    && slot == ds
                {
                    if kind == LifetimeKind::Start && whole_dst {
                        dst_starts.push((chain[ci], i));
                    } else {
                        unscope_dst = true;
                    }
                }
                if touches_slot(f, i, ds, &dl, d_escaped) {
                    continue 'cand;
                }
            }
        }
        // ...nor on the paths that leave the chain in between, where the
        // destination now holds the bytes written so far: until they come
        // back to the first access (where everything is written again) or
        // leave the function.
        let mut work: SmallVec<[Block; 8]> = SmallVec::new();
        for ci in first_ci..last {
            for &s in cfg.succs(chain[ci]) {
                if s != chain[ci + 1] {
                    work.push(s);
                }
            }
        }
        if !work.is_empty() {
            seen_blocks.clear();
            let mut count = 0;
            while let Some(x) = work.pop() {
                if !seen_blocks.insert(x.index()) {
                    continue;
                }
                count += 1;
                // (A path that hands the destination to someone: what it
                // may do with it afterwards is not followed.)
                if count > MERGE_SIDE_BLOCKS || esc_sites[ds.index()].iter().any(|s| s.0 == x) {
                    continue 'cand;
                }
                let insts = f.block_insts(x);
                let to = if x == head { first_k as usize } else { insts.len() };
                for &i in &insts[..to] {
                    if touches_slot(f, i, ds, &dl, d_escaped) {
                        continue 'cand;
                    }
                }
                if x != head {
                    work.extend(cfg.succs(x).iter().copied());
                }
            }
        }
        // Merge: the accesses go to the destination, the copy disappears.
        if !unscope_dst && !dst_starts.is_empty() {
            let ls = f.make_inst(InstData::Lifetime { kind: LifetimeKind::Start, slot: ds }, &[]);
            placed.entry(accs[0].2).or_default().push(ls);
            for &(sb, si) in &dst_starts {
                removed.push(si);
                if !touched_blocks.contains(&sb) {
                    touched_blocks.push(sb);
                }
            }
        }
        for &(ai, operand, r) in &plan {
            let mut addr_at = |f: &mut Function, offset: i32| {
                let ptr_ty = f.ptr_ty();
                let (ni, nv) = make1(f, InstData::StackAddr { slot: ds, offset }, ptr_ty);
                placed.entry(ai).or_default().push(ni);
                nv
            };
            match *f.inst(ai) {
                InstData::Load { ty, flags, .. } => {
                    let a = addr_at(f, 0);
                    f.insts[ai.index()] = InstData::Load { ty, flags: flags.without(MemFlags::ALIGNED).without(MemFlags::ALIGN16), addr: a, offset: r };
                }
                InstData::Store { flags, value, .. } => {
                    let a = addr_at(f, 0);
                    f.insts[ai.index()] = InstData::Store { flags: flags.without(MemFlags::ALIGNED).without(MemFlags::ALIGN16), value, addr: a, offset: r };
                }
                InstData::MemOp { kind, mut args } => {
                    args[operand as usize] = addr_at(f, r);
                    f.insts[ai.index()] = InstData::MemOp { kind, args };
                }
                _ => unreachable!(),
            }
        }
        removed.push(mc);
        dirty.insert(ss.index());
        dirty.insert(ds.index());
        if unscope_dst {
            unscope.push(ds);
        }
        for &(ci, _, _) in &accs {
            if !touched_blocks.contains(&chain[ci]) {
                touched_blocks.push(chain[ci]);
            }
        }
        if !touched_blocks.contains(&b) {
            touched_blocks.push(b);
        }
    }
    if removed.is_empty() {
        return false;
    }
    for b in touched_blocks {
        let old = std::mem::take(&mut f.blocks[b.index()].insts);
        let mut new = Vec::with_capacity(old.len() + 8);
        for i in old {
            if removed.contains(&i) {
                continue;
            }
            if let Some(p) = placed.get(&i) {
                new.extend(p.iter().copied());
            }
            new.push(i);
        }
        f.blocks[b.index()].insts = new;
    }
    if !unscope.is_empty() {
        crate::util::drop_lifetimes_where(f, |s| unscope.contains(&s));
    }
    true
}

const MERGE_RENAME_MIN: u32 = 256;
const MAX_RENAME_CANDIDATES: usize = 256;
const MAX_RENAME_WORK: usize = 1 << 15;

type RenameCandidate = (Block, u32, Inst, StackSlot, StackSlot);

/// Merges equal-size/alignment whole-slot copies (`>= MERGE_RENAME_MIN`) even when `S`
/// is written in loops: requires acyclic copy block, no `D` uses before copy, no `S`
/// uses after copy, no address identity/capture, and skips scoped call-exposed slots
/// (dropping lifetimes would regress backend slot coloring).
fn merge_renamed_slots(f: &mut Function, cx: &PassCtx) -> bool {
    let mut changed = false;
    for _ in 0..MERGE_SCANS {
        if !merge_renamed_scan(f, cx) {
            break;
        }
        changed = true;
    }
    changed
}

/// The blocks that can run after `b`, from its successors (not `b` itself).
/// `Some(false)` when `b` can be re-entered (a cycle, self-edge included).
/// `None` when the work budget runs out; either way the caller skips the
/// candidate. On `Some(true)`, `seen` is exactly the reachable-after set.
fn reachable_after(cfg: &forge_ir::analysis::Cfg, b: Block, seen: &mut [bool], work_budget: &mut usize) -> Option<bool> {
    seen.fill(false);
    let mut work: SmallVec<[Block; 16]> = SmallVec::new();
    for &s in cfg.succs(b) {
        if s == b {
            return Some(false);
        }
        if !seen[s.index()] {
            seen[s.index()] = true;
            work.push(s);
        }
    }
    while let Some(x) = work.pop() {
        if *work_budget == 0 {
            return None;
        }
        *work_budget -= 1;
        for &s in cfg.succs(x) {
            if s == b {
                return Some(false);
            }
            if !seen[s.index()] {
                seen[s.index()] = true;
                work.push(s);
            }
        }
    }
    Some(true)
}

fn has_rename_candidate(f: &Function) -> bool {
    for &b in &f.layout {
        for &mc in f.block_insts(b) {
            let InstData::MemOp { kind: MemOpKind::Copy, args: [d, s, n] } = *f.inst(mc) else { continue };
            let Some(len) = const_len(f, n) else { continue };
            let (Base::Slot(ss), 0) = decompose(f, s, 0) else { continue };
            let (Base::Slot(sd), 0) = decompose(f, d, 0) else { continue };
            let (ssz, sal) = (f.slots[ss.index()].size, f.slots[ss.index()].align);
            let (dsz, dal) = (f.slots[sd.index()].size, f.slots[sd.index()].align);
            if ss != sd && ssz >= MERGE_RENAME_MIN && len == u64::from(ssz) && ssz == dsz && sal == dal {
                return true;
            }
        }
    }
    false
}

fn merge_renamed_scan(f: &mut Function, cx: &PassCtx) -> bool {
    if f.slots.len() < 2 || !has_rename_candidate(f) {
        return false;
    }
    let ana = crate::util::analyses_dom(f);
    let cfg = &ana.cfg;
    let dt = ana.dt();
    // The exact candidates, in layout order and once: a copy of a whole slot
    // of equal size and alignment, at least `MERGE_RENAME_MIN` bytes.
    let mut cands: SmallVec<[RenameCandidate; 8]> = SmallVec::new();
    'collect: for &b in &f.layout {
        if !dt.is_reachable(b) {
            continue;
        }
        for (k, &mc) in f.block_insts(b).iter().enumerate() {
            let InstData::MemOp { kind: MemOpKind::Copy, args: [d, s, n] } = *f.inst(mc) else { continue };
            let Some(len) = const_len(f, n) else { continue };
            let (Base::Slot(ss), 0) = decompose(f, s, 0) else { continue };
            let (Base::Slot(sd), 0) = decompose(f, d, 0) else { continue };
            let (ssz, sal) = (f.slots[ss.index()].size, f.slots[ss.index()].align);
            let (dsz, dal) = (f.slots[sd.index()].size, f.slots[sd.index()].align);
            if ss == sd || ssz < MERGE_RENAME_MIN || len != u64::from(ssz) || ssz != dsz || sal != dal {
                continue;
            }
            cands.push((b, k as u32, mc, ss, sd));
            if cands.len() == MAX_RENAME_CANDIDATES {
                break 'collect;
            }
        }
    }
    if cands.is_empty() {
        return false;
    }
    let alias = AliasInfo::shared_recycled(f, ana.rpo(), cx, false);
    let ns = f.slots.len();
    let mapped = |v| alias.private_slot_of(f, v).map(|s| s.filter(|s| s.is_valid()));

    // Index slot uses once per scan: `(block, instruction)` for accesses and
    // a flag for instructions that observe an address. Address-producing
    // instructions are skipped; their users are indexed. Unreachable code
    // can neither observe nor touch a slot.
    let mut slot_uses: Vec<Vec<(Block, u32)>> = vec![Vec::new(); ns];
    let mut observed = BitSet::new(ns);
    // Scoped slots and slots a call can see. The backend escapes ordinary
    // call arguments (`nocapture` included) but handles ABI `sret`/byref
    // positions specially; counting every call argument here is deliberately
    // conservative rather than mirroring those ABI rules.
    let mut scoped = BitSet::new(ns);
    let mut call_exposed = BitSet::new(ns);
    let mut ambiguous = false;
    for &ub in &f.layout {
        if !dt.is_reachable(ub) {
            continue;
        }
        for (uk, &ui) in f.block_insts(ub).iter().enumerate() {
            let d = *f.inst(ui);
            if let InstData::Lifetime { slot, .. } = d {
                scoped.insert(slot.index());
            }
            // Address arithmetic keeps the address; its users are indexed.
            let arith = matches!(d, InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. });
            if arith {
                // Adding two slot addresses yields an address of neither.
                if let InstData::Binary { args: [x, y], .. } = d
                    && matches!(
                        (mapped(x), mapped(y)),
                        (Err(()), _) | (_, Err(())) | (Ok(Some(_)), Ok(Some(_)))
                    )
                {
                    ambiguous = true;
                }
                continue;
            }
            // Other pure instructions cannot touch memory. `icmp` and
            // `select` still need their slot operands checked below.
            if d.is_pure() && !matches!(d, InstData::Icmp { .. } | InstData::Select { .. }) {
                continue;
            }
            let identity = matches!(d, InstData::Icmp { .. });
            let is_call = d.is_call();
            f.for_each_arg(ui, |v| match mapped(v) {
                Ok(Some(s)) if identity => {
                    // `icmp eq &S, &D` is false before the merge and true
                    // after it. (Alias facts normally capture such a slot;
                    // this is the explicit guard.)
                    observed.insert(s.index());
                }
                Ok(Some(s)) => {
                    slot_uses[s.index()].push((ub, uk as u32));
                    if is_call {
                        call_exposed.insert(s.index());
                    }
                }
                Err(()) => ambiguous = true,
                _ => {}
            });
        }
    }
    // A value the alias facts could not place may point into either slot.
    if ambiguous {
        return false;
    }

    let mut seen = vec![false; f.blocks.len()];
    let mut work_budget = MAX_RENAME_WORK;
    let mut cur: Option<Block> = None;
    let mut cyclic = false;
    for &(b, k, mc, ss, sd) in &cands {
        if cur != Some(b) {
            cur = Some(b);
            cyclic = match reachable_after(cfg, b, &mut seen, &mut work_budget) {
                Some(acyclic) => !acyclic,
                None => break,
            };
        }
        if cyclic {
            continue;
        }
        let (si, di) = (ss.index(), sd.index());
        // A scoped call-exposed slot would lose its coloring range: keep it.
        if (scoped.contains(si) || scoped.contains(di)) && (call_exposed.contains(si) || call_exposed.contains(di)) {
            continue;
        }
        let InstData::MemOp { args: [d, s, _], .. } = *f.inst(mc) else { continue };
        if alias.private_slot_of(f, s) != Ok(Some(ss))
            || alias.private_slot_of(f, d) != Ok(Some(sd))
            || alias.is_captured(ss)
            || alias.is_captured(sd)
            || observed.contains(si)
            || observed.contains(di)
        {
            continue;
        }
        let at = (b, k);
        // The copy itself is the only bridge. Same-block uses before the
        // copy are fine; the block is acyclic, so it runs once. Uses of the
        // source at or after the copy, or in a block reachable after it,
        // are not.
        let after = |u: (Block, u32)| if u.0 == b { u.1 > k } else { seen[u.0.index()] };
        if slot_uses[si].iter().any(|&u| u != at && after(u)) {
            continue;
        }
        // Nothing reads or writes the destination before the copy; same-block
        // reads after it are fine.
        let dominated = |u: (Block, u32)| {
            if u.0 == b {
                u.1 > k
            } else {
                dt.dominates(b, u.0)
            }
        };
        if slot_uses[di].iter().any(|&u| u != at && !dominated(u)) {
            continue;
        }
        // Merge: the source's addresses become the destination's and the copy
        // goes. Rename and drop markers in every block, including blocks no
        // longer in the layout, so no reference to the zero-sized slot is
        // left.
        let addrs: SmallVec<[Inst; 8]> = f
            .blocks
            .iter()
            .flat_map(|block| block.insts.iter().copied())
            .filter(|&i| matches!(*f.inst(i), InstData::StackAddr { slot, .. } if slot == ss))
            .collect();
        for ii in addrs {
            if let InstData::StackAddr { slot, .. } = &mut f.insts[ii.index()] {
                *slot = sd;
            }
        }
        let insts = &f.insts;
        for block in &mut f.blocks {
            block.insts.retain(|&x| {
                !matches!(insts[x.index()], InstData::Lifetime { slot, .. } if slot == ss || slot == sd)
            });
        }
        f.blocks[b.index()].insts.retain(|&x| x != mc);
        f.slots[si] = StackSlotData { size: 0, align: 1 };
        return true;
    }
    false
}

/// Temporaries below this size are left to SROA, which keeps their fields in
/// registers.
const RETURN_SLOT_MIN: u32 = 32;

/// The function's `sret` pointer and how many bytes it may write there.
#[derive(Copy, Clone)]
struct ReturnSlot {
    ptr: Value,
    size: u32,
}

/// The return slot of `f`, if it is `noalias` and its size is known: until
/// `f` returns nothing else reads it, so `f` may write it early.
fn return_slot_of(f: &Function) -> Option<ReturnSlot> {
    let k = f.sig.params.iter().position(|p| p.purpose == ArgPurpose::StructReturn)?;
    if !f.noalias_args.contains(&(k as u32)) {
        return None;
    }
    let size = f.deref_args.iter().find(|a| a.0 as usize == k)?.1;
    let ptr = *f.block_params(*f.layout.first()?).get(k)?;
    Some(ReturnSlot { ptr, size })
}

/// Is a copy from `sl` to `dl` one of a whole slot to the start of `ret`?
fn is_return_copy(f: &Function, ret: ReturnSlot, dl: &Loc, sl: &Loc) -> bool {
    let Base::Slot(ss) = sl.base else { return false };
    let size = f.slots[ss.index()].size;
    dl.base == Base::Val(ret.ptr)
        && dl.off == 0
        && sl.off == 0
        && sl.size == u64::from(size)
        && (RETURN_SLOT_MIN..=ret.size).contains(&size)
}

/// The slot that `i` copies whole to the start of `ret`, if it does.
fn return_copy_source(f: &Function, ret: ReturnSlot, i: Inst) -> Option<StackSlot> {
    let InstData::MemOp { kind: MemOpKind::Copy, args: [d, s, n] } = *f.inst(i) else { return None };
    let len = const_len(f, n)?;
    let sl = loc(f, s, 0, len);
    let Base::Slot(ss) = sl.base else { return None };
    is_return_copy(f, ret, &loc(f, d, 0, len), &sl).then_some(ss)
}

/// Builds an aggregate directly in the caller's `noalias` `sret` slot instead of a
/// temporary `S` copied out on exit (valid when `S` is uncaptured and unused after any `ret` use).
fn merge_into_return_slot(f: &mut Function, cx: &PassCtx, untouched: bool) -> bool {
    let Some(ret) = return_slot_of(f) else { return false };
    let ana = crate::util::analyses_rpo(f);
    let cfg = &ana.cfg;
    let mut cands: SmallVec<[StackSlot; 2]> = SmallVec::new();
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            if let Some(ss) = return_copy_source(f, ret, i)
                // The return slot is aligned for its type, which need not be
                // the slot's (a transmuted result). Plain accesses lose their
                // alignment flags below; a callee or an atomic relies on it,
                // which x86-64 forgives up to 8 bytes.
                && f.slots[ss.index()].align <= 8
                && !cands.contains(&ss)
            {
                cands.push(ss);
            }
        }
    }
    if cands.is_empty() {
        return false;
    }
    let alias = AliasInfo::shared_recycled(f, ana.rpo(), cx, untouched);
    cands.retain(|ss| !alias.is_captured(*ss));

    // Where the return slot's address is used, copies from a candidate
    // included. An address that goes through a `select`, a block argument or
    // a call counts as used there: whatever it reaches runs later.
    let mut from_ret = BitSet::new(f.values.len());
    from_ret.insert(f.resolve(ret.ptr).index());
    let mut ret_uses: Vec<(Block, u32)> = Vec::new();
    let mut slot_uses: Vec<SmallVec<[(Block, u32); 16]>> = vec![SmallVec::new(); cands.len()];
    for &b in ana.rpo() {
        for (k, &i) in f.block_insts(b).iter().enumerate() {
            let d = f.inst(i);
            let arith = matches!(
                d,
                InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. } | InstData::Unary { op: UnaryOp::NonNull, .. }
            );
            let address = arith || !d.is_pure() || matches!(d, InstData::Icmp { .. } | InstData::Select { .. });
            let mut uses_ret = false;
            let mut uses_slots: SmallVec<[usize; 2]> = SmallVec::new();
            // Adding two slot addresses yields an address of neither.
            let mut ambiguous = matches!(
                d,
                InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }
                    if matches!((alias.private_slot_of(f, *x), alias.private_slot_of(f, *y)), (Ok(Some(_)), Ok(Some(_))))
            );
            f.for_each_arg(i, |v| {
                uses_ret |= from_ret.contains(f.resolve(v).index());
                match alias.private_slot_of(f, v) {
                    Ok(Some(s)) => {
                        let Some(c) = cands.iter().position(|&x| x == s) else { return };
                        uses_slots.push(c);
                        if address && !arith && slot_uses[c].last() != Some(&(b, k as u32)) {
                            slot_uses[c].push((b, k as u32));
                        }
                    }
                    Ok(None) => {}
                    Err(()) => ambiguous |= address,
                }
            });
            if ambiguous {
                return false;
            }
            // The addresses must differ where one is compared, and where an
            // instruction other than the copy itself is given both: a copy
            // of a part of the slot, a call, their difference.
            if matches!(d, InstData::Icmp { .. }) || (uses_ret && return_copy_source(f, ret, i).is_none()) {
                for &c in &uses_slots {
                    cands[c] = StackSlot::INVALID;
                }
            }
            // Nor may anything that needs the slot's alignment have the address
            // where the return slot could have less of it.
            let any_alignment = cx.decls.x86_64
                || !address
                || arith
                || matches!(d, InstData::Load { .. } | InstData::Store { .. } | InstData::MemOp { .. });
            if !any_alignment {
                for &c in &uses_slots {
                    if cands[c].is_valid() && f.slots[cands[c].index()].align > 1 {
                        cands[c] = StackSlot::INVALID;
                    }
                }
            }
            if uses_ret {
                if arith {
                    from_ret.insert(f.first_result(i).index());
                } else {
                    ret_uses.push((b, k as u32));
                }
            }
        }
    }

    // Everything that can run after the return slot was touched.
    let mut after = BitSet::new(f.blocks.len());
    let mut work: Vec<Block> = ret_uses.iter().flat_map(|u| cfg.succs(u.0).iter().copied()).collect();
    while let Some(b) = work.pop() {
        if after.insert(b.index()) {
            work.extend(cfg.succs(b).iter().copied());
        }
    }
    let mut first_ret_use = vec![u32::MAX; f.blocks.len()];
    for &(b, k) in &ret_uses {
        let first = &mut first_ret_use[b.index()];
        *first = k.min(*first);
    }
    // (The copy itself is a use of both, at the same place.)
    let free = |c: usize| {
        cands[c].is_valid() && slot_uses[c].iter().all(|&(b, k)| !after.contains(b.index()) && k <= first_ret_use[b.index()])
    };
    // Two candidates could be live at once; a later run takes the next one.
    let Some(ss) = (0..cands.len()).find(|&c| free(c)).map(|c| cands[c]) else { return false };

    let ptr_ty = f.ptr_ty();
    let in_slot = |f: &Function, v: Value| alias.private_slot_of(f, v) == Ok(Some(ss));
    for b in f.layout.clone() {
        let old = std::mem::take(&mut f.blocks[b.index()].insts);
        let mut new = Vec::with_capacity(old.len() + 4);
        for i in old {
            if return_copy_source(f, ret, i) == Some(ss) {
                continue;
            }
            match *f.inst(i) {
                InstData::Lifetime { slot, .. } if slot == ss => continue,
                InstData::Load { ty, flags, addr, offset } if in_slot(f, addr) => {
                    f.insts[i.index()] = InstData::Load { ty, flags: off_stack(flags), addr, offset };
                }
                InstData::Store { flags, value, addr, offset } if in_slot(f, addr) => {
                    f.insts[i.index()] = InstData::Store { flags: off_stack(flags), value, addr, offset };
                }
                _ => {}
            }
            new.push(i);
        }
        f.blocks[b.index()].insts = new;
    }
    // The addresses last: the facts above are about the slot's.
    for b in 0..f.blocks.len() {
        let old = std::mem::take(&mut f.blocks[b].insts);
        let mut new = Vec::with_capacity(old.len() + 4);
        for i in old {
            if let InstData::StackAddr { slot, offset } = *f.inst(i)
                && slot == ss
            {
                let (ci, c) = make1(f, InstData::Iconst { ty: ptr_ty, imm: offset.into() }, ptr_ty);
                new.push(ci);
                f.insts[i.index()] = InstData::Binary { op: BinaryOp::Iadd, args: [ret.ptr, c] };
            }
            new.push(i);
        }
        f.blocks[b].insts = new;
    }
    f.slots[ss.index()] = StackSlotData { size: 0, align: 1 };
    true
}

/// The flags of an access to a slot that now goes to memory of the caller.
fn off_stack(flags: MemFlags) -> MemFlags {
    flags.without(MemFlags::STACK).without(MemFlags::ALIGNED).without(MemFlags::ALIGN16)
}

/// Rewrites `call @f(sret = &ss, ...); memcpy(&ds + off, &ss, sizeof(ss))` to write
/// directly into `&ds + off` when `ss` has no other uses and `ds` is untouched in between.
fn elide_call_slots(f: &mut Function, cx: &PassCtx) -> bool {
    let mut changed = false;
    for _ in 0..4 {
        if !elide_call_slots_scan(f, cx, !changed) {
            break;
        }
        changed = true;
    }
    changed
}

fn elide_call_slots_scan(f: &mut Function, cx: &PassCtx, untouched: bool) -> bool {
    let mut cands: Vec<(Block, u32, Inst)> = Vec::new();
    let mut has_sret_call = false;
    for &b in &f.layout {
        for (k, &i) in f.block_insts(b).iter().enumerate() {
            match *f.inst(i) {
                InstData::Call { callee, .. } => {
                    if !has_sret_call
                        && cx
                            .decls
                            .func(callee)
                            .sig
                            .params
                            .iter()
                            .any(|p| p.purpose == ArgPurpose::StructReturn)
                    {
                        has_sret_call = true;
                    }
                }
                InstData::MemOp { kind: MemOpKind::Copy, args: [d, s, n] } => {
                    if let Some(len) = const_len(f, n)
                        && let (Base::Slot(ss), 0) = crate::alias::decompose(f, s, 0)
                        && len == u64::from(f.slots[ss.index()].size)
                        && let (Base::Slot(ds), doff) = crate::alias::decompose(f, d, 0)
                        && ss != ds
                        && doff >= 0
                        && i32::try_from(doff).is_ok()
                        && (doff as u64).checked_add(len).is_some_and(|e| e <= u64::from(f.slots[ds.index()].size))
                        && (doff as u64).is_multiple_of(u64::from(f.slots[ss.index()].align.max(1)))
                    {
                        cands.push((b, k as u32, i));
                    }
                }
                _ => {}
            }
        }
    }
    if cands.is_empty() || !has_sret_call {
        return false;
    }

    let ana = crate::util::analyses_rpo(f);
    let (escaped, slot_of) = AliasInfo::shared_slots(f, untouched);
    let ns = f.slots.len();
    let mut is_src = BitSet::new(ns);
    let mut is_dst = BitSet::new(ns);
    for &(_, _, i) in &cands {
        let InstData::MemOp { args: [d, s, _], .. } = *f.inst(i) else { unreachable!() };
        let (Base::Slot(ss), _) = crate::alias::decompose(f, s, 0) else { continue };
        let (Base::Slot(ds), _) = crate::alias::decompose(f, d, 0) else { continue };
        is_src.insert(ss.index());
        if escaped.contains(ds.index()) {
            is_dst.insert(ds.index());
        }
    }

    let slot = |f: &Function, v: Value| slot_of.get(f.resolve(v).index()).copied().unwrap_or(StackSlot::INVALID);
    let mut src_uses: Vec<SmallVec<[(Block, u32, Inst); 3]>> = vec![SmallVec::new(); ns];
    let mut src_too_many = BitSet::new(ns);
    let mut esc_sites: Vec<Vec<(Block, u32)>> = vec![Vec::new(); ns];
    for &b in &f.layout {
        for (k, &i) in f.block_insts(b).iter().enumerate() {
            let d = f.inst(i);
            match d {
                InstData::StackAddr { .. } | InstData::Iconst { .. } | InstData::Lifetime { .. } => continue,
                InstData::Binary { .. } | InstData::Unary { op: UnaryOp::NonNull, .. }
                    if slot(f, f.first_result(i)).is_valid() =>
                {
                    continue;
                }
                _ => {}
            }
            f.for_each_arg(i, |v| {
                let s = slot(f, v);
                if !s.is_valid() {
                    return;
                }
                if is_src.contains(s.index()) && src_uses[s.index()].last() != Some(&(b, k as u32, i)) {
                    if src_uses[s.index()].len() < 3 {
                        src_uses[s.index()].push((b, k as u32, i));
                    } else {
                        src_too_many.insert(s.index());
                    }
                }
                if is_dst.contains(s.index()) {
                    let address_only = match *d {
                        InstData::Load { .. } => true,
                        InstData::Store { value, .. } => slot(f, value) != s,
                        InstData::MemOp { args, .. } => slot(f, args[2]) != s,
                        _ => false,
                    };
                    if !address_only && esc_sites[s.index()].last() != Some(&(b, k as u32)) {
                        esc_sites[s.index()].push((b, k as u32));
                    }
                }
            });
        }
    }

    let cfg = &ana.cfg;
    let mut reach: Option<Option<(Vec<u32>, Vec<u32>)>> = None;
    let mut dirty = BitSet::new(ns);
    let mut removed: Vec<Inst> = Vec::new();
    let mut placed: rustc_hash::FxHashMap<Inst, SmallVec<[Inst; 2]>> = rustc_hash::FxHashMap::default();
    let mut rewrites: Vec<(Inst, usize, Value)> = Vec::new();
    let mut touched_blocks: Vec<Block> = Vec::new();
    let mut seen_blocks = BitSet::new(f.blocks.len());
    let mut unscope: SmallVec<[StackSlot; 2]> = SmallVec::new();

    'cand: for &(b, mpos, mc) in &cands {
        let InstData::MemOp { args: [d, src, n], .. } = *f.inst(mc) else { unreachable!() };
        let len = const_len(f, n).unwrap();
        let sl = loc(f, src, 0, len);
        let dl = loc(f, d, 0, len);
        let (Base::Slot(ss), Base::Slot(ds)) = (sl.base, dl.base) else { continue };
        if dirty.contains(ss.index()) || dirty.contains(ds.index()) || src_too_many.contains(ss.index()) {
            continue;
        }
        // `ss` must have exactly two non-lifetime users: the `sret` call and `mc`.
        let uses = &src_uses[ss.index()];
        if uses.len() != 2 {
            continue;
        }
        let (cb, cpos, call) = if uses[0].2 == mc {
            uses[1]
        } else if uses[1].2 == mc {
            uses[0]
        } else {
            continue;
        };
        let InstData::Call { callee, args } = *f.inst(call) else { continue };
        let params = &cx.decls.func(callee).sig.params;
        let Some(sret_idx) = params.iter().position(|p| p.purpose == ArgPurpose::StructReturn) else {
            continue;
        };
        let arg_list = f.list(args);
        if sret_idx >= arg_list.len() {
            continue;
        }
        if crate::alias::decompose(f, arg_list[sret_idx], 0) != (Base::Slot(ss), 0) {
            continue;
        }
        // Neither `ss` (in any other arg) nor `ds` (in any arg) may be passed to `call`.
        for (idx, &av) in arg_list.iter().enumerate() {
            let aslot = slot(f, av);
            if aslot == ds || (idx != sret_idx && aslot == ss) {
                continue 'cand;
            }
        }
        // Also ensure `mc` itself does not use `ss` as destination or length.
        if slot(f, d) == ss || slot(f, n) == ss {
            continue;
        }
        // Straight-line single-predecessor chain ending at `b`, containing `call` before `mc`.
        let mut chain: SmallVec<[Block; 8]> = SmallVec::new();
        chain.push(b);
        let mut cur = b;
        while let [p] = cfg.preds(cur) {
            if *p == b || chain.contains(p) || chain.len() > 64 {
                break;
            }
            chain.push(*p);
            cur = *p;
        }
        chain.reverse();
        let last = chain.len() - 1;
        let Some(first_ci) = chain.iter().position(|&c| c == cb) else { continue };
        if cb == b && cpos >= mpos {
            continue;
        }
        let head = chain[first_ci];
        // `ds` must not have escaped on any path that can reach `call`.
        let mut d_escaped = escaped.contains(ds.index());
        if d_escaped {
            let r = reach.get_or_insert_with(|| lowest_reachable(cfg, ana.rpo(), f.blocks.len()));
            if let Some((num, low)) = r {
                let head_num = num[head.index()];
                let after_copy = cfg.succs(b).iter().all(|s| low[s.index()] > head_num);
                d_escaped = !esc_sites[ds.index()].iter().all(|&(eb, ek)| match chain.iter().position(|&c| c == eb) {
                    Some(ci) if ci >= first_ci => ci == last && ek > mpos && after_copy,
                    _ => low[eb.index()] > head_num,
                });
            }
        }
        if d_escaped {
            continue;
        }
        // Nothing between `call` and `mc` may touch `dl`. When the only
        // destination marker in between is `lifetime_start` on a whole-slot
        // copy, hoist it before `call` so `lifetime_end` stays intact for
        // slot coloring.
        let whole_dst = dl.off == 0 && dl.size == u64::from(f.slots[ds.index()].size);
        let mut dst_starts: SmallVec<[(Block, Inst); 2]> = SmallVec::new();
        let mut unscope_dst = false;
        for ci in first_ci..=last {
            let insts = f.block_insts(chain[ci]);
            let from = if ci == first_ci { cpos as usize + 1 } else { 0 };
            let to = if ci == last { mpos as usize } else { insts.len() };
            for &i in &insts[from..to] {
                if let InstData::Lifetime { kind, slot } = *f.inst(i)
                    && slot == ds
                {
                    if kind == LifetimeKind::Start && whole_dst {
                        dst_starts.push((chain[ci], i));
                    } else {
                        unscope_dst = true;
                    }
                }
                if touches_slot(f, i, ds, &dl, false) {
                    continue 'cand;
                }
            }
        }
        // Nor on any side exit (including `Invoke` unwind edges) leaving the
        // chain between `call` and `mc`.
        let mut work: SmallVec<[Block; 8]> = SmallVec::new();
        for ci in first_ci..last {
            for &s in cfg.succs(chain[ci]) {
                if s != chain[ci + 1] {
                    work.push(s);
                }
            }
        }
        if !work.is_empty() {
            seen_blocks.clear();
            let mut count = 0;
            while let Some(x) = work.pop() {
                if !seen_blocks.insert(x.index()) {
                    continue;
                }
                count += 1;
                if count > MERGE_SIDE_BLOCKS || esc_sites[ds.index()].iter().any(|s| s.0 == x) {
                    continue 'cand;
                }
                let insts = f.block_insts(x);
                let to = if x == head { cpos as usize } else { insts.len() };
                for &i in &insts[..to] {
                    if touches_slot(f, i, ds, &dl, false) {
                        continue 'cand;
                    }
                }
                if x != head {
                    work.extend(cfg.succs(x).iter().copied());
                }
            }
        }
        // Commit: direct `call` to write `sret` straight into `ds + dl.off`.
        let req_align = f.slots[ss.index()].align;
        if f.slots[ds.index()].align < req_align {
            f.slots[ds.index()].align = req_align;
        }
        if !unscope_dst && !dst_starts.is_empty() {
            let ls = f.make_inst(InstData::Lifetime { kind: LifetimeKind::Start, slot: ds }, &[]);
            placed.entry(call).or_default().push(ls);
            for &(sb, si) in &dst_starts {
                removed.push(si);
                if !touched_blocks.contains(&sb) {
                    touched_blocks.push(sb);
                }
            }
        }
        let ptr_ty = f.ptr_ty();
        let (ni, nv) = make1(f, InstData::StackAddr { slot: ds, offset: dl.off as i32 }, ptr_ty);
        placed.entry(call).or_default().push(ni);
        rewrites.push((call, sret_idx, nv));
        removed.push(mc);
        dirty.insert(ss.index());
        dirty.insert(ds.index());
        if unscope_dst {
            unscope.push(ds);
        }
        if !touched_blocks.contains(&cb) {
            touched_blocks.push(cb);
        }
        if !touched_blocks.contains(&b) {
            touched_blocks.push(b);
        }
    }

    if removed.is_empty() {
        return false;
    }
    for (call, sret_idx, nv) in rewrites {
        crate::thread::clone_lists(f, call);
        if let InstData::Call { args, .. } = *f.inst(call) {
            f.pool[args.start as usize + sret_idx] = nv;
        }
    }
    for b in touched_blocks {
        let old = std::mem::take(&mut f.blocks[b.index()].insts);
        let mut new = Vec::with_capacity(old.len() + 4);
        for i in old {
            if removed.contains(&i) {
                continue;
            }
            if let Some(p) = placed.get(&i) {
                new.extend(p.iter().copied());
            }
            new.push(i);
        }
        f.blocks[b.index()].insts = new;
    }
    if !unscope.is_empty() {
        crate::util::drop_lifetimes_where(f, |s| unscope.contains(&s));
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::OptLevel;
    use crate::fnattr::{AttrView, Summaries, Summary};
    use crate::test_util::{body, parse, run_pass_fn, run_passes_fn};
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::verify::verify_module;

    const FILL: &str = "\
data @out local data align 8 zero 80
func @fill(i64, i8, i64) -> i64 local {
  ss0 = slot 80 align 8
block0(out: i64, byte: i8, path: i64):
  tmp = stack_addr ss0
  middle = stack_addr ss0+8
  len = iconst.i64 64
  marker = iconst.i64 42
  store marker, tmp
  memset middle, byte, len
  brif path, block1, block2
block1:
  store marker, out+8
  jump block2
block2:
  old = load.i64 out+8
  store marker, tmp+8
  store marker, tmp+72
  size = iconst.i64 80
  memcpy out, tmp, size
  new = load.i64 out+8
  r = bxor old, new
  return r
}
func @drive(i8, i64) -> i64 export {
block0(byte: i8, path: i64):
  out = symbol_addr @out
  result = call @fill(out, byte, path)
  return result
}
";

    const LOOP_COPY: &str = "\
func @loop_copy(i64) -> i64 export {
  ss0 = slot 256 align 8
  ss1 = slot 256 align 8
block0(seed: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  five = iconst.i64 5
  eight = iconst.i64 8
  tmp = stack_addr ss0
  jump block1(zero)
block1(i: i64):
  off = imul i, eight
  addr = iadd tmp, off
  store i, addr
  next = iadd i, one
  more = icmp ult next, five
  brif more, block1(next), block2
block2:
  size = iconst.i64 256
  dst = stack_addr ss1
  src = stack_addr ss0
  memcpy dst, src, size
  a = load.i64 dst
  b = load.i64 dst+8
  r = iadd a, b
  return r
}
";

    const RETURN_SLOT: &str = "\
data @out local data align 16 zero 48
func @build(i64 sret, i64) local {
HEAD
  ss0 = slot 40 align ALIGN
block0(ret: i64, n: i64):
  tmp = stack_addr ss0
  third = stack_addr ss0+16
  size = iconst.i64 40
  zero = iconst.i64 0
  one = iconst.i64 1
  eight = iconst.i64 8
  three = iconst.i64 3
  store notrap aligned stack n, tmp
EARLY
  brif n, block1(zero), block3
block1(i: i64):
  off = imul i, eight
  at = iadd third, off
  store notrap aligned stack i, at
  next = iadd i, one
  more = icmp ult next, three
  brif more, block2, block4
block2: jump block1(next)
block3:
  store notrap aligned stack one, third
  memcpy ret, tmp, size
  return
block4:
  store notrap aligned stack eight, tmp+8
  memcpy ret, tmp, size
  first = load.i64 notrap ret
  sum = iadd first, one
  store notrap sum, ret
LATE
  return
}
func @drive(i64) -> i64 export {
block0(n: i64):
  out = symbol_addr @out
  call @build(out, n)
  r = load.i64 out
  return r
}
";

    const RETURN_ATTRS: &str = "  deref_args 0 40\n  noalias_args 0";

    fn opt_fn(src: &str, name: &str) -> (Module, Module, bool) {
        run_pass_fn(src, name, "memcpyopt", OptLevel::O2)
    }

    fn opt_attrs(src: &str, name: &str, setup: impl FnOnce(&Module, &Summaries)) -> (Module, Module, bool) {
        let orig = parse(src);
        let mut opt = orig.clone();
        let table = Summaries::new(&opt.decls);
        setup(&opt, &table);
        let cx = PassCtx { decls: &opt.decls, level: OptLevel::O2, attrs: Some(AttrView { table: &table, hidden: None }) };
        let id = opt.decls.func_by_name(name).unwrap();
        let changed = crate::run_pass("memcpyopt", opt.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&opt).unwrap();
        (orig, opt, changed)
    }

    fn copies(m: &Module, name: &str) -> usize {
        let f = body(m, name);
        f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::MemOp { kind: MemOpKind::Copy, .. })).count()
    }

    fn lifetime_slots(m: &Module, name: &str) -> Vec<(usize, LifetimeKind)> {
        let f = body(m, name);
        f.layout_insts()
            .filter_map(|(_, i)| match *f.inst(i) {
                InstData::Lifetime { kind, slot } => Some((slot.index(), kind)),
                _ => None,
            })
            .collect()
    }

    fn check_ok(orig: &Module, opt: &Module, name: &str, cases: &[Vec<Val>]) {
        let (f1, f2) = (orig.decls.func_by_name(name).unwrap(), opt.decls.func_by_name(name).unwrap());
        for args in cases {
            let before = run_outcome(orig, f1, args, 1000);
            assert!(before.result.is_ok(), "@{name}({args:?}): {before:?}");
            check_refines(&before, &run_outcome(opt, f2, args, 1000)).unwrap();
        }
    }

    fn check_eq_i64(orig: &Module, opt: &Module, name: &str, cases: &[(i64, i64)]) {
        let (f1, f2) = (orig.decls.func_by_name(name).unwrap(), opt.decls.func_by_name(name).unwrap());
        for &(arg, expected) in cases {
            let before = run_outcome(orig, f1, &[Val::i64(arg)], 1000);
            assert_eq!(before.result, Ok(vec![Val::i64(expected)]));
            check_refines(&before, &run_outcome(opt, f2, &[Val::i64(arg)], 1000)).unwrap();
        }
    }

    fn return_slot_src(head: &str, align: u32, early: &str, late: &str) -> String {
        RETURN_SLOT.replace("HEAD", head).replace("ALIGN", &align.to_string()).replace("EARLY", early).replace("LATE", late)
    }

    fn run_return_slot(head: &str, align: u32, early: &str, late: &str) -> usize {
        let (orig, opt, _) = opt_fn(&return_slot_src(head, align, early, late), "build");
        check_eq_i64(&orig, &opt, "drive", &[(0, 0), (1, 2), (77, 78)]);
        copies(&opt, "build")
    }

    #[test]
    fn loop_built_slot_merge_and_refusals() {
        let (orig, opt, changed) = opt_fn(LOOP_COPY, "loop_copy");
        assert!(changed && copies(&opt, "loop_copy") == 0);
        let f = body(&opt, "loop_copy");
        assert_eq!((f.slots[0].size, f.slots[1].size), (0, 256));
        assert!(f.layout_insts().all(|(_, i)| !matches!(f.inst(i), InstData::StackAddr { slot, .. } if slot.index() == 0)));
        check_ok(&orig, &opt, "loop_copy", &[vec![Val::i64(0)], vec![Val::i64(1)], vec![Val::i64(0x7fff_ffff)]]);

        // Unscoped/unexposed lifetime markers and unreachable uses do not block merge.
        let with_lt = LOOP_COPY
            .replace("  tmp = stack_addr ss0", "  lifetime_start ss0\n  tmp = stack_addr ss0")
            .replace("  dst = stack_addr ss1", "  lifetime_start ss1\n  dst = stack_addr ss1")
            .replace("  r = iadd a, b", "  lifetime_end ss0\n  lifetime_end ss1\n  r = iadd a, b");
        let with_unreach = LOOP_COPY.replace("  return r\n}", "  return r\nblock9:\n  dead_s = load.i64 src\n  dead_d = load.i64 dst\n  jump block9\n}");
        for src in [with_lt, with_unreach] {
            let (orig, opt, _) = opt_fn(&src, "loop_copy");
            assert_eq!(copies(&opt, "loop_copy"), 0);
            check_ok(&orig, &opt, "loop_copy", &[vec![Val::i64(0)], vec![Val::i64(1)]]);
        }

        // Volatile and atomic writes before the copy still merge.
        let vol = "func @vol(i64) -> i64 export {\n  ss0 = slot 256 align 8\n  ss1 = slot 256 align 8\nblock0(seed: i64):\n  s = stack_addr ss0\n  d = stack_addr ss1\n  seven = iconst.i64 7\n  size = iconst.i64 256\n  store volatile seven, s\n  atomic_store seqcst seven, s\n  memcpy d, s, size\n  a = load.i64 d\n  return a\n}\n";
        let (orig, opt, _) = opt_fn(vol, "vol");
        assert_eq!(copies(&opt, "vol"), 0);
        check_eq_i64(&orig, &opt, "vol", &[(0, 7)]);

        // Refusals: read-after-copy, dst read-before-copy, and small (128B) slot stay separate.
        for (why, src, exp_s0) in [
            ("src read after", LOOP_COPY.replace("  r = iadd a, b\n  return r", "  r = iadd a, b\n  old = load.i64 src\n  s = iadd r, old\n  return s"), 256),
            ("dst read before", LOOP_COPY.replace("  dst = stack_addr ss1\n", "  dst = stack_addr ss1\n  early = load.i64 dst\n"), 256),
            ("below 256B", LOOP_COPY.replace("slot 256", "slot 128").replace("iconst.i64 256", "iconst.i64 128"), 128),
        ] {
            let (_, opt, _) = opt_fn(&src, "loop_copy");
            assert_eq!((copies(&opt, "loop_copy"), body(&opt, "loop_copy").slots[0].size), (1, exp_s0), "{why}");
        }
    }

    #[test]
    fn cyclic_copy_and_address_identity_keep_slots_separate() {
        let cyclic = "func @cyclic(i64) -> i64 export {\n  ss0 = slot 256 align 8\n  ss1 = slot 256 align 8\nblock0(seed: i64):\n  s = stack_addr ss0\n  d = stack_addr ss1\n  seven = iconst.i64 7\n  nine = iconst.i64 9\n  zero = iconst.i64 0\n  one = iconst.i64 1\n  two = iconst.i64 2\n  size = iconst.i64 256\n  jump block0b(zero)\nblock0b(j: i64): brif j, block0c, block0d\nblock0c:\n  store seven, s\n  jump block0d\nblock0d:\n  nnext = iadd j, one\n  nmore = icmp ult nnext, two\n  brif nmore, block0b(nnext), block1(zero)\nblock1(i: i64):\n  memcpy d, s, size\n  result = load.i64 d\n  store nine, d\n  next = iadd i, one\n  more = icmp ult next, two\n  brif more, block1(next), block2(result)\nblock2(last: i64): return last\n}\n";
        let (orig, opt, _) = opt_fn(cyclic, "cyclic");
        check_eq_i64(&orig, &opt, "cyclic", &[(0, 7), (3, 7)]);
        assert_eq!(copies(&opt, "cyclic"), 1);

        let id_base = "func @id(i64) -> i64 export {\n  ss0 = slot 256 align 8\n  ss1 = slot 256 align 8\nblock0(seed: i64):\n  s = stack_addr ss0\n  d = stack_addr ss1\n  seven = iconst.i64 7\n  zero = iconst.i64 0\n  one = iconst.i64 1\n  size = iconst.i64 256\n  store seven, s\n  memcpy d, s, size\n  CHECK\n  r = select same, one, zero\n  return r\n}\n";
        for check in ["same = icmp eq s, d", "t = icmp eq zero, zero\n  sel = select t, s, d\n  same = icmp eq sel, d"] {
            let (orig, opt, _) = opt_fn(&id_base.replace("CHECK", check), "id");
            assert_eq!(copies(&opt, "id"), 1, "{check}");
            check_eq_i64(&orig, &opt, "id", &[(0, 0)]);
        }
    }

    #[test]
    fn return_slot_merge_refusals_partial_and_x86_align() {
        assert_eq!(run_return_slot(RETURN_ATTRS, 8, "", ""), 0);
        let (_, opt, _) = opt_fn(&return_slot_src(RETURN_ATTRS, 8, "", ""), "build");
        let f = body(&opt, "build");
        assert_eq!(f.slots[0].size, 0);
        assert!(f.layout_insts().all(|(_, i)| !matches!(*f.inst(i), InstData::Load { flags, .. } | InstData::Store { flags, .. } if flags.contains(MemFlags::STACK))));

        for (what, head, align, early, late) in [
            ("may alias", "  deref_args 0 40", 8, "", ""),
            ("size unknown", "  noalias_args 0", 8, "", ""),
            ("smaller", "  deref_args 0 32\n  noalias_args 0", 8, "", ""),
            ("more aligned", RETURN_ATTRS, 16, "", ""),
            ("written before copy", RETURN_ATTRS, 8, "  store notrap one, ret+8", ""),
            ("tmp written after", RETURN_ATTRS, 8, "", "  store notrap zero, tmp\n  again = load.i64 tmp+8\n  store notrap again, ret+8"),
            ("icmp eq tmp, ret", RETURN_ATTRS, 8, "  same = icmp eq tmp, ret\n  sv = uext.i64 same\n  store notrap sv, tmp+8", ""),
            ("isub tmp, ret", RETURN_ATTRS, 8, "  far = isub tmp, ret\n  same = icmp eq far, zero\n  sv = uext.i64 same\n  store notrap sv, tmp+8", ""),
        ] {
            assert_eq!(run_return_slot(head, align, early, late), 2, "{what}");
        }

        let partial = return_slot_src(RETURN_ATTRS, 8, "", "").replace(
            "  store notrap aligned stack one, third\n  memcpy ret, tmp, size\n  return\n",
            "  store notrap aligned stack one, tmp+8\n  part = iconst.i64 32\n  at8 = iadd ret, eight\n  memcpy at8, tmp, part\n  store notrap zero, ret\n  return\n",
        );
        assert_eq!(partial.matches("memcpy").count(), 2);
        let (orig, opt, _) = opt_fn(&partial, "build");
        assert_eq!(body(&opt, "build").slots[0].size, 40);
        check_ok(&orig, &opt, "drive", &[vec![Val::i64(0)], vec![Val::i64(5)]]);

        let callee = "func @touch(i64) local {\nblock0(p: i64):\n  x = load.i64 p\n  store x, p+8\n  return\n}\n";
        for (x86_64, align, left) in [(true, 8, 0), (false, 8, 2), (false, 1, 0)] {
            let src = format!("{callee}{}", return_slot_src(RETURN_ATTRS, align, "  call @touch(tmp)", ""));
            let mut orig = parse(&src);
            orig.decls.x86_64 = x86_64;
            let mut opt = orig.clone();
            let table = Summaries::new(&opt.decls);
            table.set(opt.decls.func_by_name("touch").unwrap(), Summary { nocapture: 1, ..Default::default() });
            let cx = PassCtx { decls: &opt.decls, level: OptLevel::O2, attrs: Some(AttrView { table: &table, hidden: None }) };
            let bid = opt.decls.func_by_name("build").unwrap();
            crate::run_pass("memcpyopt", opt.bodies[bid.index()].as_mut().unwrap(), &cx);
            verify_module(&opt).unwrap();
            assert_eq!(copies(&opt, "build"), left, "x86_64={x86_64} align={align}");
            check_ok(&orig, &opt, "drive", &[vec![Val::i64(0)], vec![Val::i64(5)]]);
        }
    }

    #[test]
    fn nocapture_and_scoped_lifetime_slot_coloring_guard() {
        let touch_fn = "func @touch(i64) -> i64 local {\nblock0(p: i64):\n  x = load.i64 p\n  return x\n}\n";
        let nocap = format!(
            "{touch_fn}func @nocap(i64) -> i64 export {{\n  ss0 = slot 256 align 8\n  ss1 = slot 256 align 8\nblock0(seed: i64):\n  s = stack_addr ss0\n  d = stack_addr ss1\n  seven = iconst.i64 7\n  size = iconst.i64 256\n  store seven, s\n  touched = call @touch(s)\n  memcpy d, s, size\n  a = load.i64 d\n  return a\n}}\n"
        );
        let with_touch = |src: &str, name: &str| {
            opt_attrs(src, name, |m, table| {
                table.set(m.decls.func_by_name("touch").unwrap(), Summary { no_write: true, nocapture: 1, readonly: 1, ..Default::default() });
            })
        };
        let (orig, opt, _) = with_touch(&nocap, "nocap");
        assert_eq!(copies(&opt, "nocap"), 0);
        check_eq_i64(&orig, &opt, "nocap", &[(0, 7), (2, 7)]);
        assert_eq!(copies(&opt_fn(&nocap, "nocap").1, "nocap"), 1);

        let mk_scoped = |src_s: bool, dst_s: bool, derived: bool| {
            let mut s = format!("{touch_fn}{LOOP_COPY}");
            if src_s { s = s.replace("  tmp = stack_addr ss0", "  lifetime_start ss0\n  tmp = stack_addr ss0"); }
            if dst_s { s = s.replace("  dst = stack_addr ss1", "  lifetime_start ss1\n  dst = stack_addr ss1"); }
            let call = if derived { "  dp = iadd dst, eight\n  after = call @touch(dp)\n" } else { "  after = call @touch(dst)\n" };
            s = s.replace("  memcpy dst, src, size\n", &format!("  memcpy dst, src, size\n{call}"));
            let ends = format!("{}{}", if src_s { "  lifetime_end ss0\n" } else { "" }, if dst_s { "  lifetime_end ss1\n" } else { "" });
            s.replace("  r = iadd a, b", &format!("{ends}  r = iadd a, b"))
        };
        for (src_s, dst_s, derived, exp) in [
            (true, true, false, 1), (true, false, false, 1), (false, true, false, 1), (true, true, true, 1),
            (false, false, false, 0), (false, false, true, 0),
        ] {
            let (orig, opt, _) = with_touch(&mk_scoped(src_s, dst_s, derived), "loop_copy");
            assert_eq!(copies(&opt, "loop_copy"), exp, "src={src_s} dst={dst_s} derived={derived}");
            if exp == 1 {
                let bm = lifetime_slots(&orig, "loop_copy");
                assert!(!bm.is_empty() && lifetime_slots(&opt, "loop_copy") == bm);
            }
            check_ok(&orig, &opt, "loop_copy", &[vec![Val::i64(1)]]);
        }
    }

    #[test]
    fn fill_in_place_builder_cleanup_and_refusals() {
        let (orig, opt, changed) = opt_fn(FILL, "fill");
        assert!(changed && copies(&opt, "fill") == 0);
        let f = body(&opt, "fill");
        assert_eq!(f.layout_insts().find(|&(_, i)| matches!(f.inst(i), InstData::MemOp { kind: MemOpKind::Set, .. })).unwrap().0, Block::new(2));
        let cases: Vec<Vec<Val>> = [0i64, 1].into_iter().flat_map(|p| [0i8, 0x6b, -1].into_iter().map(move |b| vec![Val::i8(b), Val::i64(p)])).collect();
        check_ok(&orig, &opt, "drive", &cases);

        let builder = FILL
            .replace("middle = stack_addr ss0+8", "middle = stack_addr ss0")
            .replace("  store marker, tmp\n", "")
            .replace("  store marker, tmp+8\n", "")
            .replace("size = iconst.i64 80", "size = iconst.i64 64");
        let ops = |m: &Module| {
            let f = body(m, "fill");
            let n = |op| f.layout_insts().filter(|&(_, i)| f.inst(i).opcode_name() == op).count();
            (n("memset"), n("memcpy"), n("store"))
        };
        let dcases = [vec![Val::i8(0x6b), Val::i64(0)], vec![Val::i8(0x6b), Val::i64(1)]];
        for (src, exp) in [
            (builder.clone(), (1, 0, 1)),
            (builder.replace("  memset middle, byte, len\n", "  store marker, tmp+8\n"), (0, 0, 2)),
            (builder.replace("store marker, tmp+72", "store marker, tmp+60"), (1, 1, 2)),
            (builder.replace("new = load.i64 out+8", "new = load.i64 tmp+72"), (1, 1, 2)),
        ] {
            let (orig, opt, _) = opt_fn(&src, "fill");
            assert_eq!(ops(&opt), exp);
            check_ok(&orig, &opt, "drive", &dcases);
        }

        for (idx, src) in [
            FILL.replace("old = load.i64 out+8", "old = load.i64 tmp+8"),
            FILL.replace("size = iconst.i64 80", "size = iconst.i64 60"),
            FILL.replace("  memset middle, byte, len\n", "").replace("block1:\n", "block1:\n  memset middle, byte, len\n"),
            FILL.replace("store marker, tmp+72", "store volatile marker, tmp+72"),
            FILL.replace("memcpy out, tmp, size", "memmove middle, tmp, len"),
        ].into_iter().enumerate() {
            let (orig, opt, _) = opt_fn(&src, "fill");
            let kind = if idx == 4 { MemOpKind::Move } else { MemOpKind::Copy };
            let f = body(&opt, "fill");
            assert!(f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::MemOp { kind: k, .. } if *k == kind)));
            check_ok(&orig, &opt, "drive", &[vec![Val::i8(0x6b), Val::i64(1)]]);
        }
    }

    #[test]
    fn sync_barriers_block_forwarding_and_in_place_build() {
        for barrier in ["a = atomic_load.i64 acquire v0", "a = atomic_load.i64 seqcst v0", "fence acquire"] {
            let src = format!("func @f(i64, i64) -> i64 export {{\n  ss0 = slot 8 align 8\nblock0(v0: i64, v1: i64):\n  p = stack_addr ss0\n  eight = iconst.i64 8\n  memcpy p, v0, eight\n  {barrier}\n  v = load.i64 p\n  r = iadd v, v1\n  return r\n}}\n");
            let (_, opt, _) = opt_fn(&src, "f");
            let f = body(&opt, "f");
            let slot = f.layout_insts().find_map(|(_, i)| matches!(f.inst(i), InstData::StackAddr { .. }).then_some(f.first_result(i))).unwrap();
            let InstData::Load { addr, .. } = *f.inst(f.layout_insts().find_map(|(_, i)| matches!(f.inst(i), InstData::Load { .. }).then_some(i)).unwrap()) else { unreachable!() };
            assert_eq!(f.resolve(addr), slot, "{barrier}");
        }

        let src = "func @f(i64) -> i64 local {\n  ss0 = slot 8 align 8\nblock0(src: i64):\n  p = stack_addr ss0\n  eight = iconst.i64 8\n  k = iconst.i64 1024\n  out = iadd src, k\n  memcpy p, src, eight\n  a = atomic_load.i64 acquire src\n  memcpy out, p, eight\n  v = load.i64 out\n  r = iadd v, a\n  return r\n}\n";
        let (_, opt, _) = opt_fn(src, "f");
        let f = body(&opt, "f");
        let order: Vec<Inst> = f.layout_insts().map(|(_, i)| i).collect();
        let cs: Vec<usize> = order.iter().enumerate().filter(|&(_, &i)| matches!(f.inst(i), InstData::MemOp { kind: MemOpKind::Copy, .. })).map(|(k, _)| k).collect();
        let atomic = order.iter().position(|&i| matches!(f.inst(i), InstData::AtomicLoad { .. })).unwrap();
        assert!(cs.len() == 2 && cs[0] < atomic);
    }

    #[test]
    fn elide_call_slots_alias_unwind_shared_cse_and_join_copies() {
        let ok_src = "func @make(i64 sret, i64) local {\nblock0(out: i64, x: i64):\n  store x, out\n  k1 = iconst.i64 1\n  y = iadd x, k1\n  store y, out+8\n  return\n}\nfunc @caller(i64) -> i64 export {\n  ss0 = slot 16 align 16\n  ss1 = slot 32 align 8\nblock0(x: i64):\n  tmp = stack_addr ss0\n  call @make(tmp, x)\n  dst = stack_addr ss1+16\n  n = iconst.i64 16\n  memcpy dst, tmp, n\n  a = load.i64 dst\n  b = load.i64 dst+8\n  r = iadd a, b\n  return r\n}\n";
        let (orig, opt, changed) = opt_fn(ok_src, "caller");
        assert!(changed && copies(&opt, "caller") == 0 && body(&opt, "caller").slots[1].align >= 16);
        check_ok(&orig, &opt, "caller", &[vec![Val::i64(0)], vec![Val::i64(41)], vec![Val::i64(-7)]]);

        let alias_src = "decl @add_in(i64 sret, i64) import\nfunc @c() -> i64 export {\n  ss0 = slot 16 align 8\n  ss1 = slot 16 align 8\nblock0:\n  tmp = stack_addr ss0\n  dst = stack_addr ss1\n  call @add_in(tmp, dst)\n  n = iconst.i64 16\n  memcpy dst, tmp, n\n  v = load.i64 dst\n  return v\n}\n";
        let unwind_src = "unwind\ndecl @may_panic(i64 sret) import\ndecl @observe(i64) import\nfunc @c() -> i64 export {\n  ss0 = slot 16 align 8\n  ss1 = slot 16 align 8\nblock0:\n  dst = stack_addr ss1\n  z = iconst.i64 42\n  store z, dst\n  tmp = stack_addr ss0\n  call @may_panic(tmp)\n  invoke block1, unwind block2\nblock1:\n  n = iconst.i64 16\n  memcpy dst, tmp, n\n  v = load.i64 dst\n  return v\nblock2: cold\n  lp = landingpad\n  old = load.i64 dst\n  call @observe(old)\n  trap 1\n}\n";
        assert_eq!((copies(&opt_fn(alias_src, "c").1, "c"), copies(&opt_fn(unwind_src, "c").1, "c")), (1, 1));

        // `cse` + `memcpyopt` must invalidate shared alias facts after redirecting sret before `merge_slots`.
        let cse_src = "data @gv local data align 8 zero 8\nfunc @make(i64 sret, i64) local {\nblock0(out: i64, x: i64):\n  store x, out\n  k8 = iconst.i64 8\n  p1 = iadd out, k8\n  store x, p1\n  return\n}\nfunc @caller(i64) -> i64 export {\n  ss0 = slot 16 align 8\n  ss1 = slot 16 align 8\n  ss2 = slot 8 align 8\nblock0(x: i64):\n  s0 = stack_addr ss0\n  s1 = stack_addr ss1\n  s2 = stack_addr ss2\n  call @make(s0, x)\n  n16 = iconst.i64 16\n  memcpy s1, s0, n16\n  n8 = iconst.i64 8\n  memcpy s2, s1, n8\n  a = load.i64 s2\n  gp = symbol_addr @gv\n  g = load.i64 gp\n  r = iadd a, g\n  return r\n}\n";
        let (orig, opt) = run_passes_fn(cse_src, "caller", &["cse", "memcpyopt"], OptLevel::O2);
        let cases: Vec<Vec<Val>> = [0i64, 1, 41, -7, i64::MAX].into_iter().map(|x| vec![Val::i64(x)]).collect();
        check_ok(&orig, &opt, "caller", &cases);

        // `push_join_copies` eliminates reverse round-trip copy across a join at O3.
        let join_src = "func @join_copy(i64, i64) -> i64 export {\n  ss0 = slot 32 align 8\n  ss1 = slot 32 align 8\nblock0(cond: i64, x: i64):\n  s0 = stack_addr ss0\n  s1 = stack_addr ss1\n  store x, s0\n  one = iconst.i64 1\n  x1 = iadd x, one\n  store x1, s0+8\n  store x, s0+16\n  store x1, s0+24\n  n32 = iconst.i64 32\n  brif cond, block1, block2\nblock1:\n  memcpy s1, s0, n32\n  jump block3\nblock2:\n  two = iconst.i64 2\n  x2 = iadd x, two\n  store x2, s1\n  store x2, s1+8\n  store x2, s1+16\n  store x2, s1+24\n  jump block3\nblock3:\n  memcpy s0, s1, n32\n  a = load.i64 s0\n  b = load.i64 s0+8\n  r = iadd a, b\n  return r\n}\n";
        let (orig, opt, changed) = run_pass_fn(join_src, "join_copy", "memcpyopt", OptLevel::O3);
        let jf = body(&opt, "join_copy");
        assert!(changed && jf.layout_insts().filter(|&(_, i)| matches!(jf.inst(i), InstData::MemOp { .. })).count() <= 2);
        let jcases: Vec<Vec<Val>> = [0i64, 1].into_iter().flat_map(|c| [0i64, 10, -5].into_iter().map(move |x| vec![Val::i64(c), Val::i64(x)])).collect();
        check_ok(&orig, &opt, "join_copy", &jcases);
    }

    #[test]
    fn lifetime_hoisting_and_partial_dst_unscoping() {
        let helpers = "func @make_big(ptr sret, i64) local {\nblock0(out: ptr, x: i64):\n  store x, out\n  return\n}\nfunc @escape_big(ptr) local {\nblock0(p: ptr):\n  v = load.i64 p\n  one = iconst.i64 1\n  nv = iadd v, one\n  store nv, p\n  return\n}\n";
        let seq_sret = format!("{helpers}func @seq_sret(i64) -> i64 export {{\n  ss0 = slot 128 align 8\n  ss1 = slot 128 align 8\n  ss2 = slot 128 align 8\n  ss3 = slot 128 align 8\nblock0(x: i64):\n  n128 = iconst.i64 128\n  lifetime_start ss0\n  p0 = stack_addr ss0\n  call @make_big(p0, x)\n  lifetime_start ss1\n  p1 = stack_addr ss1\n  memcpy p1, p0, n128\n  lifetime_end ss0\n  call @escape_big(p1)\n  a = load.i64 p1\n  lifetime_end ss1\n  lifetime_start ss2\n  p2 = stack_addr ss2\n  call @make_big(p2, a)\n  lifetime_start ss3\n  p3 = stack_addr ss3\n  memcpy p3, p2, n128\n  lifetime_end ss2\n  call @escape_big(p3)\n  b = load.i64 p3\n  lifetime_end ss3\n  r = iadd a, b\n  return r\n}}\n");
        let (orig, opt, changed) = opt_fn(&seq_sret, "seq_sret");
        assert!(changed && copies(&opt, "seq_sret") == 0);
        let m = lifetime_slots(&opt, "seq_sret");
        for s in [1, 3] { assert!(m.contains(&(s, LifetimeKind::Start)) && m.contains(&(s, LifetimeKind::End)), "{m:?}"); }
        check_ok(&orig, &opt, "seq_sret", &[vec![Val::i64(0)], vec![Val::i64(7)], vec![Val::i64(-3)]]);

        let seq_copy = format!("{helpers}func @seq_copy(i64) -> i64 export {{\n  ss0 = slot 128 align 8\n  ss1 = slot 128 align 8\nblock0(x: i64):\n  n128 = iconst.i64 128\n  lifetime_start ss0\n  p0 = stack_addr ss0\n  store x, p0\n  lifetime_start ss1\n  p1 = stack_addr ss1\n  memcpy p1, p0, n128\n  lifetime_end ss0\n  call @escape_big(p1)\n  a = load.i64 p1\n  lifetime_end ss1\n  return a\n}}\n");
        let (orig, opt, changed) = opt_fn(&seq_copy, "seq_copy");
        assert!(changed && copies(&opt, "seq_copy") == 0);
        let m = lifetime_slots(&opt, "seq_copy");
        assert!(m.contains(&(1, LifetimeKind::Start)) && m.contains(&(1, LifetimeKind::End)), "{m:?}");
        check_ok(&orig, &opt, "seq_copy", &[vec![Val::i64(0)], vec![Val::i64(19)], vec![Val::i64(-4)]]);

        let partial = format!("{helpers}func @partial_sret(i64) -> i64 export {{\n  ss0 = slot 64 align 8\n  ss1 = slot 128 align 8\nblock0(x: i64):\n  n64 = iconst.i64 64\n  lifetime_start ss0\n  p0 = stack_addr ss0\n  call @make_big(p0, x)\n  lifetime_start ss1\n  p1 = stack_addr ss1\n  memcpy p1, p0, n64\n  lifetime_end ss0\n  a = load.i64 p1\n  lifetime_end ss1\n  return a\n}}\n");
        let (orig, opt, changed) = opt_fn(&partial, "partial_sret");
        assert!(changed && copies(&opt, "partial_sret") == 0);
        assert!(!lifetime_slots(&opt, "partial_sret").iter().any(|&(s, _)| s == 1));
        check_ok(&orig, &opt, "partial_sret", &[vec![Val::i64(0)], vec![Val::i64(42)], vec![Val::i64(-9)]]);
    }

    #[test]
    fn prefilter_skips_non_candidates_and_preserves_forwarding() {
        assert!(!opt_fn("func @f(i64, i64) export {\nblock0(d: i64, s: i64):\n  n = iconst.i64 32\n  memcpy d, s, n\n  return\n}\n", "f").2);
        assert!(!opt_fn("decl @init(i64) import\nfunc @f(i64) export {\n  ss0 = slot 24 align 8\nblock0(out: i64):\n  p = stack_addr ss0\n  call @init(p)\n  n = iconst.i64 24\n  memcpy out, p, n\n  return\n}\n", "f").2);

        let sym_val = |m: &Module, f: &Function, name: &str| {
            f.layout_insts().find_map(|(_, i)| match *f.inst(i) {
                InstData::SymbolAddr { sym: Symbol::Data(d), .. } if m.decls.data(d).name == name => Some(f.first_result(i)),
                _ => None,
            }).unwrap()
        };

        let (_, opt, changed) = opt_fn("data @dst local data align 8 zero 32\ndata @src local data align 8 zero 32\nfunc @f() -> i64 export {\nblock0:\n  dst = symbol_addr @dst\n  src = symbol_addr @src\n  n = iconst.i64 32\n  memcpy dst, src, n\n  v = load.i64 dst+8\n  return v\n}\n", "f");
        assert!(changed);
        let f = body(&opt, "f");
        let src_v = sym_val(&opt, f, "src");
        assert!(f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Load { addr, offset: 8, .. } if f.resolve(addr) == src_v)));

        assert!(opt_fn("data @dst local data align 8 zero 32\ndata @src local data align 8 zero 32\nfunc @f() -> i64 export {\nblock0:\n  dst = symbol_addr @dst\n  src = symbol_addr @src\n  jump block2\nblock1:\n  v = load.i64 dst+8\n  return v\nblock2:\n  n = iconst.i64 32\n  memcpy dst, src, n\n  jump block1\n}\n", "f").2);

        let (_, opt_c, changed_c) = opt_fn("data @a local data align 8 zero 32\ndata @b local data align 8 zero 32\ndata @c local data align 8 zero 32\nfunc @f() export {\nblock0:\n  a = symbol_addr @a\n  b = symbol_addr @b\n  c = symbol_addr @c\n  n = iconst.i64 32\n  memcpy b, a, n\n  memcpy c, b, n\n  return\n}\n", "f");
        assert!(changed_c);
        let fc = body(&opt_c, "f");
        let a_v = sym_val(&opt_c, fc, "a");
        assert_eq!(fc.layout_insts().filter(|&(_, i)| matches!(*fc.inst(i), InstData::MemOp { kind: MemOpKind::Copy, args: [_, s, _] } if fc.resolve(s) == a_v)).count(), 2);
    }
}
