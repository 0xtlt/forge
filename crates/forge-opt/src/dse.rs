//! Dead store elimination.
//!
//! * Removes stores/memops into unread non-escaping stack slots.
//! * Removes intra-block writes fully overwritten (by one or several later writes)
//!   with no intervening read (calls/atomics block elimination of non-local stores).
//! * Eliminates redundant store-backs (`load` then `store` of the same value/tag).
//! * Removes writes to private stack slots dead before overwrite, lifetime end, or exit.

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::alias::{AliasInfo, Base, Loc, loc};
use crate::util::*;

/// Stack slot derived from `v` via `StackAddr` and constant `iadd`/`isub` offsets.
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
    // Single-pass pre-scan to skip full DSE on no-op functions.
    let resolved = crate::util::pipe_operands_resolved(f);
    let has_slots = !f.slots.is_empty();
    let entry = f.layout.first().copied();
    let mut may_half = false;
    let mut may_storeback = false;
    let mut need_full = false;
    let mut written_slots = BitSet::new(f.slots.len());
    let mut exit_slots = BitSet::new(f.slots.len());
    let mut entry_read_after = BitSet::new(if has_slots { f.slots.len() } else { 0 });
    let mut later: SmallVec<[Loc; 32]> = SmallVec::new();
    let materialize_first = |f: &Function, first_write: &mut Option<Inst>, later: &mut SmallVec<[Loc; 32]>| {
        if let Some(prev) = first_write.take() {
            let pl = match *f.inst(prev) {
                InstData::Store { addr: pa, value: pv, offset: po, .. } => {
                    loc(f, pa, i64::from(po), f.value_type(pv).bytes() as u64)
                }
                InstData::MemOp { args: [pd, _, pl], .. } => loc(f, pd, 0, memop_size(f, pl)),
                _ => unreachable!(),
            };
            if pl.size != u64::MAX && pl.base != Base::Unknown {
                later.push(pl);
            }
        }
    };
    'scan: for &b in &f.layout {
        let insts = f.block_insts(b);
        let is_entry = has_slots && Some(b) == entry;
        let exits = has_slots
            && matches!(insts.last().map(|&i| f.inst(i)), Some(InstData::Return { .. } | InstData::Trap { .. }));
        let invoking = if cx.decls.unwind { f.invoking_call(b) } else { None };
        let mut half_lanes = 0u8;
        later.clear();
        // Defer resolving the block's last write until an earlier write/read needs it.
        let mut first_write: Option<Inst> = None;
        for &i in insts.iter().rev() {
            if Some(i) == invoking {
                later.clear();
                first_write = None;
            }
            let l = match *f.inst(i) {
                InstData::Store { flags, addr, value, offset } if !flags.contains(MemFlags::VOLATILE) => {
                    let mut cached_l: Option<Loc> = None;
                    if !may_half || !may_storeback {
                        let mut v = if resolved { value } else { f.resolve(value) };
                        if !may_half
                            && let Some(&InstData::ExtractLane { lane: lane @ (0 | 1), shape, .. }) = f.value_inst_data(v)
                            && shape.bits() == 128
                            && shape.lane_bits() == 64
                        {
                            half_lanes |= 1 << lane;
                            if half_lanes == 3 {
                                may_half = true;
                            }
                        }
                        if !may_storeback {
                            v = strip_nonnull(f, v);
                            if let Some(&InstData::Load { ty, flags: lf, addr: la, offset: lo }) = f.value_inst_data(v)
                                && !lf.contains(MemFlags::VOLATILE)
                                && ty == f.value_type(value)
                            {
                                let l = loc(f, addr, i64::from(offset), ty.bytes() as u64);
                                cached_l = Some(l);
                                if l.base != Base::Unknown && l == loc(f, la, i64::from(lo), ty.bytes() as u64) {
                                    may_storeback = true;
                                }
                            }
                        }
                    }
                    if need_full {
                        if may_half && may_storeback {
                            break 'scan;
                        }
                        continue;
                    }
                    if !has_slots && later.is_empty() && first_write.is_none() {
                        first_write = Some(i);
                        continue;
                    }
                    materialize_first(f, &mut first_write, &mut later);
                    cached_l.unwrap_or_else(|| loc(f, addr, i64::from(offset), f.value_type(value).bytes() as u64))
                }
                InstData::MemOp { kind, args: [dst, src, len] } => {
                    if need_full {
                        continue;
                    }
                    let size = memop_size(f, len);
                    let ld = if !has_slots && later.is_empty() && first_write.is_none() {
                        first_write = Some(i);
                        None
                    } else {
                        materialize_first(f, &mut first_write, &mut later);
                        Some(loc(f, dst, 0, size))
                    };
                    if let Some(l) = ld {
                        if let Base::Slot(slot) = l.base {
                            if !is_entry || !entry_read_after.contains(slot.index()) {
                                if exits {
                                    exit_slots.insert(slot.index());
                                }
                                written_slots.insert(slot.index());
                            }
                            if is_entry
                                && l.off == 0
                                && size != u64::MAX
                                && size >= u64::from(f.slots[slot.index()].size)
                            {
                                entry_read_after.remove(slot.index());
                            }
                        }
                        if fully_overwritten(&l, &later) {
                            need_full = true;
                            continue;
                        }
                        if l.size != u64::MAX && l.base != Base::Unknown {
                            if later.len() == 48 {
                                need_full = true;
                                continue;
                            }
                            later.push(l);
                        }
                    }
                    if kind != MemOpKind::Set {
                        if !later.is_empty() || first_write.is_some() {
                            materialize_first(f, &mut first_write, &mut later);
                            if !later.is_empty() {
                                let ls = loc(f, src, 0, size);
                                if ls.base != Base::Unknown {
                                    later.retain(|k| !(k.base == ls.base && k.overlaps(&ls, f.ptr_32)));
                                }
                            }
                        }
                        if is_entry && let Some(s) = direct_slot_of(f, src, resolved) {
                            entry_read_after.insert(s.index());
                        }
                    }
                    continue;
                }
                InstData::Load { ty, addr, offset, .. } => {
                    if !need_full {
                        if !later.is_empty() || first_write.is_some() {
                            materialize_first(f, &mut first_write, &mut later);
                            if !later.is_empty() {
                                let l = loc(f, addr, i64::from(offset), ty.bytes() as u64);
                                if l.base != Base::Unknown {
                                    later.retain(|k| !(k.base == l.base && k.overlaps(&l, f.ptr_32)));
                                }
                            }
                        }
                        if is_entry && let Some(s) = direct_slot_of(f, addr, resolved) {
                            entry_read_after.insert(s.index());
                        }
                    }
                    continue;
                }
                InstData::AtomicLoad { addr, ty, .. }
                | InstData::AtomicRmw { addr, ty, .. }
                | InstData::AtomicCas { addr, ty, .. } => {
                    if !need_full {
                        if !has_slots {
                            later.clear();
                            first_write = None;
                        } else if !later.is_empty() {
                            later.retain(|k| matches!(k.base, Base::Slot(_)));
                            if !later.is_empty() {
                                let l = loc(f, addr, 0, ty.bytes() as u64);
                                if l.base != Base::Unknown {
                                    later.retain(|k| !(k.base == l.base && k.overlaps(&l, f.ptr_32)));
                                }
                            }
                        }
                        if is_entry && let Some(s) = direct_slot_of(f, addr, resolved) {
                            entry_read_after.insert(s.index());
                        }
                    }
                    continue;
                }
                InstData::Fence { .. } | InstData::AtomicStore { .. } => {
                    if !need_full {
                        if !has_slots {
                            later.clear();
                            first_write = None;
                        } else if !later.is_empty() {
                            later.retain(|k| matches!(k.base, Base::Slot(_)));
                        }
                    }
                    continue;
                }
                InstData::Call { .. } | InstData::CallIndirect { .. } => {
                    if !need_full {
                        if cx.attrs.is_none() || cx.call_may_unwind(f, i) {
                            if !has_slots {
                                later.clear();
                                first_write = None;
                            } else if !later.is_empty() {
                                later.retain(|k| matches!(k.base, Base::Slot(_)));
                            }
                        }
                        if is_entry {
                            f.for_each_arg(i, |a| {
                                if let Some(s) = direct_slot_of(f, a, resolved) {
                                    entry_read_after.insert(s.index());
                                }
                            });
                        }
                    }
                    continue;
                }
                InstData::Lifetime { kind: LifetimeKind::End | LifetimeKind::Start, slot } => {
                    if is_entry && !need_full {
                        entry_read_after.remove(slot.index());
                    }
                    continue;
                }
                _ => continue,
            };
            if let Base::Slot(slot) = l.base {
                if !is_entry || !entry_read_after.contains(slot.index()) {
                    if exits {
                        exit_slots.insert(slot.index());
                    }
                    written_slots.insert(slot.index());
                }
                if is_entry && l.off == 0 && l.size >= u64::from(f.slots[slot.index()].size) {
                    entry_read_after.remove(slot.index());
                }
            }
            if fully_overwritten(&l, &later) {
                need_full = true;
                continue;
            }
            if l.size != u64::MAX && l.base != Base::Unknown {
                if later.len() == 48 {
                    need_full = true;
                } else {
                    later.push(l);
                }
            }
        }
    }
    let mut merged = if may_half { merge_half_stores(f) } else { false };
    merged |= remove_checked_store_backs(f);
    if may_storeback {
        merged |= remove_store_backs(f, cx, !merged);
    }
    if merged {
        written_slots.clear();
        exit_slots.clear();
        need_full = f.layout.iter().any(|&b| may_need_full_dse(f, b, &mut written_slots));
    }
    if !need_full {
        if written_slots.is_empty() && exit_slots.is_empty() {
            return merged;
        }
        // Only writes to globally unread, non-escaping slots (or private slots at exits) could be dead.
        if let Some(alias) = AliasInfo::try_shared(f, !merged) {
            let multi_priv = f.layout.len() >= 2
                && f.slots.len() <= 512
                && written_slots.iter().any(|s| alias.is_private(Base::Slot(StackSlot::new(s))));
            if !multi_priv {
                let exit_hit = !exit_slots.is_empty()
                    && exit_slots.iter().any(|s| alias.is_private(Base::Slot(StackSlot::new(s))))
                    && may_have_dead_exit_write(f, cx, |s| alias.is_private(Base::Slot(s)), |v| alias.private_slot_of(f, v));
                if !exit_hit {
                    if written_slots.iter().all(|s| alias.escaped.contains(s)) {
                        return merged;
                    }
                    let read = read_slots(f, &alias.slot_of);
                    if written_slots.iter().all(|s| alias.escaped.contains(s) || read.contains(s)) {
                        return merged;
                    }
                }
            }
        } else {
            // Fallback slot walk without shared alias info: uncaptured slots are
            // private; at exits assume any slot may be private and trust `slot_of`.
            let (escaped, captured, slot_of) = AliasInfo::slots_captured(f, cx);
            let multi_priv = f.layout.len() >= 2
                && f.slots.len() <= 512
                && written_slots.iter().any(|s| !captured.contains(s));
            if !multi_priv {
                let exit_hit = !exit_slots.is_empty()
                    && may_have_dead_exit_write(f, cx, |_| true, |v| match slot_of.get(f.resolve(v).index()) {
                        Some(&s) if s.is_valid() => Ok(Some(s)),
                        _ => Ok(None),
                    });
                if !exit_hit {
                    if written_slots.iter().all(|s| escaped.contains(s)) {
                        return merged;
                    }
                    let read = read_slots(f, &slot_of);
                    if written_slots.iter().all(|s| escaped.contains(s) || read.contains(s)) {
                        return merged;
                    }
                }
            }
        }
    }
    dse(f, cx, !merged, need_full) | merged
}

/// Below an equality check on a loaded integer, removes redundant same-constant
/// `notrap` non-volatile stores along single-entry paths (bounded traversal)
/// when no intervening operation can clobber the location (e.g. rewriting an
/// already checked enum tag when updating its payload). Never removes trapping
/// or volatile stores.
fn remove_checked_store_backs(f: &mut Function) -> bool {
    let mut facts = Vec::new();
    for &b in &f.layout {
        let Some(term) = f.terminator(b) else { continue };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { continue };
        if then_dest.block == else_dest.block {
            continue;
        }
        let Some(&InstData::Icmp { cc, args: [a, c] }) = f.value_inst_data(f.resolve(cond)) else { continue };
        let dest = match cc {
            IntCC::Eq => then_dest.block,
            IntCC::Ne => else_dest.block,
            _ => continue,
        };
        let (v, k) = if let Some(k) = iconst_of(f, c) {
            (f.resolve(a), k)
        } else if let Some(k) = iconst_of(f, a) {
            (f.resolve(c), k)
        } else {
            continue;
        };
        let Some(li) = f.value_inst(v) else { continue };
        let InstData::Load { ty, flags, addr, offset } = *f.inst(li) else { continue };
        if !ty.is_int() || ty != k.0 || flags.contains(MemFlags::VOLATILE) {
            continue;
        }
        let l = loc(f, addr, i64::from(offset), ty.bytes() as u64);
        if l.base == Base::Unknown || !f.block_insts(b).contains(&li) {
            continue;
        }
        facts.push((b, li, dest, l, k));
    }
    if facts.is_empty() {
        return false;
    }
    let mut pred = vec![0u32; f.blocks.len()];
    for &b in &f.layout {
        if let Some(t) = f.terminator(b) {
            f.for_each_dest(t, |d| pred[d.block.index()] += 1);
        }
    }
    let Some(&entry) = f.layout.first() else { return false };
    let mut dead = rustc_hash::FxHashSet::default();
    for (b, li, dest, l, k) in facts {
        if pred[dest.index()] != 1 || dest == entry {
            continue;
        }
        // Verify the load's own block did not overwrite the location before the branch.
        let preserves = |i: Inst| match *f.inst(i) {
            InstData::Store { flags, addr, offset, value } => {
                let w = loc(f, addr, i64::from(offset), f.value_type(value).bytes() as u64);
                !flags.contains(MemFlags::VOLATILE) && w.base == l.base && !w.overlaps(&l, f.ptr_32)
            }
            ref d => !d.writes_memory() && !d.is_sync_barrier(),
        };
        let Some(pos) = f.block_insts(b).iter().position(|&i| i == li) else { continue };
        if !f.block_insts(b)[pos + 1..].iter().copied().all(preserves) {
            continue;
        }
        let mut work = SmallVec::<[Block; 8]>::new();
        work.push(dest);
        let mut blocks = 0usize;
        let mut budget = 128usize;
        while let Some(blk) = work.pop() {
            blocks += 1;
            if blocks > 12 || budget == 0 {
                break;
            }
            let insts = f.block_insts(blk);
            budget = budget.saturating_sub(insts.len());
            let mut valid = true;
            for &i in insts {
                if let InstData::Store { flags, addr, offset, value } = *f.inst(i)
                    && !flags.contains(MemFlags::VOLATILE)
                    && flags.contains(MemFlags::NOTRAP)
                    && iconst_of(f, value) == Some(k)
                    && loc(f, addr, i64::from(offset), k.0.bytes() as u64) == l
                {
                    dead.insert(i);
                    continue;
                }
                if !preserves(i) {
                    valid = false;
                    break;
                }
            }
            if valid && let Some(t) = f.terminator(blk) {
                f.for_each_dest(t, |d| {
                    if pred[d.block.index()] == 1 && d.block != entry && d.block != b {
                        work.push(d.block);
                    }
                });
            }
        }
    }
    if dead.is_empty() {
        return false;
    }
    for &b in &f.layout {
        f.blocks[b.index()].insts.retain(|i| !dead.contains(i));
    }
    true
}

/// Eliminates `x = load p+k; ...; store x, p+k` (optionally through `nonnull`)
/// across a short single-pred chain when nothing in between may write `p+k`.
/// Concurrent writes to `p+k` would already race with the load.
///
/// Handles struct updates that reload unchanged fields and store them back.
fn remove_store_backs(f: &mut Function, cx: &PassCtx, untouched: bool) -> bool {
    let origin = |f: &Function, value: Value, addr: Value, offset: i32| -> Option<(Inst, Loc)> {
        let v = strip_nonnull(f, value);
        let li = f.value_inst(v)?;
        let InstData::Load { ty, flags, addr: la, offset: lo } = *f.inst(li) else { return None };
        if flags.contains(MemFlags::VOLATILE) || ty != f.value_type(value) {
            return None;
        }
        let l = loc(f, addr, i64::from(offset), ty.bytes() as u64);
        (l.base != Base::Unknown && l == loc(f, la, i64::from(lo), ty.bytes() as u64)).then_some((li, l))
    };
    let candidate = |f: &Function, i: Inst| match *f.inst(i) {
        InstData::Store { flags, value, addr, offset } if !flags.contains(MemFlags::VOLATILE) => origin(f, value, addr, offset),
        _ => None,
    };
    if !f.layout_insts().any(|(_, i)| candidate(f, i).is_some()) {
        return false;
    }
    let ana = crate::util::analyses_rpo(f);
    let alias = AliasInfo::shared_recycled(f, ana.rpo(), cx, untouched);
    drop(ana);
    let mut single_pred: Vec<Option<Block>> = vec![None; f.blocks.len()];
    let mut pred_cnt: Vec<u32> = vec![0; f.blocks.len()];
    let mut inst_block: Vec<Block> = vec![Block::INVALID; f.insts.len()];
    for &blk in &f.layout {
        for &i in f.block_insts(blk) {
            inst_block[i.index()] = blk;
        }
        if let Some(t) = f.terminator(blk) {
            f.for_each_dest(t, |bc| {
                let idx = bc.block.index();
                pred_cnt[idx] += 1;
                if pred_cnt[idx] == 1 {
                    single_pred[idx] = Some(blk);
                } else {
                    single_pred[idx] = None;
                }
            });
        }
    }
    let mut changed = false;
    // Loads whose place still holds what they read.
    let mut intact: rustc_hash::FxHashMap<Inst, Loc> = Default::default();
    let mut wanted: rustc_hash::FxHashSet<Inst> = Default::default();
    let mut chain: SmallVec<[Block; 4]> = SmallVec::new();
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        wanted.clear();
        wanted.extend(f.block_insts(b).iter().filter_map(|&i| candidate(f, i).map(|(load, _)| load)));
        if wanted.is_empty() {
            continue;
        }
        chain.clear();
        chain.push(b);
        let mut cur = b;
        for _ in 0..4 {
            let Some(p) = single_pred[cur.index()] else { break };
            if chain.contains(&p) {
                break;
            }
            chain.push(p);
            cur = p;
        }
        let earliest = (0..chain.len()).rev().find(|&k| {
            let blk = chain[k];
            wanted.iter().any(|&li| inst_block[li.index()] == blk)
        });
        let Some(earliest) = earliest else { continue };
        intact.clear();
        let mut dead: rustc_hash::FxHashSet<Inst> = Default::default();
        let mut budget = 1usize << 20;
        for &blk in chain[..=earliest].iter().rev() {
            let is_target = blk == b;
            for &i in f.block_insts(blk) {
                let written = match *f.inst(i) {
                    InstData::Load { ty, addr, offset, .. } => {
                        if wanted.contains(&i) {
                            intact.insert(i, loc(f, addr, i64::from(offset), ty.bytes() as u64));
                        }
                        continue;
                    }
                    InstData::Store { value, addr, offset, .. } => {
                        if is_target && candidate(f, i).is_some_and(|(load, _)| intact.contains_key(&load)) {
                            dead.insert(i);
                            continue;
                        }
                        Some(loc(f, addr, i64::from(offset), f.value_type(value).bytes() as u64))
                    }
                    InstData::MemOp { args: [dst, _, len], .. } => Some(loc(f, dst, 0, memop_size(f, len))),
                    InstData::Call { .. } | InstData::CallIndirect { .. } => {
                        if cx.attrs.is_some() {
                            intact.retain(|_, l| !alias.call_may_write(f, cx, i, l));
                        } else {
                            intact.retain(|_, l| alias.is_local(l.base));
                        }
                        continue;
                    }
                    ref d if d.writes_memory() || d.is_sync_barrier() => None,
                    _ => continue,
                };
                match written {
                    Some(w) if budget >= intact.len() => {
                        budget -= intact.len();
                        intact.retain(|_, l| !alias.may_alias_at(blk, i, l, &w));
                    }
                    _ => intact.clear(),
                }
            }
        }
        if !dead.is_empty() {
            f.blocks[b.index()].insts.retain(|i| !dead.contains(i));
            changed = true;
        }
    }
    changed
}

fn memop_size(f: &Function, len: Value) -> u64 {
    iconst_of(f, len).map_or(u64::MAX, |(_, k)| k as u64)
}

/// Whether `later` writes together cover every byte of `l` (kept separate so
/// reads invalidate only overlapping writes).
fn fully_overwritten(l: &Loc, later: &[Loc]) -> bool {
    if later.iter().any(|k| k.covers(l)) {
        return true;
    }
    if l.base == Base::Unknown || !(2..=MAX_PARTIAL).contains(&l.size) || later.len() < 2 {
        return false;
    }
    // The byte ranges of `l` that each write covers, from its start.
    let mut parts: SmallVec<[(u64, u64); 16]> = SmallVec::new();
    for k in later {
        if k.base != l.base || k.size == u64::MAX {
            continue;
        }
        let start = i128::from(k.off) - i128::from(l.off);
        let end = (start + i128::from(k.size)).min(i128::from(l.size));
        let start = start.max(0);
        if start < end {
            parts.push((start as u64, end as u64));
        }
    }
    if parts.len() < 2 {
        return false;
    }
    parts.sort_unstable();
    let mut reached = 0;
    for (start, end) in parts {
        if start > reached {
            return false;
        }
        reached = reached.max(end);
    }
    reached == l.size
}

/// The largest store or memset that several writes may overwrite together.
const MAX_PARTIAL: u64 = 1024;

/// Returns true if `block` may need full DSE; otherwise records written slots.
fn may_need_full_dse(f: &Function, block: Block, written_slots: &mut BitSet) -> bool {
    // Ignoring intervening reads and unwind edges only adds possible overwrites.
    let mut later: SmallVec<[Loc; 16]> = SmallVec::new();
    let insts = f.block_insts(block);
    let exits = matches!(insts.last().map(|&i| f.inst(i)), Some(InstData::Return { .. } | InstData::Trap { .. }));
    for &i in insts.iter().rev() {
        let l = match *f.inst(i) {
            InstData::Store { flags, addr, value, offset } if !flags.contains(MemFlags::VOLATILE) => {
                loc(f, addr, i64::from(offset), f.value_type(value).bytes() as u64)
            }
            InstData::MemOp { args: [dst, _, len], .. } => {
                loc(f, dst, 0, memop_size(f, len))
            }
            _ => continue,
        };
        if let Base::Slot(slot) = l.base {
            if exits {
                return true;
            }
            written_slots.insert(slot.index());
        }
        if fully_overwritten(&l, &later) {
            return true;
        }
        if l.size != u64::MAX && l.base != Base::Unknown {
            // Bound this preliminary search. The full scan accounts for reads.
            if later.len() == later.inline_size() {
                return true;
            }
            later.push(l);
        }
    }
    false
}

/// True if `vec` equals `target` or differs only by `InsertLane`s outside
/// 64-bit half `unchanged_half` (`0` = `[0,8)`, `1` = `[8,16)`).
fn insert_chain_preserves_half(f: &Function, mut vec: Value, target: Value, unchanged_half: u8) -> bool {
    let (h0, h1) = if unchanged_half == 0 { (0u32, 8u32) } else { (8u32, 16u32) };
    for _ in 0..16 {
        if vec == target {
            return true;
        }
        let Some(&InstData::InsertLane { shape, lane, args: [base, _] }) = f.value_inst_data(vec) else {
            return false;
        };
        if shape.bits() != 128 {
            return false;
        }
        let w = shape.lane_bits() / 8;
        let b0 = u32::from(lane) * w;
        let b1 = b0 + w;
        if b0 < h1 && h0 < b1 {
            return false;
        }
        vec = f.resolve(base);
    }
    vec == target
}

/// Merges `store lane0(v0), p; store lane1(v1), p+8` (64-bit lanes) into `store v, p`
/// when `v0 == v1` or one derives from the other via `InsertLane`s leaving the other
/// half unchanged, with no intervening memory operations.
fn merge_half_stores(f: &mut Function) -> bool {
    if !f.insts.iter().any(|i| matches!(i, InstData::ExtractLane { lane: 0, shape, .. } if shape.bits() == 128 && shape.lane_bits() == 64)) {
        return false;
    }
    let half = |f: &Function, v: Value| match f.value_inst_data(f.resolve(v)) {
        Some(&InstData::ExtractLane { shape, lane, arg }) if shape.bits() == 128 && shape.lane_bits() == 64 => Some((f.resolve(arg), lane)),
        _ => None,
    };
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        // (position, vector, address, offset, flags) of a store of lane 0.
        let mut first: Option<(usize, Value, Value, i32, MemFlags)> = None;
        let mut dead: SmallVec<[usize; 2]> = SmallVec::new();
        for k in 0..f.block_insts(b).len() {
            let i = f.block_insts(b)[k];
            let d = *f.inst(i);
            if let InstData::Store { flags, value, addr, offset } = d
                && !flags.contains(MemFlags::VOLATILE)
                && let Some((v, lane)) = half(f, value)
            {
                let addr = f.resolve(addr);
                if lane == 1
                    && let Some((k0, v0, a0, o0, fl0)) = first
                    && a0 == addr
                    && o0.checked_add(8) == Some(offset)
                    && let Some(merged) = if insert_chain_preserves_half(f, v0, v, 1) {
                        Some(v0)
                    } else if insert_chain_preserves_half(f, v, v0, 0) {
                        Some(v)
                    } else {
                        None
                    }
                {
                    let flags = MemFlags(flags.0 & fl0.0).without(MemFlags::ALIGNED).without(MemFlags::ALIGN16);
                    f.insts[i.index()] = InstData::Store { flags, value: merged, addr, offset: o0 };
                    dead.push(k0);
                    first = None;
                    continue;
                }
                first = (lane == 0).then_some((k, v, addr, offset, flags));
                continue;
            }
            if d.reads_memory() || d.writes_memory() || d.is_call() || !d.is_pure() {
                first = None;
            }
        }
        if !dead.is_empty() {
            let mut k = 0;
            f.blocks[b.index()].insts.retain(|_| {
                k += 1;
                !dead.contains(&(k - 1))
            });
            changed = true;
        }
    }
    changed
}

/// `untouched`: the pass has not changed the function so far.
/// `need_intra`: the pre-scan found a potential intra-block overwrite (or cap).
fn dse(f: &mut Function, cx: &PassCtx, untouched: bool, need_intra: bool) -> bool {
    let ana = crate::util::analyses_rpo(f);
    let alias = AliasInfo::shared_recycled(f, ana.rpo(), cx, untouched);
    let nslots = f.slots.len();
    let local_slot = |l: &Loc| match l.base {
        Base::Slot(s) if !alias.escaped.contains(s.index()) => Some(s),
        _ => None,
    };
    // Slots only this function's accesses and the calls they are passed to
    // can reach (a call that gets the address counts as a read below).
    let private_slot = |l: &Loc| match l.base {
        Base::Slot(s) if alias.is_private(l.base) => Some(s),
        _ => None,
    };
    let read = read_slots(f, &alias.slot_of);

    // Cross-block backward liveness on flat bitset words for private slots:
    // a write is dead if every path overwrites, ends lifetime, or exits before reading.
    // Precompute per-block (gen, kill) transfer functions once so the fixpoint
    // runs purely on flat bitset words without re-walking instructions.
    // When `!need_intra`, also track blocks that can contain a dead write to skip clean ones.
    let words = nslots.div_ceil(64);
    let do_liveness = nslots > 0 && nslots <= 512 && f.layout.len() >= 2
        && (0..nslots).any(|si| alias.is_private(Base::Slot(StackSlot::new(si))));
    let nb = f.blocks.len();
    let mut must_visit = BitSet::new(nb);
    let mut needs_live_out_w: Vec<u64> = Vec::new();
    let live_out_words: Vec<u64> = if do_liveness {
        let cfg = &ana.cfg;
        let rpo = ana.rpo();
        let total = nb * words;
        let mut gen_w = vec![0u64; total];
        let mut kill_w = vec![0u64; total];
        if !need_intra {
            needs_live_out_w = vec![0u64; total];
        }
        let last_mask = if nslots % 64 == 0 { u64::MAX } else { (1u64 << (nslots % 64)) - 1 };

        let mark_gen_slot = |slot: Result<Option<StackSlot>, ()>, g: &mut [u64], k: &mut [u64]| match slot {
            Ok(Some(s)) => {
                let idx = s.index();
                let (w, bit) = (idx / 64, 1u64 << (idx % 64));
                g[w] |= bit;
                k[w] &= !bit;
            }
            Ok(None) => {}
            Err(()) => {
                for (wi, (gw, kw)) in g.iter_mut().zip(k.iter_mut()).enumerate() {
                    *gw = if wi + 1 == words { last_mask } else { u64::MAX };
                    *kw = 0;
                }
            }
        };
        let mark_gen_read = |l: &Loc, g: &mut [u64], k: &mut [u64]| {
            let slot = match l.base {
                Base::Slot(s) => Ok(Some(s)),
                Base::Unknown => Err(()),
                Base::Val(v) => alias.private_slot_of(f, v),
                _ => Ok(None),
            };
            mark_gen_slot(slot, g, k);
        };
        let mark_kill_slot = |idx: usize, g: &mut [u64], k: &mut [u64]| {
            let (w, bit) = (idx / 64, 1u64 << (idx % 64));
            g[w] &= !bit;
            k[w] |= bit;
        };

        for &b in rpo {
            let bi = b.index();
            let base = bi * words;
            let g = &mut gen_w[base..base + words];
            let k = &mut kill_w[base..base + words];
            let nl = if !need_intra { Some(&mut needs_live_out_w[base..base + words]) } else { None };
            let mut nl = nl;
            for &i in f.block_insts(b).iter().rev() {
                match *f.inst(i) {
                    InstData::Lifetime { kind: LifetimeKind::End | LifetimeKind::Start, slot } => {
                        if alias.is_private(Base::Slot(slot)) {
                            mark_kill_slot(slot.index(), g, k);
                        }
                    }
                    InstData::Store { flags, value, addr, offset } if !flags.contains(MemFlags::VOLATILE) => {
                        let l = loc(f, addr, offset as i64, f.value_type(value).bytes() as u64);
                        if let Some(nl_s) = nl.as_deref_mut() {
                            if local_slot(&l).is_some_and(|s| !read.contains(s.index())) {
                                must_visit.insert(bi);
                            }
                            if let Some(s) = private_slot(&l) {
                                let idx = s.index();
                                let (w, bit) = (idx / 64, 1u64 << (idx % 64));
                                if k[w] & bit != 0 {
                                    must_visit.insert(bi);
                                } else if g[w] & bit == 0 {
                                    nl_s[w] |= bit;
                                }
                            }
                        }
                        if let Some(s) = private_slot(&l)
                            && l.off == 0
                            && l.size >= f.slots[s.index()].size as u64
                        {
                            mark_kill_slot(s.index(), g, k);
                        }
                    }
                    InstData::MemOp { kind, args: [dst, src, len] } => {
                        let size = memop_size(f, len);
                        let ld = loc(f, dst, 0, size);
                        if let Some(nl_s) = nl.as_deref_mut() {
                            if local_slot(&ld).is_some_and(|s| !read.contains(s.index())) {
                                must_visit.insert(bi);
                            }
                            if let Some(s) = private_slot(&ld) {
                                let idx = s.index();
                                let (w, bit) = (idx / 64, 1u64 << (idx % 64));
                                if k[w] & bit != 0 {
                                    must_visit.insert(bi);
                                } else if g[w] & bit == 0 {
                                    nl_s[w] |= bit;
                                }
                            }
                        }
                        if let Some(s) = private_slot(&ld)
                            && ld.off == 0
                            && size != u64::MAX
                            && size >= f.slots[s.index()].size as u64
                        {
                            mark_kill_slot(s.index(), g, k);
                        }
                        if kind != MemOpKind::Set {
                            let ls = loc(f, src, 0, size);
                            mark_gen_read(&ls, g, k);
                        }
                    }
                    InstData::Load { ty, addr, offset, .. } => {
                        let l = loc(f, addr, offset as i64, ty.bytes() as u64);
                        mark_gen_read(&l, g, k);
                    }
                    InstData::AtomicLoad { addr, ty, .. }
                    | InstData::AtomicRmw { addr, ty, .. }
                    | InstData::AtomicCas { addr, ty, .. } => {
                        let l = loc(f, addr, 0, ty.bytes() as u64);
                        mark_gen_read(&l, g, k);
                    }
                    InstData::Call { .. } | InstData::CallIndirect { .. } => {
                        f.for_each_arg(i, |a| {
                            mark_gen_slot(alias.private_slot_of(f, a), g, k);
                        });
                    }
                    _ => {}
                }
            }
        }

        let mut live_in = vec![0u64; total];
        let mut live_out = vec![0u64; total];
        let mut converged = false;
        if words == 1 {
            for _ in 0..64 {
                let mut fp_changed = false;
                for &b in rpo.iter().rev() {
                    let bi = b.index();
                    let mut out = 0u64;
                    for &succ in cfg.succs(b) {
                        out |= live_in[succ.index()];
                    }
                    live_out[bi] = out;
                    let new_in = (out & !kill_w[bi]) | gen_w[bi];
                    if new_in != live_in[bi] {
                        live_in[bi] = new_in;
                        fp_changed = true;
                    }
                }
                if !fp_changed {
                    converged = true;
                    break;
                }
            }
        } else {
            for _ in 0..64 {
                let mut fp_changed = false;
                for &b in rpo.iter().rev() {
                    let base = b.index() * words;
                    let succs = cfg.succs(b);
                    for w in 0..words {
                        let mut out = 0u64;
                        for &succ in succs {
                            out |= live_in[succ.index() * words + w];
                        }
                        live_out[base + w] = out;
                        let new_in = (out & !kill_w[base + w]) | gen_w[base + w];
                        if new_in != live_in[base + w] {
                            live_in[base + w] = new_in;
                            fp_changed = true;
                        }
                    }
                }
                if !fp_changed {
                    converged = true;
                    break;
                }
            }
        }
        if converged { live_out } else { Vec::new() }
    } else {
        Vec::new()
    };
    let do_liveness = !live_out_words.is_empty();
    let skip_clean_blocks = !need_intra && do_liveness && ana.rpo().len() == f.layout.len();
    drop(ana);

    let mut changed = false;
    let mut killed: SmallVec<[Loc; MAX_KILLED]> = SmallVec::new();
    let mut read_after = BitSet::new(nslots);
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        if skip_clean_blocks && !must_visit.contains(b.index()) {
            let base = b.index() * words;
            let has_dead_priv = (0..words).any(|w| (needs_live_out_w[base + w] & !live_out_words[base + w]) != 0);
            if !has_dead_priv {
                continue;
            }
        }
        killed.clear();
        let insts = f.block_insts(b);
        let exit_dead = matches!(insts.last().map(|&i| f.inst(i)), Some(InstData::Return { .. } | InstData::Trap { .. }));
        let has_liveness = do_liveness || exit_dead;
        read_after.clear();
        if do_liveness {
            let base = b.index() * words;
            for wi in 0..words {
                let mut bits = live_out_words[base + wi];
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    read_after.insert(wi * 64 + tz);
                    bits &= bits - 1;
                }
            }
        }
        let mut dead: SmallVec<[Inst; 4]> = SmallVec::new();
        let invoking = f.invoking_call(b);
        for &i in insts.iter().rev() {
            if Some(i) == invoking {
                // Unwind leaves here: the landing pad observes stores before the call.
                killed.clear();
            }
            match *f.inst(i) {
                InstData::Lifetime { kind: LifetimeKind::End | LifetimeKind::Start, slot } => {
                    if alias.is_private(Base::Slot(slot)) {
                        read_after.remove(slot.index());
                    }
                }
                InstData::Store { flags, value, addr, offset } => {
                    let l = loc(f, addr, offset as i64, f.value_type(value).bytes() as u64);
                    if flags.contains(MemFlags::VOLATILE) {
                        continue;
                    }
                    let never_read = local_slot(&l).is_some_and(|s| !read.contains(s.index()));
                    let dead_after = has_liveness && private_slot(&l).is_some_and(|s| !read_after.contains(s.index()));
                    if never_read || dead_after || fully_overwritten(&l, &killed) {
                        dead.push(i);
                    } else {
                        if let Some(s) = private_slot(&l)
                            && l.off == 0
                            && l.size >= f.slots[s.index()].size as u64
                        {
                            read_after.remove(s.index());
                        }
                        if l.base != Base::Unknown && killed.len() < MAX_KILLED {
                            killed.push(l);
                        }
                    }
                }
                InstData::Load { ty, addr, offset, .. } => {
                    let l = loc(f, addr, offset as i64, ty.bytes() as u64);
                    killed.retain(|k| !alias.may_alias_at(b, i, k, &l));
                    mark_read(f, &alias, &l, &mut read_after, nslots);
                }
                InstData::MemOp { kind, args: [dst, src, len] } => {
                    // Backward scan: the write (dst) happens after the read (src).
                    let size = memop_size(f, len);
                    let ld = loc(f, dst, 0, size);
                    let never_read = local_slot(&ld).is_some_and(|s| !read.contains(s.index()));
                    let dead_after = has_liveness && private_slot(&ld).is_some_and(|s| !read_after.contains(s.index()));
                    if never_read || dead_after || fully_overwritten(&ld, &killed) {
                        dead.push(i);
                    } else {
                        if let Some(s) = private_slot(&ld)
                            && ld.off == 0
                            && size != u64::MAX
                            && size >= f.slots[s.index()].size as u64
                        {
                            read_after.remove(s.index());
                        }
                        if size != u64::MAX && ld.base != Base::Unknown && killed.len() < MAX_KILLED {
                            killed.push(ld);
                        }
                    }
                    if kind != MemOpKind::Set {
                        let ls = loc(f, src, 0, size);
                        killed.retain(|k| !alias.may_alias_at(b, i, k, &ls));
                        mark_read(f, &alias, &ls, &mut read_after, nslots);
                    }
                }
                InstData::AtomicLoad { addr, ty, .. } => {
                    let l = loc(f, addr, 0, ty.bytes() as u64);
                    mark_read(f, &alias, &l, &mut read_after, nslots);
                    // Even a non-escaping slot can be read atomically. A
                    // later overwrite cannot kill the value this load sees.
                    killed.retain(|k| alias.is_local(k.base) && !alias.may_alias_at(b, i, k, &l));
                }
                InstData::AtomicRmw { addr, ty, .. } | InstData::AtomicCas { addr, ty, .. } => {
                    let l = loc(f, addr, 0, ty.bytes() as u64);
                    mark_read(f, &alias, &l, &mut read_after, nslots);
                    killed.retain(|k| alias.is_local(k.base) && !alias.may_alias_at(b, i, k, &l));
                }
                InstData::Call { .. } | InstData::CallIndirect { .. } if cx.attrs.is_some() => {
                    // Keep overwrites the call cannot read; an unwinding call exposes
                    // non-local memory to callers' landing pads.
                    let unwinds = cx.call_may_unwind(f, i);
                    killed.retain(|k| !alias.call_may_read(f, cx, i, k) && (!unwinds || alias.is_local(k.base)));
                    f.for_each_arg(i, |a| {
                        mark_slot(alias.private_slot_of(f, a), &mut read_after, nslots);
                    });
                }
                InstData::Call { .. } | InstData::CallIndirect { .. } => {
                    killed.retain(|k| alias.is_local(k.base));
                    f.for_each_arg(i, |a| {
                        mark_slot(alias.private_slot_of(f, a), &mut read_after, nslots);
                    });
                }
                InstData::Fence { .. } | InstData::AtomicStore { .. } => {
                    killed.retain(|k| alias.is_local(k.base));
                }
                _ => {}
            }
        }
        if !dead.is_empty() {
            f.blocks[b.index()].insts.retain(|i| !dead.contains(i));
            changed = true;
        }
    }
    changed
}

/// Conservative check for dead private-slot writes before a block exit
/// (may over-approximate private slots and under-approximate reads, never false negative).
fn may_have_dead_exit_write(
    f: &Function,
    cx: &PassCtx,
    private: impl Fn(StackSlot) -> bool,
    slot_read: impl Fn(Value) -> Result<Option<StackSlot>, ()>,
) -> bool {
    let nslots = f.slots.len();
    let mut read_after = BitSet::new(nslots);
    let mark = |l: &Loc, read_after: &mut BitSet| {
        let slot = match l.base {
            Base::Slot(s) => Ok(Some(s)),
            Base::Unknown => Err(()),
            Base::Val(v) => slot_read(v),
            _ => Ok(None),
        };
        mark_slot(slot, read_after, nslots);
    };
    let dead = |l: &Loc, read_after: &BitSet| matches!(l.base, Base::Slot(s) if private(s) && !read_after.contains(s.index()));
    for &b in &f.layout {
        let insts = f.block_insts(b);
        if !matches!(insts.last().map(|&i| f.inst(i)), Some(InstData::Return { .. } | InstData::Trap { .. })) {
            continue;
        }
        read_after.clear();
        for &i in insts.iter().rev() {
            match *f.inst(i) {
                InstData::Store { flags, value, addr, offset } => {
                    if flags.contains(MemFlags::VOLATILE) {
                        continue;
                    }
                    if dead(&loc(f, addr, offset as i64, f.value_type(value).bytes() as u64), &read_after) {
                        return true;
                    }
                }
                InstData::Load { ty, addr, offset, .. } => mark(&loc(f, addr, offset as i64, ty.bytes() as u64), &mut read_after),
                InstData::MemOp { kind, args: [dst, src, len] } => {
                    let size = memop_size(f, len);
                    if dead(&loc(f, dst, 0, size), &read_after) {
                        return true;
                    }
                    if kind != MemOpKind::Set {
                        mark(&loc(f, src, 0, size), &mut read_after);
                    }
                }
                InstData::AtomicLoad { addr, ty, .. } | InstData::AtomicRmw { addr, ty, .. } | InstData::AtomicCas { addr, ty, .. } => {
                    mark(&loc(f, addr, 0, ty.bytes() as u64), &mut read_after);
                }
                InstData::Call { .. } | InstData::CallIndirect { .. } if cx.attrs.is_some() => {
                    f.for_each_arg(i, |a| mark_slot(slot_read(a), &mut read_after, nslots));
                }
                _ => {}
            }
        }
    }
    false
}

/// Max later writes tracked per block (fits 32 x 16-byte stores = 512-byte memset).
const MAX_KILLED: usize = 32;

/// Slots read anywhere, including through deeply derived addresses.
fn read_slots(f: &Function, slots: &[StackSlot]) -> BitSet {
    let mut read = BitSet::new(f.slots.len());
    if f.slots.is_empty() {
        return read;
    }
    let resolved = crate::util::pipe_operands_resolved(f);
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            let a = match *f.inst(i) {
                InstData::Load { addr, .. }
                | InstData::AtomicLoad { addr, .. }
                | InstData::AtomicRmw { addr, .. }
                | InstData::AtomicCas { addr, .. } => addr,
                InstData::MemOp { kind, args: [_, src, _] } if kind != MemOpKind::Set => src,
                _ => continue,
            };
            let v = if resolved { a } else { f.resolve(a) };
            let s = slots.get(v.index()).copied().unwrap_or(StackSlot::INVALID);
            if s.is_valid() {
                read.insert(s.index());
            }
        }
    }
    read
}

fn mark_read(f: &Function, alias: &AliasInfo, l: &Loc, read_after: &mut BitSet, nslots: usize) {
    let slot = match l.base {
        Base::Slot(s) => Ok(Some(s)),
        Base::Unknown => Err(()),
        Base::Val(v) => alias.private_slot_of(f, v),
        _ => Ok(None),
    };
    mark_slot(slot, read_after, nslots);
}

fn mark_slot(slot: Result<Option<StackSlot>, ()>, read_after: &mut BitSet, nslots: usize) {
    match slot {
        Ok(Some(s)) => {
            read_after.insert(s.index());
        }
        Ok(None) => {}
        // Could read any slot.
        Err(()) => (0..nslots).for_each(|i| {
            read_after.insert(i);
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::OptLevel;
    use crate::test_util::{body, interp_check, opt, parse, run_pass_fn};
    use forge_interp::Val;
    use forge_ir::verify::{verify_function, verify_module};

    const PEEK: &str = "func @peek(i64) -> i64 local {\nblock0(p: i64):\n  v = load.i64 p\n  return v\n}\n";

    fn count_stores(f: &Function) -> usize {
        f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Store { .. })).count()
    }

    fn count_memops(f: &Function) -> usize {
        f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::MemOp { .. })).count()
    }

    fn store_shapes(f: &Function) -> Vec<(Type, i32)> {
        f.layout_insts()
            .filter_map(|(_, i)| match *f.inst(i) {
                InstData::Store { value, offset, .. } => Some((f.value_type(value), offset)),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn slot_store_is_dead_only_if_later_writes_cover_all_unread_bytes() {
        for (hi, mid, flags, esc, expected) in [
            (4, "", "", "", 2),
            (5, "", "", "", 3),
            (4, "v5 = load.i32 volatile v2+4", "", "", 3),
            (4, "", "volatile", "", 3),
            (4, "", "", "call @escape(v2)", 2),
            (4, "call @escape(v2)", "", "", 3),
        ] {
            let src = format!(
                r#"
decl @escape(i64) import
func @f(i32, i32) -> i64 export {{
  ss0 = slot 16 align 8
block0(v0: i32, v1: i32):
  v2 = stack_addr ss0
  {esc}
  v3 = iconst.i64 0x123456789abcdef
  store {flags} v3, v2
  store v0, v2
  {mid}
  store v1, v2+{hi}
  jump block1
block1:
  v4 = load.i64 v2
  return v4
}}"#
            );
            let (_, m, changed) = run_pass_fn(&src, "f", "dse", OptLevel::O3);
            assert_eq!(count_stores(body(&m, "f")), expected, "{src}");
            assert_eq!(changed, expected == 2, "{src}");
        }
    }

    #[test]
    fn memset_through_an_argument_dies_under_stores_that_cover_it() {
        for ([a, b, c, d], between, dead) in [
            ([0, 16, 32, 48], "", true),
            ([48, 0, 32, 16], "", true),
            ([0, 16, 24, 48], "", false),
            ([0, 16, 32, 48], "v9 = load.i32 v0+20", false),
            ([0, 16, 32, 48], "v9 = load.i32 v1", false),
            ([0, 16, 32, 48], "call @escape(v1)", false),
        ] {
            let src = format!(
                r#"
decl @escape(i64) import
func @f(i64, i64, v128) export {{
block0(v0: i64, v1: i64, v2: v128):
  v3 = iconst.i8 0
  v4 = iconst.i64 64
  memset v0, v3, v4
  {between}
  store v2, v0+{a}
  store v2, v0+{b}
  store v2, v0+{c}
  store v2, v0+{d}
  return
}}"#
            );
            let (_, m, _) = run_pass_fn(&src, "f", "dse", OptLevel::O3);
            assert_eq!(count_memops(body(&m, "f")) == 0, dead, "{src}");
        }
    }

    #[test]
    fn removes_store_back_across_single_pred_chain() {
        for (clobber, expected, want_changed) in [("", 0, true), ("store cond, q+8", 2, false)] {
            let src = format!(
                r#"
func @f(i64, i64, i64) -> i64 export {{
block0(p: i64, q: i64, cond: i64):
  v = load.i64 p+8
  {clobber}
  brif cond, block1, block2
block1:
  store v, p+8
  return v
block2:
  z = iconst.i64 0
  return z
}}"#
            );
            let (_, m, changed) = run_pass_fn(&src, "f", "dse", OptLevel::O3);
            let f = body(&m, "f");
            assert_eq!(changed, want_changed, "{f}");
            assert_eq!(count_stores(f), expected, "{f}");
        }
    }

    #[test]
    fn cross_block_dse_eliminates_dead_slot_copy_and_preserves_live_path() {
        for (b1, want_copies) in [
            ("memcpy p1, p0, n\n  v = load.i64 p1\n  lifetime_end ss0", 2),
            ("memcpy p0, src, n\n  v = load.i64 p0", 1),
        ] {
            let src = format!(
                r#"
func @f(i64, i64) -> i64 export {{
  ss0 = slot 32 align 8
  ss1 = slot 32 align 8
block0(src: i64, cond: i64):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  n = iconst.i64 32
  memcpy p0, src, n
  brif cond, block1, block2
block1:
  {b1}
  return v
block2:
  lifetime_end ss0
  z = iconst.i64 0
  return z
}}"#
            );
            let (_, m, changed) = run_pass_fn(&src, "f", "dse", OptLevel::O3);
            let f = body(&m, "f");
            if want_copies == 1 {
                assert!(changed, "{f}");
            }
            assert_eq!(count_memops(f), want_copies, "{f}");
        }
    }

    #[test]
    fn merge_half_stores_through_disjoint_insertlane_chain() {
        let cases = [
            // Low-half (lanes 0,1) and high-half (lanes 2,3) disjoint chains merge.
            ("u1 = insertlane.i32x4 base, a, 1\n  u2 = insertlane.i32x4 u1, b, 0\n  h0 = extractlane.i64x2 u2, 0\n  store notrap aligned h0, p+32\n  h1 = extractlane.i64x2 base, 1\n  store notrap aligned h1, p+40", true),
            ("u1 = insertlane.i32x4 base, a, 2\n  u2 = insertlane.i32x4 u1, b, 3\n  h0 = extractlane.i64x2 base, 0\n  store notrap aligned h0, p+32\n  h1 = extractlane.i64x2 u2, 1\n  store notrap aligned h1, p+40", true),
            // Overlapping lane 2 in untouched half or divergent chains must not merge.
            ("u1 = insertlane.i32x4 base, a, 2\n  u2 = insertlane.i32x4 u1, b, 0\n  h0 = extractlane.i64x2 u2, 0\n  store notrap aligned h0, p+32\n  h1 = extractlane.i64x2 base, 1\n  store notrap aligned h1, p+40", false),
            ("u0 = insertlane.i32x4 base, a, 0\n  u1 = insertlane.i32x4 base, b, 2\n  h0 = extractlane.i64x2 u0, 0\n  store notrap aligned h0, p+32\n  h1 = extractlane.i64x2 u1, 1\n  store notrap aligned h1, p+40", false),
        ];
        for (ops, merged) in cases {
            let src = format!(
                "func @f(i64, i32, i32) export {{\nblock0(p: i64, a: i32, b: i32):\n  base = load.v128 notrap p+32\n  {ops}\n  return\n}}"
            );
            let (_, m, changed) = run_pass_fn(&src, "f", "dse", OptLevel::O3);
            let f = body(&m, "f");
            assert_eq!(changed, merged, "{f}");
            let want = if merged { vec![(Type::V128, 32)] } else { vec![(Type::I64, 32), (Type::I64, 40)] };
            assert_eq!(store_shapes(f), want, "{f}");
        }

        // Full O3: instcombine simplifies extractlane(u2, 1) -> extractlane(base, 1),
        // and dse still merges both stores into one v128 store with matching semantics.
        let src_e2e = r#"
func @writeback(i64, i32, i32) export {
block0(p: i64, lo: i32, hi: i32):
  base = load.v128 notrap p+32
  u1 = insertlane.i32x4 base, hi, 1
  u2 = insertlane.i32x4 u1, lo, 0
  h0 = extractlane.i64x2 u2, 0
  store notrap aligned h0, p+32
  h1 = extractlane.i64x2 u2, 1
  store notrap aligned h1, p+40
  return
}
func @harness(i32, i32) -> i64 export {
  ss0 = slot 48 align 16
block0(lo: i32, hi: i32):
  p = stack_addr ss0
  init = vconst 0x1122334455667788, 0x99aabbccddeeff01
  store notrap init, p+32
  call @writeback(p, lo, hi)
  a = load.i64 notrap p+32
  b = load.i64 notrap p+40
  r = bxor a, b
  return r
}"#;
        let orig = parse(src_e2e);
        let opt_m = opt(src_e2e, OptLevel::O3);
        assert_eq!(store_shapes(body(&opt_m, "writeback")), vec![(Type::V128, 32)]);
        interp_check(&orig, &opt_m, "harness", &[vec![Val::i32(0x1234_5678), Val::i32(0x9abc_def0u32 as i32)]]);
    }

    #[test]
    fn prefilter_skips_live_rmw_and_entry_slot_uses_while_keeping_dead_eliminations() {
        for (name, src, want_stores) in [
            ("rmw", "func @rmw(i64, i64, i64) -> i64 export {\nblock0(p: i64, a: i64, b: i64):\n  store a, p\n  v = load.i64 p\n  store b, p\n  return v\n}", 2),
            ("call_between", "decl @use_ptr(i64) import\nfunc @call_between(i64, i64, i64) export {\nblock0(p: i64, a: i64, b: i64):\n  store a, p\n  call @use_ptr(p)\n  store b, p\n  return\n}", 2),
            ("entry_call", "decl @consume(i64) import\nfunc @entry_call(i64) export {\n  ss0 = slot 16 align 8\nblock0(x: i64):\n  p = stack_addr ss0\n  store x, p\n  call @consume(p)\n  return\n}", 1),
        ] {
            let (_, m, changed) = run_pass_fn(src, name, "dse", OptLevel::O1);
            assert!(!changed, "{name}");
            assert_eq!(count_stores(body(&m, name)), want_stores, "{name}");
        }

        // Trailing store to an entry-block slot after a nocapture call must still die.
        let mut m = parse(&format!(
            "{PEEK}func @dead_after_call(i64, i64) -> i64 export {{\n  ss0 = slot 16 align 8\nblock0(x: i64, y: i64):\n  p = stack_addr ss0\n  store x, p\n  r = call @peek(p)\n  store y, p\n  return r\n}}"
        ));
        let table = crate::fnattr::solve_module(&m.bodies, &m.decls).unwrap();
        let id = m.decls.func_by_name("dead_after_call").unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O2, attrs: Some(crate::fnattr::AttrView { table: &table, hidden: None }) };
        assert!(run(m.bodies[id.index()].as_mut().unwrap(), &cx));
        verify_module(&m).unwrap();
        assert_eq!(count_stores(body(&m, "dead_after_call")), 1);
    }

    #[test]
    fn fallback_eliminates_cross_block_store_to_slot_passed_to_nocapture_callee() {
        let mut m = parse(&format!(
            "{PEEK}func @f(i64, i64, i64, i64, i64) -> i64 export {{\n  ss0 = slot 8 align 8\nblock0(d: i64, x: i64, y: i64, z: i64, c: i64):\n  p = stack_addr ss0\n  store x, p\n  r = call @peek(p)\n  n = iconst.i64 8\n  memcpy d, p, n\n  brif c, block1, block2\nblock1:\n  store y, p\n  jump block3\nblock2:\n  jump block3\nblock3:\n  store z, p\n  v = load.i64 p\n  s = iadd v, r\n  return s\n}}"
        ));
        let table = crate::fnattr::solve_module(&m.bodies, &m.decls).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O2, attrs: Some(crate::fnattr::AttrView { table: &table, hidden: None }) };
        let f = m.bodies[id.index()].as_mut().unwrap();
        crate::alias::share(true);
        assert!(!crate::memcpyopt::run(f, &cx));
        assert!(AliasInfo::try_shared(f, true).is_none(), "memcpyopt must return before computing alias facts");
        let changed = run(f, &cx);
        crate::alias::share(false);
        assert!(changed, "dse must remove the dead store in block1:\n{f}");
        verify_module(&m).unwrap();
        let f = body(&m, "f");
        assert!(!f.block_insts(f.layout[1]).iter().any(|&i| matches!(f.inst(i), InstData::Store { .. })), "{f}");
        assert_eq!(count_stores(f), 2, "{f}");
    }

    #[test]
    fn checked_storeback_removes_redundant_integer_tag_only_on_proven_edge() {
        for (cmp, same, instr, middle, other_pred, flags, expected) in [
            ("eq", true, "", "", false, "notrap", 0),
            ("ne", true, "", "", false, "notrap", 0),
            ("eq", true, "store v3, v0+8", "", false, "notrap", 1),
            ("eq", true, "", "store v3, v0", false, "notrap", 2),
            ("eq", true, "store v3, v1", "", false, "notrap", 2),
            ("eq", true, "call @clobber(v0)", "", false, "notrap", 1),
            ("eq", true, "", "", true, "notrap", 1),
            ("eq", false, "", "", false, "notrap", 1),
            ("eq", true, "", "", false, "volatile notrap", 1),
            ("eq", true, "", "", false, "", 1),
        ] {
            let edges = if cmp == "eq" { "block1, block3" } else { "block3, block1" };
            let second = if other_pred { "block1" } else { "block4" };
            let (val, flag) = (if same { "v2" } else { "v3" }, if flags.is_empty() { String::new() } else { format!(" {flags}") });
            let src = format!(
                r#"
decl @clobber(i64) import
func @f(i64, i64) export {{
block0(v0: i64, v1: i64):
  v2 = iconst.i64 2
  v3 = iconst.i64 3
  v4 = load.i64 v0
  {middle}
  v5 = icmp {cmp} v4, v2
  brif v5, {edges}
block1:
  {instr}
  jump block2
block2:
  store{flag} {val}, v0
  return
block3:
  jump {second}
block4:
  return
}}"#
            );
            let mut m = parse(&src);
            let f = m.bodies.iter_mut().flatten().next().unwrap();
            remove_checked_store_backs(f);
            verify_function(f, Some(&m.decls)).unwrap();
            assert_eq!(count_stores(f), expected, "{src}\n{f}");
        }
    }
}
