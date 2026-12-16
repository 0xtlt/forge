//! Hoist the moves of an edge block into the conditional branch before it.
//!
//! The lowering gives every conditional edge that passes block arguments a
//! block of its own; after register allocation it holds the moves of those
//! arguments and a jump. When the registers those moves write are dead on
//! every other way out of the branching block, the moves can run before the
//! branch, which then goes straight to the jump's target:
//!
//! ```text
//!         cmp x0, x1                 mov x2, x3
//!         b.eq E                     cmp x0, x1
//!         ...                =>      b.eq J
//!     E:  mov x2, x3                 ...
//!         b J
//! ```
//!
//! The branch then saves the `b` and, when `E` has no other predecessor,
//! `E` is gone (it becomes a lone jump that `compute_forwarding` skips).
//!
//! Soundness (each checked below):
//! - the registers written are dead (post-allocation liveness of physical
//!   registers, over every successor: both sides, jump tables, landing
//!   pads) on the branch's other side, and not read by the branch itself;
//! - only register copies of one bank, integer constants and stack
//!   addresses move, which leave the flags and memory alone and need no
//!   scratch register (a copy cycle broken through the scratch register,
//!   spills and reloads stay where they are). A constant only passed on goes
//!   straight into its destinations, as in `const_arg_forward`;
//! - when the moves go before the compare that feeds the branch (to keep
//!   the compare and branch together), that compare (and an ALU operation
//!   fused with it) neither reads nor writes what the moves touch.
//!
//! Any set `FORGE_NO_EDGE_COPY_HOIST` value, including empty or `0`,
//! turns it off; leave the variable unset to keep hoisting enabled.

use forge_codegen::{Edit, Loc, OperandKind, PReg, RegClass};

use super::{NONE, alu_compare_at, copyable_test, is_compare};
use crate::inst::*;
use crate::lower::LowerCtx;
use crate::regs::*;

/// At most this many moves go into the branching block (they run on both
/// of its sides).
pub(super) const MAX_MOVES: usize = 4;

/// `FORGE_NO_EDGE_COPY_HOIST`: any set value, including empty or `0`,
/// keeps edge blocks' moves; only an unset variable enables hoisting.
pub(super) fn enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("FORGE_NO_EDGE_COPY_HOIST").is_none())
}

#[inline]
pub(super) fn bit(p: PReg) -> u64 {
    if p.0 < 64 { 1 << p.0 } else { 0 }
}

/// Registers an instruction reads and writes (calls: also what they
/// clobber). A raw instruction may read registers its operands do not
/// name: it reads them all.
#[inline]
pub(super) fn uses_defs(mi: &MInst, infos: &[CallInfo]) -> (u64, u64) {
    let (mut uses, mut defs) = (0u64, 0u64);
    if matches!(mi, MInst::Raw { .. }) {
        uses = !0;
    }
    mi.visit_operands_ref(infos, |r, k| {
        if k == OperandKind::Use {
            uses |= bit(r.to_preg());
        } else {
            defs |= bit(r.to_preg());
        }
    });
    if let Some(c) = mi.clobbers(infos) {
        defs |= c.0[0];
    }
    (uses, defs)
}

fn edit_uses_defs(e: &Edit) -> (u64, u64) {
    let u = e.from.read_reg().map_or(0, bit);
    let d = if let Loc::Reg(b) = e.to { bit(b) } else { 0 };
    (u, d)
}

/// Successors (block ids) of a block's last instruction; `None` when it is
/// not a known terminator (then everything counts as live after it).
pub(super) fn succs(mi: &MInst, jt: &[u32], out: &mut Vec<u32>) -> Option<()> {
    out.clear();
    match *mi {
        MInst::Jump { target } => out.push(target),
        MInst::Invoke { normal, pad, .. } => out.extend([normal, pad]),
        MInst::CondBr { taken, not_taken, .. } => out.extend([taken, not_taken]),
        MInst::CmpBr3 { eq, lt, gt } => out.extend([eq, lt, gt]),
        MInst::JumpTable { start, len, .. } => out.extend_from_slice(&jt[start as usize..(start + len) as usize]),
        MInst::Ret { .. } | MInst::TailCall { .. } | MInst::TailCallInd { .. } | MInst::Trap { .. } => {}
        _ => return None,
    }
    Some(())
}

#[derive(Default)]
struct LiveInScratch {
    gen_: Vec<u64>,
    kill: Vec<u64>,
    out_all: Vec<bool>,
    succ_start: Vec<u32>,
    succ_data: Vec<u32>,
    pad_of: Vec<u32>,
    normal_only: Vec<(u64, u64)>,
    tmp: Vec<u32>,
}

thread_local! {
    static LIVE_IN_SCRATCH: std::cell::RefCell<LiveInScratch> = std::cell::RefCell::new(LiveInScratch::default());
}

/// Physical registers live into each block (by index in `mblocks`), after
/// allocation: instructions and the allocator's edits. The landing pad of
/// an `invoke` is reached from its call: the edits between the call and
/// the `invoke` (and the `invoke`) only run on the normal edge.
pub(super) fn live_in(lc: &LowerCtx, edits: &[Edit], index_of: &[u32]) -> Vec<u64> {
    let nb = lc.mblocks.len();
    let mut sc = LIVE_IN_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    sc.gen_.clear();
    sc.gen_.resize(nb, 0);
    sc.kill.clear();
    sc.kill.resize(nb, 0);
    sc.out_all.clear();
    sc.out_all.resize(nb, false);
    sc.succ_start.clear();
    sc.succ_start.reserve(nb + 1);
    sc.succ_data.clear();
    sc.pad_of.clear();
    sc.normal_only.clear();
    let mut has_invoke = false;
    let mut has_back = false;
    let to_index = |t: u32| index_of.get(t as usize).copied().filter(|&x| x != NONE);
    let mut edit_cursor = 0usize;
    for (li, mb) in lc.mblocks.iter().enumerate() {
        sc.succ_start.push(sc.succ_data.len() as u32);
        let (mut g, mut k) = (0u64, 0u64);
        let invoke = mb.end > mb.start && matches!(lc.insts[mb.end as usize - 1], MInst::Invoke { .. });
        if invoke && !has_invoke {
            has_invoke = true;
            sc.pad_of.resize(nb, NONE);
            sc.normal_only.resize(nb, (0, 0));
        }
        let mut ek = if edit_cursor > 0 && edits[edit_cursor - 1].gap >= mb.end {
            edits.partition_point(|e| e.gap < mb.end)
        } else {
            while edit_cursor < edits.len() && edits[edit_cursor].gap < mb.end {
                edit_cursor += 1;
            }
            edit_cursor
        };
        for i in (mb.start..mb.end).rev() {
            let (u, d) = uses_defs(&lc.insts[i as usize], &lc.call_infos);
            g = (g & !d) | u;
            k |= d;
            while ek > 0 && edits[ek - 1].gap == i {
                ek -= 1;
                let (u, d) = edit_uses_defs(&edits[ek]);
                g = (g & !d) | u;
                k |= d;
            }
            if invoke && i + 1 == mb.end {
                sc.normal_only[li] = (g, k);
                (g, k) = (0, 0);
            }
        }
        (sc.gen_[li], sc.kill[li]) = (g, k);
        if mb.end == mb.start || succs(&lc.insts[mb.end as usize - 1], &lc.jt_targets, &mut sc.tmp).is_none() {
            sc.out_all[li] = true;
        } else if let MInst::Invoke { normal, pad, .. } = lc.insts[mb.end as usize - 1] {
            if let Some(ni) = to_index(normal) {
                has_back |= ni as usize <= li;
                sc.succ_data.push(ni);
            }
            let pi = to_index(pad).unwrap_or(NONE);
            if pi != NONE {
                has_back |= pi as usize <= li;
            }
            sc.pad_of[li] = pi;
        } else {
            for &t in &sc.tmp {
                if let Some(si) = to_index(t) {
                    has_back |= si as usize <= li;
                    sc.succ_data.push(si);
                }
            }
        }
    }
    sc.succ_start.push(sc.succ_data.len() as u32);
    let mut live = sc.gen_.clone();
    loop {
        let mut changed = false;
        for li in (0..nb).rev() {
            let mut out = if sc.out_all[li] {
                !0
            } else {
                let s0 = sc.succ_start[li] as usize;
                let s1 = sc.succ_start[li + 1] as usize;
                let mut acc = 0u64;
                for &s in &sc.succ_data[s0..s1] {
                    acc |= live[s as usize];
                }
                acc
            };
            if has_invoke {
                // After the call: the normal edge's own edits, or the pad.
                let (g, k) = sc.normal_only[li];
                out = g | (out & !k);
                let pi = sc.pad_of[li];
                if pi != NONE {
                    out |= live[pi as usize];
                }
            }
            let v = sc.gen_[li] | (out & !sc.kill[li]);
            if v != live[li] {
                live[li] = v;
                changed = true;
            }
        }
        if !changed || !has_back {
            break;
        }
    }
    if [sc.gen_.capacity(), sc.kill.capacity(), sc.out_all.capacity(), sc.succ_start.capacity(),
        sc.succ_data.capacity(), sc.pad_of.capacity(), sc.normal_only.capacity(), sc.tmp.capacity()]
        .into_iter().all(|cap| cap <= 1 << 16)
    {
        let _ = LIVE_IN_SCRATCH.try_with(|s| *s.borrow_mut() = sc);
    }
    live
}

/// An edge block whose moves can run elsewhere: its jump's target (raw id),
/// the moves in order, the registers they write and read.
pub(super) struct EdgeMoves {
    pub(super) target: u32,
    pub(super) moves: smallvec::SmallVec<[Edit; MAX_MOVES]>,
    pub(super) writes: u64,
    pub(super) reads: u64,
    /// The first and last edit of the block (`edits[first..last]`).
    pub(super) edits: (usize, usize),
    /// Constants only passed on whose register was left alone: set after
    /// all when the target reads it (see [`EdgeMoves::finish`]).
    left: smallvec::SmallVec<[(PReg, u32); 4]>,
}

impl EdgeMoves {
    pub(super) fn empty() -> EdgeMoves {
        EdgeMoves { target: 0, moves: smallvec::SmallVec::new(), writes: 0, reads: 0, edits: (0, 0), left: smallvec::SmallVec::new() }
    }

    /// Sets the registers of `left` that are live into the target.
    pub(super) fn finish(mut self, live_target: u64) -> Option<EdgeMoves> {
        for (r, v) in std::mem::take(&mut self.left) {
            if live_target & bit(r) != 0 {
                if self.moves.len() == MAX_MOVES {
                    return None;
                }
                self.moves.push(Edit { gap: 0, from: Loc::Remat(v), to: Loc::Reg(r), class: RegClass::Int });
                self.writes |= bit(r);
            }
        }
        Some(self)
    }
}

/// The constants of the function: the definition of each rematerializable
/// vreg, whether it is only a block argument of its block, and the vreg
/// each constant instruction defines.
pub(super) struct Consts<'a> {
    pub(super) remat_def: &'a [u32],
    arg_only: &'a [bool],
    vreg_of: Vec<u32>,
    /// The offset of each stack slot from `sp`: a stack address moves when
    /// it is one or two `add`/`sub` of `sp` (or `fp`), with no scratch
    /// register (`add_imm` needs x16 from 16 MB on).
    slot_off: &'a [u64],
}

impl<'a> Consts<'a> {
    pub(super) fn new(remat_def: &'a [u32], arg_only: &'a [bool], slot_off: &'a [u64]) -> Consts<'a> {
        Consts { remat_def, arg_only, vreg_of: Vec::new(), slot_off }
    }

    /// An integer constant, or a stack address, that moves as is.
    fn movable(&self, mi: Option<&MInst>) -> bool {
        match mi {
            Some(MInst::LoadConst { .. }) => true,
            Some(&MInst::StackAddr { slot, off, .. }) => self
                .slot_off
                .get(slot as usize)
                .and_then(|&s| i64::try_from(s).ok()?.checked_add(off))
                .is_some_and(|o| o.unsigned_abs() < 1 << 24),
            _ => false,
        }
    }

    /// The vreg of what instruction `i` defines, when it moves.
    fn remat_at(&mut self, lc: &LowerCtx, i: u32) -> Option<u32> {
        if self.vreg_of.is_empty() {
            self.vreg_of.resize(lc.insts.len(), NONE);
            for (v, &d) in self.remat_def.iter().enumerate() {
                if let Some(x) = self.vreg_of.get_mut(d as usize) {
                    *x = v as u32;
                }
            }
        }
        let v = *self.vreg_of.get(i as usize)?;
        (v != NONE && self.movable(lc.insts.get(i as usize))).then_some(v)
    }

    fn is_movable(&self, lc: &LowerCtx, v: u32) -> bool {
        self.remat_def.get(v as usize).is_some_and(|&d| d != NONE && self.movable(lc.insts.get(d as usize)))
    }
}

/// Fast pre-check that rejects normal basic blocks ending in `Jump` before
/// touching `edits` or `Consts`: an edge block can only hold moves, constants,
/// stack addresses, and its trailing `Jump`.
#[inline]
pub(super) fn is_candidate_edge_block(lc: &LowerCtx, li: usize) -> bool {
    if li == 0 {
        return false;
    }
    let mb = &lc.mblocks[li];
    if mb.end <= mb.start {
        return false;
    }
    let last = mb.end as usize - 1;
    if !matches!(lc.insts[last], MInst::Jump { .. }) {
        return false;
    }
    for inst in &lc.insts[mb.start as usize..last] {
        if !matches!(
            inst,
            MInst::Mov { .. }
                | MInst::FMov { .. }
                | MInst::VMov { .. }
                | MInst::LoadConst { .. }
                | MInst::StackAddr { .. }
        ) {
            return false;
        }
    }
    true
}

pub(super) fn edge_moves(lc: &LowerCtx, edits: &[Edit], consts: &mut Consts, forward: &[u32], li: usize) -> Option<EdgeMoves> {
    if !is_candidate_edge_block(lc, li) {
        return None;
    }
    let mb = &lc.mblocks[li];
    let MInst::Jump { target } = lc.insts[mb.end as usize - 1] else { return None };
    if forward[target as usize] == mb.id {
        return None;
    }
    let first = edits.partition_point(|e| e.gap < mb.start);
    let last = first + edits[first..].partition_point(|e| e.gap < mb.end);
    let same_bank = |a: PReg, b: PReg| is_ra_preg(a) && is_ra_preg(b) && is_fpr(a) == is_fpr(b);
    let mut em = EdgeMoves { target, moves: smallvec::SmallVec::new(), writes: 0, reads: 0, edits: (first, last), left: smallvec::SmallVec::new() };
    // Registers holding a constant that is only passed on (see
    // `const_arg_forward`): its readers materialize it themselves, and the
    // register itself is left alone. (register, vreg)
    let mut pending: smallvec::SmallVec<[(PReg, u32); 4]> = smallvec::SmallVec::new();
    let push = |em: &mut EdgeMoves, pending: &mut smallvec::SmallVec<[(PReg, u32); 4]>, consts: &Consts, mut e: Edit| -> Option<()> {
        if let Loc::Reg(a) = e.from
            && let Some(&(_, v)) = pending.iter().find(|p| p.0 == a)
        {
            e.from = Loc::Remat(v);
            e.class = RegClass::Int;
        }
        match (e.from, e.to) {
            (Loc::Reg(a), Loc::Reg(b)) if same_bank(a, b) => em.reads |= bit(a),
            // An integer constant (`movz`/`movn`/`orr`, or a literal load)
            // or a stack address.
            (Loc::Remat(v), Loc::Reg(b)) if is_ra_preg(b) && !is_fpr(b) && consts.is_movable(lc, v) => {}
            // Spills, reloads, the scratch register of a copy cycle.
            _ => return None,
        }
        if let Loc::Reg(b) = e.to {
            em.writes |= bit(b);
            pending.retain(|p| p.0 != b);
        }
        (em.moves.len() < MAX_MOVES).then(|| em.moves.push(e))
    };
    let mut k = first;
    for i in mb.start..mb.end {
        while k < last && edits[k].gap == i {
            push(&mut em, &mut pending, consts, edits[k])?;
            k += 1;
        }
        let (rd, rn, class) = match lc.insts[i as usize] {
            MInst::Mov { rd, rm } => (rd, rm, RegClass::Int),
            MInst::FMov { rd, rn } => (rd, rn, RegClass::Float),
            MInst::VMov { rd, rn } => (rd, rn, RegClass::Vector),
            MInst::LoadConst { rd, .. } | MInst::StackAddr { rd, .. } => {
                let v = consts.remat_at(lc, i)?;
                let r = rd.to_preg();
                if consts.arg_only.get(v as usize).copied().unwrap_or(false) {
                    pending.retain(|p| p.0 != r);
                    pending.push((r, v));
                } else {
                    push(&mut em, &mut pending, consts, Edit { gap: 0, from: Loc::Remat(v), to: Loc::Reg(r), class: RegClass::Int })?;
                }
                continue;
            }
            MInst::Jump { .. } if i + 1 == mb.end => break,
            _ => return None,
        };
        if rd != rn {
            push(&mut em, &mut pending, consts, Edit { gap: 0, from: Loc::Reg(rn.to_preg()), to: Loc::Reg(rd.to_preg()), class })?;
        }
    }
    em.left = pending;
    (!em.moves.is_empty() || !em.left.is_empty()).then_some(em)
}

/// Blocks that `hoist` left with no predecessor forward to their jump's
/// target, so that they are not emitted.
pub(super) fn drop_blocks(forward: &mut [u32], dropped: &[(u32, u32)]) {
    for &(e, target) in dropped {
        let to = forward[target as usize];
        for f in forward.iter_mut() {
            if *f == e {
                *f = to;
            }
        }
    }
}

/// A hoist decided: the branching block, which side of its branch, the gap
/// the moves go in.
struct Site {
    p: usize,
    taken: bool,
    gap: u32,
}

/// Moves the moves of edge blocks into the conditional branches before
/// them (see the module comment). `forward` is the branch forwarding of
/// `compute_forwarding`. Edge blocks no branch goes to any more are added
/// to `dropped` with their jump's target (see [`drop_blocks`]). Returns the
/// number of branches redirected.
#[cfg(test)]
pub(super) fn hoist(
    lc: &mut LowerCtx,
    forward: &[u32],
    edits: &mut Vec<Edit>,
    remat_def: &[u32],
    arg_only: &[bool],
    slot_off: &[u64],
    dropped: &mut Vec<(u32, u32)>,
) -> u32 {
    let mut live_cache = None;
    hoist_with_live(lc, forward, edits, remat_def, arg_only, slot_off, dropped, &mut live_cache)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn hoist_with_live(
    lc: &mut LowerCtx,
    forward: &[u32],
    edits: &mut Vec<Edit>,
    remat_def: &[u32],
    arg_only: &[bool],
    slot_off: &[u64],
    dropped: &mut Vec<(u32, u32)>,
    live_cache: &mut Option<Vec<u64>>,
) -> u32 {
    let nb = lc.mblocks.len();
    if nb < 2 {
        return 0;
    }
    let n = lc.num_mblock_ids as usize;
    let mut index_of = vec![NONE; n];
    for (li, mb) in lc.mblocks.iter().enumerate() {
        index_of[mb.id as usize] = li as u32;
    }
    let mut consts = Consts::new(remat_def, arg_only, slot_off);
    let emitted = |li: usize| forward[lc.mblocks[li].id as usize] == lc.mblocks[li].id;
    let cold = |li: usize| lc.cold_ids.get(lc.mblocks[li].id as usize).copied().unwrap_or(false);
    // Candidate edges: (P, taken side?, E) with E's moves stored compactly in `moves_pool`.
    const NO_MOVES: u32 = NONE - 1;
    let mut cands: Vec<(usize, bool, usize)> = Vec::new();
    let mut moves_idx: Vec<u32> = Vec::new();
    let mut moves_pool: Vec<Option<EdgeMoves>> = Vec::new();
    for p in 0..nb {
        let mb = &lc.mblocks[p];
        if !emitted(p) || mb.end <= mb.start {
            continue;
        }
        let MInst::CondBr { taken, not_taken, .. } = lc.insts[mb.end as usize - 1] else { continue };
        let p_cold = cold(p);
        for (side, t, other) in [(true, taken, not_taken), (false, not_taken, taken)] {
            let e = index_of.get(forward[t as usize] as usize).copied().unwrap_or(NONE);
            if e == NONE || e as usize == p {
                continue;
            }
            let e = e as usize;
            if (!p_cold && cold(e)) || forward[other as usize] == lc.mblocks[e].id {
                continue;
            }
            if moves_idx.get(e).copied().unwrap_or(NONE) == NO_MOVES {
                continue;
            }
            let slot = if moves_idx.is_empty() {
                if !is_candidate_edge_block(lc, e) {
                    continue;
                }
                moves_idx.resize(nb, NONE);
                NONE
            } else {
                moves_idx[e]
            };
            let idx = if slot == NONE {
                if !is_candidate_edge_block(lc, e) {
                    moves_idx[e] = NO_MOVES;
                    continue;
                }
                match edge_moves(lc, edits, &mut consts, forward, e) {
                    Some(em) => {
                        let k = moves_pool.len() as u32;
                        moves_pool.push(Some(em));
                        moves_idx[e] = k;
                        k
                    }
                    None => {
                        moves_idx[e] = NO_MOVES;
                        continue;
                    }
                }
            } else {
                slot
            };
            if idx != NO_MOVES {
                cands.push((p, side, e));
            }
        }
    }
    if cands.is_empty() {
        return 0;
    }
    // References to each block from the emitted ones (after forwarding):
    // branches, jump tables, landing pads. And the blocks a jump goes to
    // (a test there may be copied into it: see `copied_test`).
    let mut refs = vec![0u32; n];
    let mut jumped_to = vec![false; n];
    let mut tmp = Vec::new();
    for li in 0..nb {
        let mb = &lc.mblocks[li];
        if !emitted(li) || mb.end <= mb.start {
            continue;
        }
        let last = lc.insts[mb.end as usize - 1];
        if let MInst::Jump { target } = last {
            jumped_to[forward[target as usize] as usize] = true;
        }
        if succs(&last, &lc.jt_targets, &mut tmp).is_some() {
            for &t in &tmp {
                refs[forward[t as usize] as usize] += 1;
            }
        }
    }
    let live = live_cache.get_or_insert_with(|| live_in(lc, edits, &index_of));
    for m in moves_pool.iter_mut() {
        if let Some(em) = m {
            let t = index_of.get(forward[em.target as usize] as usize).copied().unwrap_or(NONE);
            let live_t = if t == NONE { !0 } else { live[t as usize] };
            *m = std::mem::replace(em, EdgeMoves::empty()).finish(live_t);
        }
    }
    // The IR block of each machine block (auxiliary blocks belong to the
    // main block before them), for loops.
    let mut owner = vec![NONE; nb];
    let mut at = NONE;
    for (li, mb) in lc.mblocks.iter().enumerate() {
        if let Some(b) = lc.order.get(mb.id as usize) {
            at = b.index() as u32;
        }
        owner[li] = at;
    }
    let loop_of = |li: usize| lc.loop_of.get(owner[li] as usize).copied().unwrap_or(NONE);
    let inside = |li: usize, l: u32| {
        let mut k = loop_of(li);
        while k != NONE && k != l {
            k = lc.loop_parent[k as usize];
        }
        k == l
    };
    let cold = |li: usize| lc.cold_ids.get(lc.mblocks[li].id as usize).copied().unwrap_or(false);
    // Qualifying sites, by edge block.
    let mut sites: Vec<(usize, Site)> = Vec::new();
    let mut busy = vec![false; nb];
    for &(p, side, e) in &cands {
        if busy[p] {
            continue;
        }
        let Some(m) = moves_pool[moves_idx[e] as usize].as_ref() else { continue };
        let mb = &lc.mblocks[p];
        let last = mb.end - 1;
        let MInst::CondBr { taken, not_taken, .. } = lc.insts[last as usize] else { unreachable!() };
        let other = if side { not_taken } else { taken };
        let s = forward[other as usize];
        let j = forward[m.target as usize];
        let (Some(&si), Some(&ji)) = (index_of.get(s as usize), index_of.get(j as usize)) else { continue };
        let (si, ji) = (si as usize, ji as usize);
        if s == lc.mblocks[e].id || s == j || j == mb.id {
            continue;
        }
        // A test that a jump may copy keeps no moves (see `copyable_test`).
        if jumped_to[mb.id as usize] && copyable_test(lc, forward, edits, &index_of, mb.id, &[]).is_some() {
            continue;
        }
        // Moves of a cold edge stay off a hot path, and the moves on the
        // way out of a loop off its back edge.
        if cold(e) && !cold(p) {
            continue;
        }
        let l = loop_of(p);
        if l != NONE && inside(si, l) && !inside(ji, l) {
            continue;
        }
        // 1. What the moves write is dead on the other side.
        if m.writes & live[si] != 0 {
            continue;
        }
        // 2. ...and not read by the branch.
        let (br_uses, _) = uses_defs(&lc.insts[last as usize], &lc.call_infos);
        if m.writes & br_uses != 0 {
            continue;
        }
        // Where the moves go: before the compare that sets the branch's
        // flags (and the operation fused with it), when it is right before
        // the branch and leaves what they touch alone; else right before
        // the branch (they leave the flags alone).
        let gap_free = |g: u32| edits.get(edits.partition_point(|e| e.gap < g)).is_none_or(|e| e.gap != g);
        let apart = |i: u32| {
            let (u, d) = uses_defs(&lc.insts[i as usize], &lc.call_infos);
            m.writes & (u | d) == 0 && m.reads & d == 0
        };
        let mut gap = last;
        if last > mb.start && gap_free(last) && is_compare(&lc.insts[last as usize - 1]) && apart(last - 1) {
            let c = last - 1;
            gap = c;
            if c > mb.start {
                let a = c - 1;
                let from = edits.partition_point(|e| e.gap <= a);
                if alu_compare_at(lc, &edits[from..], a, mb.end).is_some_and(|(at, _, _)| at == c) {
                    gap = if gap_free(c) && apart(a) { a } else { last };
                }
            }
        }
        busy[p] = true;
        sites.push((e, Site { p, taken: side, gap }));
    }
    if sites.is_empty() {
        return 0;
    }
    sites.sort_by_key(|s| (s.0, s.1.p));
    // Per edge block: all its references go (it is dropped), or one does.
    let mut keep: Vec<(usize, &Site)> = Vec::new();
    let mut drop_e: Vec<usize> = Vec::new();
    let mut i = 0;
    while i < sites.len() {
        let e = sites[i].0;
        let mut j = i;
        while j < sites.len() && sites[j].0 == e {
            j += 1;
        }
        let k = (j - i) as u32;
        let nm = moves_pool[moves_idx[e] as usize].as_ref().unwrap().moves.len() as u32;
        let all = refs[lc.mblocks[e].id as usize] == k;
        // Code size: `k` copies of the moves against the block (moves and
        // its jump); a single move may be copied for one branch (one taken
        // branch less) while the block stays for the others.
        if all && k * nm <= nm + 1 {
            keep.extend(sites[i..j].iter().map(|s| (e, &s.1)));
            drop_e.push(e);
        } else if nm == 1 {
            keep.push((e, &sites[i].1));
        }
        i = j;
    }
    if keep.is_empty() {
        return 0;
    }
    // Insertions, by gap.
    let mut ins: Vec<Edit> = Vec::new();
    for &(e, s) in &keep {
        let m = moves_pool[moves_idx[e] as usize].as_ref().unwrap();
        ins.extend(m.moves.iter().map(|&mv| Edit { gap: s.gap, ..mv }));
    }
    // (One site per branching block, so one run of moves per gap.)
    let mut order: Vec<usize> = (0..keep.len()).collect();
    order.sort_by_key(|&k| keep[k].1.gap);
    let mut sorted_ins: Vec<Edit> = Vec::with_capacity(ins.len());
    let mut starts = Vec::with_capacity(keep.len() + 1);
    let mut acc = 0;
    for &(e, _) in &keep {
        starts.push(acc);
        acc += moves_pool[moves_idx[e] as usize].as_ref().unwrap().moves.len();
    }
    for &k in &order {
        let len = moves_pool[moves_idx[keep[k].0] as usize].as_ref().unwrap().moves.len();
        sorted_ins.extend_from_slice(&ins[starts[k]..starts[k] + len]);
    }
    // Edits of dropped blocks go.
    let mut gone: Vec<(usize, usize)> = drop_e.iter().map(|&e| moves_pool[moves_idx[e] as usize].as_ref().unwrap().edits).collect();
    gone.sort_unstable();
    let old = std::mem::take(edits);
    edits.reserve(old.len() + sorted_ins.len());
    let (mut a, mut b, mut g) = (0usize, 0usize, 0usize);
    while a < old.len() || b < sorted_ins.len() {
        while g < gone.len() && gone[g].1 <= a {
            g += 1;
        }
        if g < gone.len() && gone[g].0 <= a && a < gone[g].1 {
            a = gone[g].1;
            continue;
        }
        // Existing edits of a gap run before the hoisted ones.
        if a < old.len() && (b == sorted_ins.len() || old[a].gap <= sorted_ins[b].gap) {
            edits.push(old[a]);
            a += 1;
        } else {
            edits.push(sorted_ins[b]);
            b += 1;
        }
    }
    // Branches go to the jump's target.
    for &(e, s) in &keep {
        let target = moves_pool[moves_idx[e] as usize].as_ref().unwrap().target;
        let last = lc.mblocks[s.p].end as usize - 1;
        if let MInst::CondBr { taken, not_taken, .. } = &mut lc.insts[last] {
            *(if s.taken { taken } else { not_taken }) = target;
        }
    }
    // The blocks left behind go where their jump goes (their instructions
    // stay: a constant's definition is what its moves rematerialize).
    for &e in &drop_e {
        dropped.push((lc.mblocks[e].id, moves_pool[moves_idx[e] as usize].as_ref().unwrap().target));
    }
    keep.len() as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::MBlock;
    use forge_codegen::PRegSet;

    fn build(blocks: &[&[MInst]]) -> LowerCtx {
        let mut lc = LowerCtx::default();
        for (id, insts) in blocks.iter().enumerate() {
            let start = lc.insts.len() as u32;
            lc.insts.extend_from_slice(insts);
            lc.mblocks.push(MBlock { id: id as u32, start, end: lc.insts.len() as u32, ..Default::default() });
        }
        lc.num_mblock_ids = blocks.len() as u32;
        lc.emit_seq = (0..blocks.len() as u32).collect();
        // 0: what `ret` returns; 1: a call.
        lc.call_infos.push(CallInfo { uses: PRegSet::EMPTY.with(x(0)), ..Default::default() });
        lc.call_infos.push(CallInfo { clobbers: caller_saved(false), ..Default::default() });
        lc
    }

    fn mov(d: u8, s: u8) -> MInst {
        MInst::Mov { rd: xr(d), rm: xr(s) }
    }

    fn add(d: u8, n: u8, m: u8) -> MInst {
        MInst::AluRRR { op: AluOp::Add, sz: Size::X, rd: xr(d), rn: xr(n), rm: xr(m) }
    }

    fn cmp(n: u8, m: u8) -> MInst {
        MInst::AluRRR { op: AluOp::Subs, sz: Size::X, rd: zr(), rn: xr(n), rm: xr(m) }
    }

    fn br(taken: u32, not_taken: u32) -> MInst {
        MInst::CondBr { kind: CondBrKind::Cond(Cond::Eq), taken, not_taken }
    }

    fn edit(gap: u32, from: u8, to: u8) -> Edit {
        Edit { gap, from: Loc::Reg(x(from)), to: Loc::Reg(x(to)), class: RegClass::Int }
    }

    const RET: MInst = MInst::Ret { info: 0 };

    fn run(lc: &mut LowerCtx, edits: &mut Vec<Edit>) -> u32 {
        run_dropped(lc, edits).0
    }

    /// Hoists; returns the branches redirected and the blocks dropped.
    fn run_dropped(lc: &mut LowerCtx, edits: &mut Vec<Edit>) -> (u32, Vec<(u32, u32)>) {
        let forward: Vec<u32> = (0..lc.num_mblock_ids).collect();
        let mut dropped = Vec::new();
        let n = hoist(lc, &forward, edits, &[], &[], &[], &mut dropped);
        (n, dropped)
    }

    /// 0: cmp x0, x1; b.eq 3, 1    1: S    2: J (reads x2)    3: E: x2 = x3; b 2
    fn diamond(s: &[MInst], e: &[MInst]) -> LowerCtx {
        build(&[&[cmp(0, 1), br(3, 1)], s, &[add(0, 0, 2), RET], e])
    }

    #[test]
    fn moves_dead_on_the_other_side_go_before_the_compare() {
        let mut lc = diamond(&[add(0, 0, 1), RET], &[mov(2, 3), MInst::Jump { target: 2 }]);
        let mut edits = Vec::new();
        assert_eq!(run_dropped(&mut lc, &mut edits), (1, vec![(3, 2)]));
        assert_eq!(lc.insts[1], br(2, 1));
        // Before the compare (gap 0); the edge block goes to its target.
        assert_eq!(edits, [edit(0, 3, 2)]);
        let mut forward: Vec<u32> = (0..4).collect();
        drop_blocks(&mut forward, &[(3, 2)]);
        assert_eq!(forward, [0, 1, 2, 2]);
    }

    #[test]
    fn allocator_edits_move_and_leave_the_block() {
        let mut lc = diamond(&[add(0, 0, 1), RET], &[MInst::Jump { target: 2 }]);
        // Edge block at index 6 (its jump): x2 = x3, x4 = x5.
        let mut edits = vec![edit(6, 3, 2), edit(6, 5, 4)];
        assert_eq!(run(&mut lc, &mut edits), 1);
        assert_eq!(edits, [edit(0, 3, 2), edit(0, 5, 4)]);
    }

    #[test]
    fn a_register_live_on_the_other_side_stays() {
        // S reads x2.
        let mut lc = diamond(&[add(0, 0, 2), RET], &[mov(2, 3), MInst::Jump { target: 2 }]);
        let before = lc.insts.clone();
        assert_eq!(run(&mut lc, &mut Vec::new()), 0);
        assert_eq!(lc.insts, before);
        // S jumps to a block that reads it (live through S).
        let mut lc = build(&[&[cmp(0, 1), br(3, 1)], &[MInst::Jump { target: 4 }], &[add(0, 0, 2), RET], &[mov(2, 3), MInst::Jump { target: 2 }], &[add(0, 2, 2), RET]]);
        assert_eq!(run(&mut lc, &mut Vec::new()), 0);
        // The other side is the fallthrough (not taken) as well as taken.
        let mut lc = build(&[&[cmp(0, 1), br(1, 3)], &[add(0, 0, 2), RET], &[add(0, 0, 2), RET], &[mov(2, 3), MInst::Jump { target: 2 }]]);
        assert_eq!(run(&mut lc, &mut Vec::new()), 0);
    }

    #[test]
    fn a_register_live_into_a_landing_pad_of_the_other_side_stays() {
        // S calls (invoke): x19 is callee-saved, read by the landing pad 4.
        let call = MInst::CallInd { rn: xr(9), info: 1 };
        let invoke = MInst::Invoke { normal: 5, pad: 4, catch: false, noreturn: false };
        let blocks: [&[MInst]; 6] = [
            &[cmp(0, 1), br(3, 1)],
            &[call, invoke],
            &[add(0, 0, 19), RET],
            &[mov(19, 3), MInst::Jump { target: 2 }],
            &[add(0, 19, 19), RET],
            &[RET],
        ];
        let mut lc = build(&blocks);
        assert_eq!(run(&mut lc, &mut Vec::new()), 0);
        // Without the pad's read, it moves.
        let mut lc = build(&blocks);
        lc.insts[8] = add(0, 0, 0);
        assert_eq!(run(&mut lc, &mut Vec::new()), 1);
    }

    #[test]
    fn the_register_a_branch_tests_stays() {
        let cbz = MInst::CondBr { kind: CondBrKind::Zero(xr(2), Size::X), taken: 3, not_taken: 1 };
        let tbz = MInst::CondBr { kind: CondBrKind::TestBit(xr(2), 3, false), taken: 3, not_taken: 1 };
        for b in [cbz, tbz] {
            let mut lc = build(&[&[b], &[add(0, 0, 1), RET], &[add(0, 0, 2), RET], &[mov(2, 3), MInst::Jump { target: 2 }]]);
            assert_eq!(run(&mut lc, &mut Vec::new()), 0);
        }
        // Another register: it moves (right before the branch).
        let cbz = MInst::CondBr { kind: CondBrKind::Zero(xr(4), Size::X), taken: 3, not_taken: 1 };
        let mut lc = build(&[&[cbz], &[add(0, 0, 1), RET], &[add(0, 0, 2), RET], &[mov(2, 3), MInst::Jump { target: 2 }]]);
        let mut edits = Vec::new();
        assert_eq!(run(&mut lc, &mut edits), 1);
        assert_eq!(edits, [edit(0, 3, 2)]);
    }

    #[test]
    fn a_compare_reading_a_written_register_keeps_the_moves_after_it() {
        // cmp x2, x1: the move into x2 goes between the compare and the
        // branch (it leaves the flags alone).
        let mut lc = build(&[&[cmp(2, 1), br(3, 1)], &[add(0, 0, 1), RET], &[add(0, 0, 2), RET], &[mov(2, 3), MInst::Jump { target: 2 }]]);
        let mut edits = Vec::new();
        assert_eq!(run(&mut lc, &mut edits), 1);
        assert_eq!(edits, [edit(1, 3, 2)]);
    }

    #[test]
    fn a_copy_cycle_through_the_scratch_register_stays() {
        let mut lc = diamond(&[add(0, 0, 1), RET], &[MInst::Jump { target: 2 }]);
        let mut edits = vec![
            Edit { gap: 6, from: Loc::Reg(x(2)), to: Loc::Scratch, class: RegClass::Int },
            edit(6, 3, 2),
            Edit { gap: 6, from: Loc::Scratch, to: Loc::Reg(x(3)), class: RegClass::Int },
        ];
        let before = edits.clone();
        assert_eq!(run(&mut lc, &mut edits), 0);
        assert_eq!(edits, before);
        // Spills and reloads stay too.
        let mut edits = vec![Edit { gap: 6, from: Loc::Stack(0), to: Loc::Reg(x(2)), class: RegClass::Int }];
        assert_eq!(run(&mut lc, &mut edits), 0);
    }

    #[test]
    fn an_edge_block_of_two_branches_stays_for_the_one_that_cannot_move() {
        // 0 and 1 both branch to E (4: x2 = x3; b 3); 1's other side (2)
        // reads x2, 0's other side (5) does not.
        let blocks: [&[MInst]; 6] = [
            &[cmp(0, 1), br(4, 5)],
            &[cmp(0, 3), br(4, 2)],
            &[add(0, 0, 2), RET],
            &[add(0, 0, 2), RET],
            &[mov(2, 3), MInst::Jump { target: 3 }],
            &[add(0, 0, 1), RET],
        ];
        let mut lc = build(&blocks);
        let mut edits = Vec::new();
        // E stays.
        assert_eq!(run_dropped(&mut lc, &mut edits), (1, vec![]));
        assert_eq!(lc.insts[1], br(3, 5));
        assert_eq!(lc.insts[3], br(4, 2));
        assert_eq!(edits, [edit(0, 3, 2)]);
        // Both can: E goes (two moves for a move and a jump).
        let mut lc = build(&blocks);
        lc.insts[4] = add(0, 0, 1);
        let mut edits = Vec::new();
        assert_eq!(run_dropped(&mut lc, &mut edits), (2, vec![(4, 3)]));
        assert_eq!(edits, [edit(0, 3, 2), edit(2, 3, 2)]);
    }

    #[test]
    fn a_constant_passed_on_goes_straight_into_its_destination() {
        // E: x9 = 5; x2 = x9 (an edit); b 2. The constant is only passed
        // on: x2 gets it, x9 is left alone (the other side reads x9).
        let k = MInst::LoadConst { sz: Size::X, rd: xr(9), value: 5 };
        let mut lc = diamond(&[add(0, 0, 9), RET], &[k, MInst::Jump { target: 2 }]);
        let mut edits = vec![edit(7, 9, 2)];
        let forward: Vec<u32> = (0..4).collect();
        let mut dropped = Vec::new();
        assert_eq!(hoist(&mut lc, &forward, &mut edits, &[6], &[true], &[], &mut dropped), 1);
        assert_eq!(edits, [Edit { gap: 0, from: Loc::Remat(0), to: Loc::Reg(x(2)), class: RegClass::Int }]);
        assert_eq!(dropped, [(3, 2)]);
        // The definition stays (rematerialization reads it).
        assert_eq!(lc.insts[6], k);
        // Read elsewhere: x9 itself is set, and the other side reads it.
        let mut lc = diamond(&[add(0, 0, 9), RET], &[k, MInst::Jump { target: 2 }]);
        let mut edits = vec![edit(7, 9, 2)];
        assert_eq!(hoist(&mut lc, &forward, &mut edits, &[6], &[false], &[], &mut Vec::new()), 0);
        // Into a register dead on the other side, it moves; also when it is
        // the register of the parameter (no edit reads it: the target does).
        let k2 = MInst::LoadConst { sz: Size::X, rd: xr(2), value: 5 };
        for only_arg in [false, true] {
            let mut lc = diamond(&[add(0, 0, 1), RET], &[k2, MInst::Jump { target: 2 }]);
            let mut edits = Vec::new();
            assert_eq!(hoist(&mut lc, &forward, &mut edits, &[6], &[only_arg], &[], &mut Vec::new()), 1);
            assert_eq!(edits, [Edit { gap: 0, from: Loc::Remat(0), to: Loc::Reg(x(2)), class: RegClass::Int }]);
        }
    }

    #[test]
    fn a_stack_address_moves_when_it_needs_no_scratch_register() {
        let forward: Vec<u32> = (0..4).collect();
        // A 16-byte frame: slot 0 at 0. From 16 MB on, `add_imm` needs x16.
        for (off, moves) in [(8, true), ((1 << 24) - 1, true), (1 << 24, false), (-(1 << 24), false)] {
            let addr = MInst::StackAddr { rd: xr(2), slot: 0, off };
            let mut lc = diamond(&[add(0, 0, 1), RET], &[addr, MInst::Jump { target: 2 }]);
            let mut edits = Vec::new();
            assert_eq!(hoist(&mut lc, &forward, &mut edits, &[6], &[false], &[0], &mut Vec::new()), u32::from(moves), "{off}");
        }
        // A slot placed beyond: its address does not move either.
        let addr = MInst::StackAddr { rd: xr(2), slot: 0, off: 8 };
        let mut lc = diamond(&[add(0, 0, 1), RET], &[addr, MInst::Jump { target: 2 }]);
        assert_eq!(hoist(&mut lc, &forward, &mut Vec::new(), &[6], &[false], &[1 << 24], &mut Vec::new()), 0);
    }

    #[test]
    fn a_raw_instruction_reads_every_register() {
        // 0: cbnz x1, 3    1: S: raw `add x0, x2, #1` (no operands); ret
        // 2: J    3: E: x2 = x3; b 2
        let cbnz = MInst::CondBr { kind: CondBrKind::NotZero(xr(1), Size::X), taken: 3, not_taken: 1 };
        let raw = MInst::Raw { enc: 0x9100_0440, regs: [xr(0); 4], shifts: [0; 4], n: 0, ndef: 0, tied: 0 };
        let mut lc = build(&[&[cbnz], &[raw, RET], &[add(0, 0, 2), RET], &[mov(2, 3), MInst::Jump { target: 2 }]]);
        let before = lc.insts.clone();
        let mut edits = Vec::new();
        assert_eq!(run(&mut lc, &mut edits), 0);
        assert_eq!((lc.insts, edits), (before, vec![]));
    }

    #[test]
    fn a_normal_edge_edit_leaves_the_landing_pad_s_registers_live() {
        // S calls (invoke); between the call and the invoke, the normal
        // edge's edit x19 = x20; the landing pad 4 reads x19 (callee-saved:
        // the call leaves it alone).
        let call = MInst::CallInd { rn: xr(9), info: 1 };
        let invoke = MInst::Invoke { normal: 5, pad: 4, catch: false, noreturn: false };
        let blocks: [&[MInst]; 6] = [
            &[cmp(0, 1), br(3, 1)],
            &[call, invoke],
            &[add(0, 0, 19), RET],
            &[mov(19, 3), MInst::Jump { target: 2 }],
            &[add(0, 19, 19), RET],
            &[add(0, 0, 19), RET],
        ];
        let mut lc = build(&blocks);
        assert_eq!(run(&mut lc, &mut vec![edit(3, 20, 19)]), 0);
        let index_of: Vec<u32> = (0..6).collect();
        let live = live_in(&build(&blocks), &[edit(3, 20, 19)], &index_of);
        assert!(live[1] & (1 << 19) != 0 && live[1] & (1 << 20) != 0);
        // Without the pad's read, it moves.
        let mut lc = build(&blocks);
        lc.insts[8] = add(0, 0, 0);
        assert_eq!(run(&mut lc, &mut vec![edit(3, 20, 19)]), 1);
    }

    #[test]
    fn liveness_sees_edits_and_loops() {
        // 0: b 1    1: x2 used, loop back via 2    2: x5 = x2 (edit); b 1
        let lc = build(&[&[MInst::Jump { target: 1 }], &[add(0, 0, 5), br(2, 3)], &[MInst::Jump { target: 1 }], &[RET]]);
        let edits = vec![edit(3, 2, 5)];
        let index_of: Vec<u32> = (0..4).collect();
        let live = live_in(&lc, &edits, &index_of);
        let has = |li: usize, r: u8| live[li] & (1 << r) != 0;
        assert!(has(2, 2) && !has(2, 5));
        assert!(has(1, 2) && has(1, 5) && has(0, 2));
        // `ret` reads x0 only.
        assert!(has(3, 0) && !has(3, 2));
    }
}
