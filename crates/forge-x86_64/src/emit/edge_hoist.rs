//! Hoist the moves of an edge block into the conditional branch before it.
//!
//! The lowering gives a conditional edge that passes block arguments (or
//! goes to a block with other predecessors) a block of its own: a lone
//! jump. After register allocation that block holds the allocator's moves
//! for the edge. When the registers those moves write are dead on the
//! branch's other side, the moves can run before the branch, which then
//! goes straight to the jump's target:
//!
//! ```text
//!         cmp rdi, rsi               mov rax, rcx
//!         je E                       cmp rdi, rsi
//!         ...                =>      je J
//!     E:  mov rax, rcx               ...
//!         jmp J
//! ```
//!
//! The edge block is then a lone jump, which `compute_forwarding` skips:
//! one `jmp` less in the code and on the taken path.
//!
//! Soundness (each checked below):
//! - the edge block is entered from that branch only (no other branch,
//!   jump table or landing pad names it), so its moves run nowhere else;
//! - the registers written are dead on the branch's other side:
//!   post-allocation liveness of the allocator's registers, over every
//!   successor (both sides, jump tables, landing pads), from the operands
//!   and clobbers the allocator itself was given, and its edits;
//! - only moves that leave the flags and memory alone and need no scratch
//!   register go: copies between allocator registers, constants and stack
//!   addresses the allocator rematerializes (the emitter picks `mov r, 0`
//!   over `xor r, r` wherever the flags are live), and reloads of spill
//!   slots. Spills and the scratch register of a copy cycle stay;
//! - a spill slot is written by allocator edits only, and none stands
//!   between the new place of a reload and its old one;
//! - the moves go before the instruction that precedes the branch (to keep
//!   a compare and its branch together) only when no allocator edit sits
//!   between the two and that instruction neither reads nor writes what
//!   the moves write, nor writes what they read. Otherwise they go right
//!   before the branch.
//!
//! The moves then also run on the other side, so they stay out of a hot
//! path when the edge is cold, and off a loop's back edge when the edge
//! leaves the loop.
//!
//! The other side, when the branch is its only way in, then drops the moves
//! of its own that the hoisted ones already made (`drop_repeated_moves`).

use forge_codegen::{Edit, Loc, OperandKind, PReg, PRegSet, RegClass, RegEnv};

use super::NONE;
use crate::inst::*;
use crate::lower::LowerCtx;
use crate::regs::*;

/// At most this many moves go into the branching block (they run on both
/// of its sides).
const MAX_MOVES: usize = 4;

/// The allocator's registers (see [`is_ra_preg`]), as a bit set.
#[inline]
fn bit(p: PReg) -> u64 {
    if is_ra_preg(p) { 1 << p.0 } else { 0 }
}

/// Every allocator register: an operand the allocation left virtual reads
/// them all.
const ALL: u64 = !0;

/// Registers an instruction reads and writes (calls: also what they
/// clobber).
fn uses_defs(mi: MInst, infos: &[CallInfo]) -> (u64, u64) {
    let (mut uses, mut defs) = (0u64, 0u64);
    let mut mi = mi;
    mi.visit_operands(infos, &mut |r, k| {
        if r.is_virtual() {
            uses = ALL;
        } else if k == OperandKind::Use {
            uses |= bit(r.to_preg());
        } else {
            defs |= bit(r.to_preg());
        }
    });
    if let Some(c) = mi.clobbers(infos) {
        for p in c.iter() {
            defs |= bit(p);
        }
    }
    (uses, defs)
}

/// Successors (block ids) of a block's last instruction; `None` when it is
/// not a known terminator (then everything counts as live after it).
fn succs(mi: &MInst, jt: &[u32], out: &mut Vec<u32>) -> Option<()> {
    out.clear();
    match *mi {
        MInst::Jump { target } => out.push(target),
        MInst::Invoke { normal, pad, .. } => out.extend([normal, pad]),
        MInst::CondBr { taken, not_taken, .. } => out.extend([taken, not_taken]),
        MInst::CmpBr3 { eq, lt, gt } => out.extend([eq, lt, gt]),
        MInst::JumpTable { start, len, .. } => out.extend_from_slice(&jt[start as usize..(start + len) as usize]),
        MInst::Ret { .. } | MInst::TailCall { .. } | MInst::TailCallInd { .. } | MInst::TailCallIndMem { .. } | MInst::Trap { .. } => {}
        _ => return None,
    }
    Some(())
}

/// Allocator registers live into each block (by index in `mblocks`), after
/// allocation: instructions and the allocator's edits.
fn live_in(lc: &LowerCtx, edits: &[Edit], index_of: &[u32]) -> Vec<u64> {
    use forge_codegen::cfg::TermSuccs;
    forge_codegen::cfg::compute_live_in(
        lc.mblocks.len(),
        edits,
        index_of,
        true,
        |li| (lc.mblocks[li].start, lc.mblocks[li].end),
        |i| matches!(lc.insts[i as usize], MInst::Invoke { .. }),
        |i| uses_defs(lc.insts[i as usize], &lc.call_infos),
        bit,
        |li, out| {
            let last = &lc.insts[lc.mblocks[li].end as usize - 1];
            if let MInst::Invoke { normal, pad, .. } = *last {
                TermSuccs::Invoke { normal, pad }
            } else if succs(last, &lc.jt_targets, out).is_some() {
                TermSuccs::Normal
            } else {
                TermSuccs::Unknown
            }
        },
    )
}

/// The moves of an edge block: `edits[first..last]`, the registers they
/// write and read, the block its jump goes to (raw id).
struct EdgeMoves {
    target: u32,
    first: usize,
    last: usize,
    writes: u64,
    reads: u64,
}

/// The block at `li` is a lone jump (with copies the allocation made
/// empty) whose edits can all run before the branch into it.
fn edge_moves(lc: &LowerCtx, edits: &[Edit], li: usize, reloads: bool) -> Option<EdgeMoves> {
    let mb = &lc.mblocks[li];
    let (last_inst, body) = lc.insts[mb.start as usize..mb.end as usize].split_last()?;
    let MInst::Jump { target } = *last_inst else { return None };
    if !body.iter().all(super::elided_copy) {
        return None;
    }
    let first = edits.partition_point(|e| e.gap < mb.start);
    let last = first + edits[first..].partition_point(|e| e.gap < mb.end);
    if first == last || last - first > MAX_MOVES {
        return None;
    }
    let mut em = EdgeMoves { target, first, last, writes: 0, reads: 0 };
    for e in &edits[first..last] {
        let Loc::Reg(b) = e.to else { return None };
        if !is_ra_preg(b) {
            return None;
        }
        match e.from {
            Loc::Reg(a) if is_ra_preg(a) => em.reads |= bit(a),
            // `mov r, imm`, `lea r, [slot]`, a literal load, `xorps`.
            Loc::Remat(_) => {}
            Loc::Stack(_) if reloads => {}
            // Spills, the scratch register of a copy cycle.
            _ => return None,
        }
        em.writes |= bit(b);
    }
    Some(em)
}

/// Moves the moves of edge blocks into the conditional branches before
/// them (see the module comment). `forward` is the branch forwarding of
/// `compute_forwarding`, to compute again afterwards: the edge blocks left
/// without moves are lone jumps. `reloads`: reloads of spill slots move
/// too. `env`: the allocation's register environment. `remat_def`: the
/// defining instruction of each rematerialized value (by virtual register).
/// Returns the number of edge blocks emptied.
pub(super) fn hoist(lc: &mut LowerCtx, forward: &[u32], edits: &mut Vec<Edit>, reloads: bool, env: &RegEnv, remat_def: &[u32]) -> u32 {
    let nb = lc.mblocks.len();
    if nb < 3 || edits.is_empty() {
        return 0;
    }
    let n = lc.num_mblock_ids as usize;
    let mut index_of = vec![NONE; n];
    for (li, mb) in lc.mblocks.iter().enumerate() {
        index_of[mb.id as usize] = li as u32;
    }
    let emitted = |li: usize| li == 0 || forward[lc.mblocks[li].id as usize] == lc.mblocks[li].id;
    let block_at = |id: u32| index_of.get(id as usize).copied().filter(|&x| x != NONE).map(|x| x as usize);
    // Candidate edges: (P, taken side?, E, E's moves).
    let mut cands: Vec<(usize, bool, usize, EdgeMoves)> = Vec::new();
    for p in 0..nb {
        let mb = &lc.mblocks[p];
        if !emitted(p) || mb.end <= mb.start {
            continue;
        }
        let MInst::CondBr { taken, not_taken, .. } = lc.insts[mb.end as usize - 1] else { continue };
        for (side, t, other) in [(true, taken, not_taken), (false, not_taken, taken)] {
            let Some(e) = block_at(forward[t as usize]) else { continue };
            if e == 0 || e == p || forward[other as usize] == lc.mblocks[e].id {
                continue;
            }
            // Moves of a cold edge stay off a hot path.
            if lc.mblocks[e].cold && !mb.cold {
                continue;
            }
            if let Some(em) = edge_moves(lc, edits, e, reloads) {
                cands.push((p, side, e, em));
                // (One site per branching block.)
                break;
            }
        }
    }
    if cands.is_empty() {
        return 0;
    }
    // References to each block from the emitted ones (after forwarding):
    // branches, jump tables, landing pads.
    let mut refs = vec![0u32; n];
    let mut tmp = Vec::new();
    for li in 0..nb {
        let mb = &lc.mblocks[li];
        if !emitted(li) || mb.end <= mb.start {
            continue;
        }
        if succs(&lc.insts[mb.end as usize - 1], &lc.jt_targets, &mut tmp).is_none() {
            // An unknown way out: nothing is known about who enters what.
            return 0;
        }
        for &t in &tmp {
            if let Some(r) = refs.get_mut(forward[t as usize] as usize) {
                *r += 1;
            }
        }
    }
    let live = live_in(lc, edits, &index_of);
    // The IR block of each machine block (auxiliary blocks belong to the
    // main block before them), for loops.
    let mut owner = vec![NONE; nb];
    let mut at = NONE;
    for (li, mb) in lc.mblocks.iter().enumerate() {
        if let Some(&b) = lc.order_block.get(mb.id as usize) {
            at = b;
        }
        owner[li] = at;
    }
    let loop_of = |li: usize| lc.loop_of.get(owner[li] as usize).copied().unwrap_or(NONE);
    let inside = |li: usize, l: u32| {
        let mut k = loop_of(li);
        while k != NONE && k != l {
            k = lc.loop_parent.get(k as usize).copied().unwrap_or(NONE);
        }
        k == l
    };
    // The block emitted after each emitted block (`emit_body`'s order).
    let mut next_emitted = vec![NONE; nb];
    let mut prev = NONE;
    for &li in &lc.emit_seq {
        if emitted(li as usize) {
            if prev != NONE {
                next_emitted[prev as usize] = li;
            }
            prev = li;
        }
    }
    // The sites that qualify: (edge block's edits, gap they go to), and the
    // branch to redirect.
    let mut removed = vec![false; edits.len()];
    let mut ins: Vec<Edit> = Vec::new();
    let mut others: Vec<(usize, usize, usize)> = Vec::new();
    let mut count = 0;
    for (p, side, e, m) in &cands {
        let (p, e) = (*p, *e);
        let mb = &lc.mblocks[p];
        let last = mb.end - 1;
        let MInst::CondBr { taken, not_taken, .. } = lc.insts[last as usize] else { unreachable!() };
        let other = if *side { not_taken } else { taken };
        let (s, j) = (forward[other as usize], forward[m.target as usize]);
        let (Some(si), Some(ji)) = (block_at(s), block_at(j)) else { continue };
        // Entered from this branch only.
        if refs[lc.mblocks[e].id as usize] != 1 {
            continue;
        }
        if s == lc.mblocks[e].id || j == lc.mblocks[e].id || s == j || j == mb.id {
            continue;
        }
        // An edge block right before its target falls into it: there is
        // no jump to save, and its moves are better off the other side.
        if next_emitted[e] == ji as u32 {
            continue;
        }
        // The moves on the way out of a loop stay off its back edge.
        let l = loop_of(p);
        if l != NONE && inside(si, l) && !inside(ji, l) {
            continue;
        }
        // What the moves write is dead on the other side.
        if m.writes & live[si] != 0 {
            continue;
        }
        // Where the moves go: before the instruction that precedes the
        // branch (the compare that sets its flags), when no edit sits
        // between the two and it leaves what the moves touch alone; else
        // right before the branch (they leave the flags alone).
        let gap_free = |g: u32| edits.get(edits.partition_point(|e| e.gap < g)).is_none_or(|e| e.gap != g);
        let mut gap = last;
        if last > mb.start && gap_free(last) {
            let (u, d) = uses_defs(lc.insts[last as usize - 1], &lc.call_infos);
            if m.writes & (u | d) == 0 && m.reads & d == 0 {
                gap = last - 1;
            }
        }
        for k in m.first..m.last {
            removed[k] = true;
            ins.push(Edit { gap, ..edits[k] });
        }
        if let MInst::CondBr { taken, not_taken, .. } = &mut lc.insts[last as usize] {
            *(if *side { taken } else { not_taken }) = m.target;
        }
        if refs[s as usize] == 1 && si != 0 {
            others.push((si, m.first, m.last));
        }
        count += 1;
    }
    if count == 0 {
        return 0;
    }
    // The moves now also run on the other side, which often begins with
    // the same moves of its own (the allocator reloads a value for both
    // successors): those find their register already holding the value.
    for &(si, first, last) in &others {
        drop_repeated_moves(lc, edits, &mut removed, &edits[first..last], si, &ins, env, remat_def);
    }
    // The moves of a site keep their order and follow the edits already in
    // their gap (one site per branching block, so one run per gap).
    ins.sort_by_key(|e| e.gap);
    let mut out = Vec::with_capacity(edits.len());
    let mut k = 0;
    for (i, e) in edits.iter().enumerate() {
        if removed[i] {
            continue;
        }
        while k < ins.len() && ins[k].gap < e.gap {
            out.push(ins[k]);
            k += 1;
        }
        out.push(*e);
    }
    out.extend_from_slice(&ins[k..]);
    *edits = out;
    count
}

/// The value of a rematerialized integer constant, as its register gets it.
fn konst(lc: &LowerCtx, remat_def: &[u32], v: u32) -> Option<u64> {
    match *lc.insts.get(*remat_def.get(v as usize)? as usize)? {
        MInst::MovImm { sz: Sz::L, value, .. } => Some(value & 0xffff_ffff),
        MInst::MovImm { sz: Sz::Q, value, .. } => Some(value),
        _ => None,
    }
}

/// Whether writing `w` (of class `wc`) changes what `l` (of class `l_class`)
/// holds: a vector takes `vector_units` spill slots.
fn overlaps(l: Loc, l_class: RegClass, w: Loc, wc: RegClass, vector_units: u32) -> bool {
    let units = |c: RegClass| if c == RegClass::Vector { vector_units } else { 1 };
    match (l, w) {
        (Loc::Stack(a), Loc::Stack(b)) => a < b + units(wc) && b < a + units(l_class),
        _ => l == w,
    }
}

/// After `hoisted` (in order) ran right before the branch into block `si`,
/// which nothing else enters, the edits of `si` that copy what a location
/// already holds are marked `removed`. A fact `to == from` lasts until
/// something writes `to` or `from`; `from` is an allocator register, a
/// spill slot or a constant (not the base register of a rematerialized
/// value); two integer constants of the same value are the same source.
/// A call ends the facts of a vector in a register it saves only partly
/// (`RegEnv::partially_saved`, e.g. the upper halves of `ymm6`..`ymm15`
/// across a Win64 call). Edits hoisted into `si` itself (`ins`, at its
/// end) bound the walk.
#[allow(clippy::too_many_arguments)]
fn drop_repeated_moves(lc: &LowerCtx, edits: &[Edit], removed: &mut [bool], hoisted: &[Edit], si: usize, ins: &[Edit], env: &RegEnv, remat_def: &[u32]) {
    type Fact = (Loc, Loc, RegClass);
    let mb = &lc.mblocks[si];
    let vector_units = env.vector_units;
    let src = |a: Loc, b: Loc| {
        a == b
            || matches!((a, b), (Loc::Remat(x), Loc::Remat(y))
                if konst(lc, remat_def, x).is_some_and(|k| konst(lc, remat_def, y) == Some(k)))
    };
    let kill = |facts: &mut Vec<Fact>, w: &Edit| {
        facts.retain(|&(to, from, c)| !overlaps(to, c, w.to, w.class, vector_units) && !overlaps(from, c, w.to, w.class, vector_units))
    };
    let trackable = |e: &Edit| {
        matches!(e.to, Loc::Reg(p) if is_ra_preg(p))
            && match e.from {
                Loc::Reg(p) => is_ra_preg(p) && Loc::Reg(p) != e.to,
                Loc::Stack(_) | Loc::Remat(_) => true,
                Loc::Scratch | Loc::RematBase(..) => false,
            }
    };
    let mut facts: Vec<Fact> = Vec::with_capacity(hoisted.len());
    for h in hoisted {
        kill(&mut facts, h);
        if trackable(h) {
            facts.push((h.to, h.from, h.class));
        }
    }
    let stop = ins.iter().filter(|e| e.gap >= mb.start && e.gap < mb.end).map(|e| e.gap).min().unwrap_or(mb.end);
    let mut k = edits.partition_point(|e| e.gap < mb.start);
    for i in mb.start..stop {
        while k < edits.len() && edits[k].gap == i {
            let e = edits[k];
            if !removed[k] {
                let same = facts.iter().any(|&(to, from, c)| {
                    c == e.class && ((to == e.to && src(from, e.from)) || (to == e.from && from == e.to))
                });
                if same {
                    removed[k] = true;
                } else {
                    kill(&mut facts, &e);
                    if trackable(&e) {
                        facts.push((e.to, e.from, e.class));
                    }
                }
            }
            k += 1;
        }
        if facts.is_empty() {
            return;
        }
        let mi = lc.insts[i as usize];
        let (_, d) = uses_defs(mi, &lc.call_infos);
        let r = |l: Loc| if let Loc::Reg(p) = l { bit(p) } else { 0 };
        let partly = if mi.clobbers(&lc.call_infos).is_some() { env.partially_saved } else { PRegSet::EMPTY };
        let p = |l: Loc| matches!(l, Loc::Reg(q) if partly.contains(q));
        facts.retain(|&(to, from, c)| (r(to) | r(from)) & d == 0 && !(c == RegClass::Vector && (p(to) || p(from))));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::MBlock;
    use forge_codegen::Reg;

    const RET: MInst = MInst::Ret { info: 0 };
    const JUMP: MInst = MInst::Jump { target: 2 };
    fn r(p: PReg) -> Reg { Reg::preg(p) }
    fn add(d: PReg, n: PReg, m: PReg) -> MInst { MInst::Alu { op: AluOp::Add, sz: Sz::Q, flags: false, rd: r(d), rn: r(n), rm: r(m) } }
    fn cmp(n: PReg, m: PReg) -> MInst { MInst::Cmp { sz: Sz::Q, rn: r(n), rm: r(m) } }
    fn br(taken: u32, not_taken: u32) -> MInst { MInst::CondBr { cc: Cc::E, taken, not_taken } }
    fn edit(gap: u32, from: PReg, to: PReg) -> Edit { Edit { gap, from: Loc::Reg(from), to: Loc::Reg(to), class: RegClass::Int } }
    fn reload(gap: u32, slot: u32, to: PReg) -> Edit { Edit { gap, from: Loc::Stack(slot), to: Loc::Reg(to), class: RegClass::Int } }

    fn build(blocks: &[&[MInst]]) -> LowerCtx {
        let mut lc = LowerCtx::default();
        for (id, insts) in blocks.iter().enumerate() {
            let start = lc.insts.len() as u32;
            lc.insts.extend_from_slice(insts);
            lc.mblocks.push(MBlock { id: id as u32, start, end: lc.insts.len() as u32, ..Default::default() });
        }
        lc.num_mblock_ids = blocks.len() as u32;
        lc.emit_seq = (0..blocks.len() as u32).collect();
        lc.call_infos = vec![
            CallInfo { uses: PRegSet::EMPTY.with(RAX), ..Default::default() },
            CallInfo { clobbers: caller_saved(), ..Default::default() },
            CallInfo { clobbers: call_clobbers(true), ..Default::default() },
        ];
        lc
    }

    fn run(lc: &mut LowerCtx, edits: &mut Vec<Edit>) -> u32 {
        let fwd: Vec<u32> = (0..lc.num_mblock_ids).collect();
        hoist(lc, &fwd, edits, true, &reg_env(), &[])
    }

    fn diamond(s: &[MInst]) -> (LowerCtx, u32) {
        let lc = build(&[&[cmp(RDI, RSI), br(3, 1)], s, &[add(RAX, RAX, RDX), RET], &[JUMP]]);
        let gap = lc.mblocks[3].start;
        (lc, gap)
    }

    #[test]
    fn liveness_compare_and_predecessor_guards() {
        let (mut lc, g) = diamond(&[add(RAX, RAX, RSI), RET]);
        let mut edits = vec![edit(g, RCX, RDX), edit(g, R8, R9)];
        assert_eq!((run(&mut lc, &mut edits), lc.insts[1]), (1, br(2, 1)));
        assert_eq!(edits, [edit(0, RCX, RDX), edit(0, R8, R9)]);

        // Live on other side, successor liveness, call clobber vs callee-saved, multi-pred edge.
        let call = MInst::CallInd { rn: r(R10), info: 1 };
        for (blocks, move_dst, want) in [
            (vec![&[cmp(RDI, RSI), br(3, 1)][..], &[add(RAX, RAX, RDX), RET], &[add(RAX, RAX, RDX), RET], &[JUMP]], RDX, 0),
            (vec![&[cmp(RDI, RSI), br(3, 1)], &[MInst::Jump { target: 4 }], &[add(RAX, RAX, RDX), RET], &[JUMP], &[add(RAX, RDX, RDX), RET]], RDX, 0),
            (vec![&[cmp(RDI, RSI), br(3, 1)], &[MInst::Jump { target: 4 }], &[add(RAX, RAX, RDX), RET], &[JUMP], &[add(RDX, RAX, RAX), add(RAX, RDX, RDX), RET]], RDX, 1),
            (vec![&[cmp(RDI, RSI), br(3, 1)], &[call, RET], &[add(RAX, RAX, RDX), RET], &[JUMP]], RDX, 1),
            (vec![&[cmp(RDI, RSI), br(3, 1)], &[call, add(RAX, RAX, RBX), RET], &[add(RAX, RAX, RDX), RET], &[JUMP]], RBX, 0),
            (vec![&[cmp(RDI, RSI), br(3, 1)], &[MInst::Jump { target: 3 }], &[add(RAX, RAX, RDX), RET], &[JUMP]], RDX, 0),
        ] {
            let mut lc = build(&blocks);
            let mut edits = vec![edit(lc.mblocks[3].start, RCX, move_dst)];
            assert_eq!(run(&mut lc, &mut edits), want);
        }

        // Compare operand / def before branch / existing edit before branch place move at gap 1.
        let (mut lc, g) = diamond(&[add(RAX, RAX, RSI), RET]);
        lc.insts[2] = add(RAX, RAX, RAX);
        let mut edits = vec![edit(g, RCX, RDI)];
        assert_eq!((run(&mut lc, &mut edits), edits), (1, vec![edit(1, RCX, RDI)]));

        let mut lc = build(&[&[add(RCX, RDI, RSI), br(3, 1)], &[add(RAX, RAX, RSI), RET], &[add(RAX, RAX, RDX), RET], &[JUMP]]);
        let mut edits = vec![edit(lc.mblocks[3].start, RCX, RDX)];
        assert_eq!((run(&mut lc, &mut edits), edits), (1, vec![edit(1, RCX, RDX)]));

        let (mut lc, g) = diamond(&[add(RAX, RAX, RSI), RET]);
        let mut edits = vec![edit(1, R9, R8), edit(g, R8, RDX)];
        assert_eq!((run(&mut lc, &mut edits), edits), (1, vec![edit(1, R9, R8), edit(1, R8, RDX)]));

        // Landing pad reads callee-saved, not call-clobbered; normal-edge edit does not define for pad.
        let inv = MInst::Invoke { normal: 4, pad: 5, catch: false, noreturn: false };
        let pad_blks: [&[MInst]; 6] = [&[cmp(RDI, RSI), br(3, 1)], &[call, inv], &[add(RAX, RAX, RDX), RET], &[JUMP], &[RET], &[add(RAX, RBX, RBX), RET]];
        let probe = build(&pad_blks);
        let (g, at) = (probe.mblocks[3].start, probe.mblocks[1].end - 1);
        for (mut edits_fn, want) in [
            (vec![edit(g, RCX, RBX)], 0),
            (vec![edit(g, RCX, RDX)], 1),
            (vec![edit(at, RCX, RBX), edit(g, RCX, RBX)], 0),
        ] {
            let mut lc = build(&pad_blks);
            assert_eq!(run(&mut lc, &mut edits_fn), want);
        }
    }

    #[test]
    fn edit_kinds_cold_and_loop_filters() {
        let (lc, g) = diamond(&[add(RAX, RAX, RSI), RET]);
        for bad in [
            Edit { gap: g, from: Loc::Reg(RCX), to: Loc::Stack(0), class: RegClass::Int },
            Edit { gap: g, from: Loc::Reg(RCX), to: Loc::Scratch, class: RegClass::Int },
            edit(g, R11, RDX),
        ] {
            let mut lc2 = build(&[&lc.insts[0..2], &lc.insts[2..4], &lc.insts[4..6], &[JUMP]]);
            assert_eq!(run(&mut lc2, &mut vec![edit(g, R8, R9), bad]), 0);
        }
        let mut lc2 = build(&[&lc.insts[0..2], &lc.insts[2..4], &lc.insts[4..6], &[JUMP]]);
        assert_eq!(run(&mut lc2, &mut [R8, R9, R10, RBX, R12].map(|d| edit(g, RCX, d)).to_vec()), 0);

        // Constants and reloads hoist together; reloads stay when disabled.
        let konst = Edit { gap: g, from: Loc::Remat(7), to: Loc::Reg(RDX), class: RegClass::Int };
        let rel = reload(g, 3, R8);
        let (mut lc, _) = diamond(&[add(RAX, RAX, RSI), RET]);
        let mut edits = vec![konst, rel];
        assert_eq!((run(&mut lc, &mut edits), edits), (1, vec![Edit { gap: 0, ..konst }, Edit { gap: 0, ..rel }]));
        let (mut lc, _) = diamond(&[add(RAX, RAX, RSI), RET]);
        assert_eq!(hoist(&mut lc, &[0, 1, 2, 3], &mut vec![konst, rel], false, &reg_env(), &[]), 0);

        // Cold edges and loop exits stay unless both cold or inside loop.
        let (mut lc, g) = diamond(&[add(RAX, RAX, RSI), RET]);
        lc.mblocks[3].cold = true;
        assert_eq!(run(&mut lc, &mut vec![edit(g, RCX, RDX)]), 0);
        lc.mblocks[0].cold = true;
        assert_eq!(run(&mut lc, &mut vec![edit(g, RCX, RDX)]), 1);

        let (mut lc, g) = diamond(&[MInst::Jump { target: 0 }]);
        lc.order_block = vec![0, 1, 2];
        lc.loop_of = vec![0, 0, NONE];
        lc.loop_parent = vec![NONE];
        assert_eq!(run(&mut lc, &mut vec![edit(g, RCX, RDX)]), 0);
        lc.loop_of = vec![0, 0, 0];
        assert_eq!(run(&mut lc, &mut vec![edit(g, RCX, RDX)]), 1);
    }

    #[test]
    fn other_side_dedup_invalidation_and_wide_vectors() {
        let s = 2;
        // Identical reload + copy dropped on other side.
        let (mut lc, g) = diamond(&[add(RAX, R8, RDX), RET]);
        let mut edits = vec![reload(s, 3, R8), edit(s, RCX, RDX), reload(g, 3, R8), edit(g, RCX, RDX)];
        assert_eq!((run(&mut lc, &mut edits), edits), (1, vec![reload(0, 3, R8), edit(0, RCX, RDX)]));

        // Src/dst/call/slot overwrite keeps the second move.
        for (body, kept) in [
            (&[add(RCX, RAX, RAX), add(RAX, RCX, RDX), RET][..], edit(s + 1, RCX, RDX)),
            (&[add(RDX, RAX, RAX), add(RAX, RAX, RDX), RET], edit(s + 1, RCX, RDX)),
            (&[MInst::CallInd { rn: r(R10), info: 1 }, add(RAX, RAX, RDX), RET], edit(s + 1, RCX, RDX)),
            (&[add(RAX, RAX, R8), RET], reload(s, 3, R8)),
        ] {
            let (mut lc, g) = diamond(body);
            let mut edits = vec![kept, reload(g, 3, R8), edit(g, RCX, RDX)];
            if kept.gap == s { edits.insert(0, Edit { gap: s, from: Loc::Reg(xmm(0)), to: Loc::Stack(2), class: RegClass::Vector }); }
            let n = edits.len();
            assert_eq!(run(&mut lc, &mut edits), 1);
            assert!(edits.len() == n && edits.contains(&kept), "{kept:?}");
        }
        // RematBase with mutated base, untracked r11, and extra predecessor to S keep moves.
        let (mut lc, g) = diamond(&[add(RBX, RBX, RBX), add(RAX, RAX, R9), add(RDX, RAX, RAX), RET]);
        let remat = |gap| Edit { gap, from: Loc::RematBase(5, Some(RBX)), to: Loc::Reg(R9), class: RegClass::Int };
        let mut edits = vec![remat(s), remat(s + 1), edit(g, RCX, RDX)];
        assert_eq!((run(&mut lc, &mut edits), edits), (1, vec![edit(0, RCX, RDX), remat(s), remat(s + 1)]));

        let (mut lc, g) = diamond(&[add(R11, RAX, RAX), add(RAX, RAX, RCX), RET]);
        let copy = |gap| edit(gap, R11, RCX);
        let mut edits = vec![copy(s), copy(s + 1), reload(g, 3, R8)];
        assert_eq!((run(&mut lc, &mut edits), edits), (1, vec![reload(0, 3, R8), copy(s), copy(s + 1)]));

        let mut lc = build(&[&[cmp(RDI, RSI), br(3, 1)], &[add(RAX, R8, RAX), RET], &[add(RAX, RAX, RDX), RET], &[JUMP], &[MInst::Jump { target: 1 }]]);
        let mut edits = vec![reload(lc.mblocks[1].start, 3, R8), reload(lc.mblocks[3].start, 3, R8)];
        assert_eq!((run(&mut lc, &mut edits), edits), (1, vec![reload(0, 3, R8), reload(lc.mblocks[1].start, 3, R8)]));

        // Identical remat constants match by value + width (64b vs 32b differ).
        let (mut lc, g) = diamond(&[add(RAX, RAX, RSI), RET]);
        let at = lc.insts.len() as u32;
        lc.insts.extend([MInst::MovImm { sz: Sz::Q, rd: r(RDX), value: 0x1_0000_0005 }, MInst::MovImm { sz: Sz::L, rd: r(RDX), value: 0x1_0000_0005 }]);
        let remat_def = [NONE, NONE, NONE, NONE, NONE, NONE, NONE, at, at + 1, at];
        let k = |gap, v| Edit { gap, from: Loc::Remat(v), to: Loc::Reg(RCX), class: RegClass::Int };
        let mut edits = vec![k(s, 9), k(s + 1, 8), k(g, 7)];
        assert_eq!((hoist(&mut lc, &[0, 1, 2, 3], &mut edits, true, &reg_env(), &remat_def), edits), (1, vec![k(0, 7), k(s + 1, 8)]));

        // Wide vector slot overlap across 2/4/8 units.
        let vrel = |gap, slot, to| Edit { gap, from: Loc::Stack(slot), to: Loc::Reg(to), class: RegClass::Vector };
        let g = diamond(&[add(RAX, RAX, RSI), RET]).1;
        for units in [2, 4, 8] {
            for (write, again, hoisted) in [
                (Edit { gap: s, from: Loc::Reg(xmm(0)), to: Loc::Stack(2), class: RegClass::Vector }, reload(s, 5, R8), reload(g, 5, R8)),
                (Edit { gap: s, from: Loc::Reg(RAX), to: Loc::Stack(5), class: RegClass::Int }, vrel(s, 2, xmm(1)), vrel(g, 2, xmm(1))),
            ] {
                let (mut lc, _) = diamond(&[add(RAX, RAX, RSI), RET]);
                let mut edits = vec![write, again, hoisted];
                assert_eq!(hoist(&mut lc, &[0, 1, 2, 3], &mut edits, true, &RegEnv { vector_units: units, ..reg_env() }, &[]), 1);
                assert_eq!(edits.contains(&again), units > 2, "{units} {write:?}");
            }
        }

        // Win64 call clobbers upper half of 256-bit vector xmm6, keeps 128-bit vector and float.
        let wcall = MInst::CallInd { rn: r(R10), info: 2 };
        let wrel = |gap, class| Edit { gap, from: Loc::Stack(2), to: Loc::Reg(xmm(6)), class };
        for (class, env, kept) in [
            (RegClass::Vector, win64_avx_reg_env(), true), (RegClass::Vector, avx_reg_env(), true),
            (RegClass::Vector, win64_reg_env(), false), (RegClass::Float, win64_avx_reg_env(), false),
        ] {
            let (mut lc, g) = diamond(&[wcall, add(RAX, RAX, RSI), RET]);
            let mut edits = vec![wrel(s, class), wrel(s + 1, class), wrel(g, class)];
            assert_eq!(hoist(&mut lc, &[0, 1, 2, 3], &mut edits, true, &env, &[]), 1);
            let want = if kept { vec![wrel(0, class), wrel(s + 1, class)] } else { vec![wrel(0, class)] };
            assert_eq!(edits, want);
        }
    }
}
