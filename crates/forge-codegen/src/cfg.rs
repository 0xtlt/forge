//! Target-independent CFG layout, constant-hoisting analysis, jump-chain
//! forwarding, and post-allocation register liveness shared across backends.

use std::cell::RefCell;

use forge_ir::analysis::{Cfg, DomTree, LoopInfo};
use forge_ir::{Block, Function, InstData};

use crate::{Edit, Loc, PReg};

const NONE: u32 = u32::MAX;

/// Loop rotation by block placement: for a loop `H: brif c, body, exit;
/// ...; L: jump H` laid out header-first, move `H` right after its last
/// latch `L`. Loops with more than `max_latches` backedges stay header-first.
pub fn rotate_loops(f: &Function, order: &mut Vec<Block>, scratch: &mut Vec<Block>, max_latches: u32) {
    let n = f.blocks.len();
    if order.len() < 3 {
        return;
    }
    let mut pos = vec![NONE; n];
    for (i, &b) in order.iter().enumerate() {
        pos[b.index()] = i as u32;
    }
    let mut move_after = vec![NONE; n];
    let mut latches = if max_latches < u32::MAX { vec![0u32; n] } else { Vec::new() };
    let mut any = false;
    for (li, &l) in order.iter().enumerate() {
        let Some(t) = f.terminator(l) else { continue };
        let InstData::Jump { dest } = *f.inst(t) else { continue };
        let h = dest.block;
        let hp = pos[h.index()];
        if hp == 0 || hp >= li as u32 || f.blocks[h.index()].cold {
            continue;
        }
        if !latches.is_empty() {
            latches[h.index()] += 1;
        }
        let Some(ht) = f.terminator(h) else { continue };
        let InstData::Brif { then_dest, else_dest, .. } = *f.inst(ht) else { continue };
        let next = order[hp as usize + 1];
        if then_dest.block != next && else_dest.block != next {
            continue;
        }
        if f.block_insts(h).len() > 8 {
            continue;
        }
        let m = &mut move_after[h.index()];
        if *m == NONE || *m < li as u32 {
            *m = li as u32;
            any = true;
        }
    }
    if !latches.is_empty() {
        for h in 0..n {
            if latches[h] > max_latches {
                move_after[h] = NONE;
            }
        }
    }
    if !any || move_after.iter().all(|&m| m == NONE) {
        return;
    }
    scratch.clear();
    let mut at: Vec<(u32, Block)> = Vec::new();
    for &b in order.iter() {
        let m = move_after[b.index()];
        if m != NONE {
            at.push((m, b));
        }
    }
    at.sort_by_key(|x| std::cmp::Reverse(x.0));
    for (i, &b) in order.iter().enumerate() {
        if move_after[b.index()] == NONE {
            scratch.push(b);
        }
        while let Some(&(m, h)) = at.last() {
            if m as usize != i {
                break;
            }
            scratch.push(h);
            at.pop();
        }
    }
    std::mem::swap(order, scratch);
}

/// Emission order from `f.emit_order` (falling back to `order`): each main
/// block keeps its auxiliary blocks right after it, except hot loop-exit
/// jump blocks which are deferred to the end.
#[allow(clippy::too_many_arguments)]
pub fn plan_emission(
    f: &Function,
    order: &[Block],
    mblock_of: &[u32],
    entry: Block,
    mblocks_len: usize,
    emit_seq: &mut Vec<u32>,
    mblock_id: impl Fn(usize) -> u32,
    jump_target: impl Fn(usize) -> Option<u32>,
    exits_loop: impl Fn(Block, Block) -> bool,
) {
    emit_seq.clear();
    if f.emit_order.is_empty() {
        emit_seq.extend(0..mblocks_len as u32);
        return;
    }
    let norder = order.len() as u32;
    let mut seen = vec![false; f.blocks.len()];
    let mut ord: Vec<Block> = Vec::with_capacity(order.len());
    for &b in f.emit_order.iter().chain(order.iter()) {
        if b.index() < seen.len() && !seen[b.index()] && mblock_of[b.index()] != NONE {
            seen[b.index()] = true;
            ord.push(b);
        }
    }
    if let Some(k) = ord.iter().position(|&b| b == entry)
        && k != 0
    {
        ord.remove(k);
        ord.insert(0, entry);
    }
    let mut first = vec![NONE; norder as usize];
    for li in 0..mblocks_len {
        let id = mblock_id(li);
        if id < norder {
            first[id as usize] = li as u32;
        }
    }
    let mut epos = vec![NONE; norder as usize];
    for (k, &b) in ord.iter().enumerate() {
        epos[mblock_of[b.index()] as usize] = k as u32;
    }
    let mut deferred: Vec<u32> = Vec::new();
    for (k, &b) in ord.iter().enumerate() {
        let li = first[mblock_of[b.index()] as usize];
        if li == NONE {
            continue;
        }
        emit_seq.push(li);
        let mut j = li as usize + 1;
        while j < mblocks_len && mblock_id(j) >= norder {
            let far_forward = jump_target(j).is_some_and(|target| {
                target < norder
                    && epos[target as usize] != NONE
                    && epos[target as usize] != k as u32 + 1
                    && exits_loop(b, order[target as usize])
            });
            if far_forward && !f.blocks[b.index()].cold {
                deferred.push(j as u32);
            } else {
                emit_seq.push(j as u32);
            }
            j += 1;
        }
    }
    emit_seq.extend(deferred);
    debug_assert_eq!(emit_seq.len(), mblocks_len);
}

/// Shared loop analysis for constant and symbol-address hoisting.
pub struct HoistLoops {
    pub has_call: Vec<bool>,
    pub loop_small_enough: Vec<bool>,
    pub on_call_free_cycle: Vec<bool>,
}

/// Maximum number of `SymbolAddr` values hoisted per loop.
pub const MAX_HOISTED_SYMS: u8 = 2;

impl HoistLoops {
    pub fn analyze(
        f: &Function,
        cfg: &Cfg,
        li: &LoopInfo,
        opt_size: bool,
        is_call: impl Fn(&InstData) -> bool,
    ) -> Self {
        const MAX_SYM_LOOP_BLOCKS: usize = 16;
        const MAX_SYM_LOOP_INSTS: usize = 64;

        let block_has_call: Vec<bool> = f
            .blocks
            .iter()
            .map(|blk| !blk.cold && blk.insts.iter().any(|&i| is_call(f.inst(i))))
            .collect();
        let has_call: Vec<bool> = li
            .loops
            .iter()
            .map(|lp| lp.blocks.iter().any(|&b| block_has_call[b.index()]))
            .collect();
        let loop_small_enough: Vec<bool> = li
            .loops
            .iter()
            .map(|lp| {
                lp.blocks.len() <= MAX_SYM_LOOP_BLOCKS
                    && lp
                        .blocks
                        .iter()
                        .filter(|&&b| !f.blocks[b.index()].cold)
                        .map(|&b| f.block_insts(b).len())
                        .sum::<usize>()
                        <= MAX_SYM_LOOP_INSTS
            })
            .collect();
        let mut on_call_free_cycle = vec![false; f.blocks.len()];
        if !opt_size {
            let mut in_lp = vec![false; f.blocks.len()];
            let mut fwd = vec![false; f.blocks.len()];
            let mut bwd = vec![false; f.blocks.len()];
            let mut work: Vec<Block> = Vec::new();
            for (li_idx, lp) in li.loops.iter().enumerate() {
                if !has_call[li_idx] || !loop_small_enough[li_idx] {
                    continue;
                }
                let h = lp.header;
                if f.blocks[h.index()].cold || block_has_call[h.index()] {
                    continue;
                }
                for &b in &lp.blocks {
                    in_lp[b.index()] = true;
                }
                fwd[h.index()] = true;
                work.push(h);
                while let Some(u) = work.pop() {
                    for &s in cfg.succs(u) {
                        let si = s.index();
                        if in_lp[si] && !fwd[si] && !f.blocks[si].cold && !block_has_call[si] {
                            fwd[si] = true;
                            work.push(s);
                        }
                    }
                }
                for &p in cfg.preds(h) {
                    let pi = p.index();
                    if in_lp[pi] && !bwd[pi] && !f.blocks[pi].cold && !block_has_call[pi] {
                        bwd[pi] = true;
                        work.push(p);
                    }
                }
                while let Some(u) = work.pop() {
                    for &p in cfg.preds(u) {
                        let pi = p.index();
                        if in_lp[pi] && !bwd[pi] && !f.blocks[pi].cold && !block_has_call[pi] {
                            bwd[pi] = true;
                            work.push(p);
                        }
                    }
                }
                for &b in &lp.blocks {
                    let bi = b.index();
                    if fwd[bi] && bwd[bi] {
                        on_call_free_cycle[bi] = true;
                    }
                    in_lp[bi] = false;
                    fwd[bi] = false;
                    bwd[bi] = false;
                }
            }
        }
        Self { has_call, loop_small_enough, on_call_free_cycle }
    }

    /// Outermost enclosing loop preheader without calls.
    pub fn call_free_preheader(&self, li: &LoopInfo, dt: &DomTree, reachable: &[bool], l0: u32) -> Option<Block> {
        if self.has_call[l0 as usize] {
            return None;
        }
        let mut l = l0;
        while let Some(p) = li.loops[l as usize].parent {
            if self.has_call[p as usize] {
                break;
            }
            l = p;
        }
        dt.idom(li.loops[l as usize].header).filter(|pre| reachable[pre.index()])
    }

    /// Outermost enclosing loop preheader, ignoring calls.
    pub fn outer_preheader(li: &LoopInfo, dt: &DomTree, reachable: &[bool], l0: u32) -> Option<Block> {
        let mut l = l0;
        while let Some(p) = li.loops[l as usize].parent {
            l = p;
        }
        dt.idom(li.loops[l as usize].header).filter(|pre| reachable[pre.index()])
    }

    /// Preheader for hoisting a `SymbolAddr` in block `b` (loop `l0`), plus
    /// whether the loop has calls on a side branch (`across_call`).
    pub fn sym_preheader(
        &self,
        li: &LoopInfo,
        dt: &DomTree,
        reachable: &[bool],
        b: Block,
        l0: u32,
        call_free_pre: Option<Block>,
    ) -> Option<(Block, bool)> {
        if let Some(pre) = call_free_pre {
            self.loop_small_enough[l0 as usize].then_some((pre, false))
        } else if self.on_call_free_cycle[b.index()] {
            dt.idom(li.loops[l0 as usize].header)
                .filter(|pre| reachable[pre.index()])
                .map(|pre| (pre, true))
        } else {
            None
        }
    }
}

/// Resolve jump chains in linear time. For a cycle, keep one block whose
/// unconditional jump will target itself. The entry is always an anchor.
pub fn resolve_jump_chains(direct: &[u32], forward: &mut [u32]) {
    const VISITING: u32 = NONE - 1;
    forward.fill(NONE);
    for id in 0..direct.len() {
        if forward[id] != NONE {
            continue;
        }
        let mut t = id;
        while forward[t] == NONE && direct[t] != NONE {
            forward[t] = VISITING;
            t = direct[t] as usize;
        }
        let target = match forward[t] {
            NONE => {
                forward[t] = t as u32;
                t as u32
            }
            VISITING => t as u32,
            known => known,
        };
        let mut t = id;
        while forward[t] == VISITING {
            forward[t] = target;
            t = direct[t] as usize;
        }
    }
}

/// Merge sorted move-only edge-block candidates `(target, first_edit, count, id)`
/// whose target and edits match, updating `direct` and `forward` in place.
pub fn merge_edge_cands(
    cands: &[(u32, u32, u32, u32)],
    edits: &[Edit],
    direct: &mut [u32],
    forward: &mut [u32],
    skip_id: impl Fn(u32) -> bool,
    extra_eq: impl Fn(&(u32, u32, u32, u32), &(u32, u32, u32, u32)) -> bool,
) {
    let same = |a: &(u32, u32, u32, u32), b: &(u32, u32, u32, u32)| {
        a.0 == b.0
            && a.2 == b.2
            && (0..a.2 as usize).all(|j| {
                let (x, y) = (&edits[a.1 as usize + j], &edits[b.1 as usize + j]);
                x.from == y.from && x.to == y.to && x.class == y.class
            })
            && extra_eq(a, b)
    };
    let mut merged = false;
    for i in 1..cands.len() {
        let mut j = i;
        while j > 0 && cands[j - 1].0 == cands[i].0 && cands[j - 1].2 == cands[i].2 {
            j -= 1;
        }
        if skip_id(cands[i].3) {
            continue;
        }
        if let Some(keep) = (j..i).find(|&k| direct[cands[k].3 as usize] == NONE && same(&cands[k], &cands[i])) {
            direct[cands[i].3 as usize] = cands[keep].3;
            merged = true;
        }
    }
    if merged {
        for fwd in forward.iter_mut() {
            let t = *fwd as usize;
            if direct[t] != NONE && direct[direct[t] as usize] == NONE {
                *fwd = direct[t];
            }
        }
    }
}

/// Terminator classification for [`compute_live_in`].
pub enum TermSuccs {
    /// Not a known terminator: treat every register as live-out.
    Unknown,
    /// Normal terminator whose successor block IDs were pushed to `out`.
    Normal,
    /// Invoke terminator whose edits/inst only run on `normal`, while `pad`
    /// branches out of the call before them.
    Invoke { normal: u32, pad: u32 },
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
    static LIVE_IN_SCRATCH: RefCell<LiveInScratch> = RefCell::new(LiveInScratch::default());
}

/// Physical registers live into each machine block (by index `0..nb`),
/// accounting for instructions, allocator edits, and `invoke` pad splits.
#[allow(clippy::too_many_arguments)]
pub fn compute_live_in(
    nb: usize,
    edits: &[Edit],
    index_of: &[u32],
    strict_invoke: bool,
    block_range: impl Fn(usize) -> (u32, u32),
    is_invoke: impl Fn(u32) -> bool,
    inst_uses_defs: impl Fn(u32) -> (u64, u64),
    bit: impl Fn(PReg) -> u64,
    block_term: impl Fn(usize, &mut Vec<u32>) -> TermSuccs,
) -> Vec<u64> {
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

    for li in 0..nb {
        let (start, end) = block_range(li);
        sc.succ_start.push(sc.succ_data.len() as u32);
        let (mut g, mut k) = (0u64, 0u64);
        let invoke = end > start && is_invoke(end - 1);
        if invoke && !has_invoke {
            has_invoke = true;
            sc.pad_of.resize(nb, NONE);
            sc.normal_only.resize(nb, (0, 0));
        }
        let mut ek = if edit_cursor > 0 && edits[edit_cursor - 1].gap >= end {
            edits.partition_point(|e| e.gap < end)
        } else {
            while edit_cursor < edits.len() && edits[edit_cursor].gap < end {
                edit_cursor += 1;
            }
            edit_cursor
        };
        for i in (start..end).rev() {
            let (u, d) = inst_uses_defs(i);
            g = (g & !d) | u;
            k |= d;
            while ek > 0 && edits[ek - 1].gap == i {
                ek -= 1;
                let e = &edits[ek];
                let u = e.from.read_reg().map_or(0, &bit);
                let d = if let Loc::Reg(b) = e.to { bit(b) } else { 0 };
                g = (g & !d) | u;
                k |= d;
            }
            if invoke && i + 1 == end {
                sc.normal_only[li] = (g, k);
                (g, k) = (0, 0);
            }
        }
        (sc.gen_[li], sc.kill[li]) = (g, k);
        if end == start {
            sc.out_all[li] = true;
            continue;
        }
        sc.tmp.clear();
        match block_term(li, &mut sc.tmp) {
            TermSuccs::Unknown => sc.out_all[li] = true,
            TermSuccs::Invoke { normal, pad } => match (to_index(normal), to_index(pad)) {
                (Some(ni), Some(pi)) => {
                    has_back |= ni as usize <= li || pi as usize <= li;
                    sc.succ_data.push(ni);
                    sc.pad_of[li] = pi;
                }
                (ni, pi) if !strict_invoke => {
                    if let Some(ni) = ni {
                        has_back |= ni as usize <= li;
                        sc.succ_data.push(ni);
                    }
                    if let Some(pi) = pi {
                        has_back |= pi as usize <= li;
                        sc.pad_of[li] = pi;
                    }
                }
                _ => sc.out_all[li] = true,
            },
            TermSuccs::Normal => {
                for &t in &sc.tmp {
                    match to_index(t) {
                        Some(si) => {
                            has_back |= si as usize <= li;
                            sc.succ_data.push(si);
                        }
                        None if strict_invoke => sc.out_all[li] = true,
                        None => {}
                    }
                }
            }
        }
    }
    sc.succ_start.push(sc.succ_data.len() as u32);
    let mut live = sc.gen_.clone();
    loop {
        let mut changed = false;
        for li in (0..nb).rev() {
            let mut out = if sc.out_all[li] { !0u64 } else { 0u64 };
            let (s0, s1) = (sc.succ_start[li] as usize, sc.succ_start[li + 1] as usize);
            for &si in &sc.succ_data[s0..s1] {
                out |= live[si as usize];
            }
            if has_invoke && sc.pad_of[li] != NONE {
                let (ng, nk) = sc.normal_only[li];
                out = (ng | (out & !nk)) | live[sc.pad_of[li] as usize];
            }
            let new = sc.gen_[li] | (out & !sc.kill[li]);
            if new != live[li] {
                live[li] = new;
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
