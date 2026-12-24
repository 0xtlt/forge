//! Lifetime-based coloring of local IR [`StackSlot`]s.

use forge_ir::analysis::{Cfg, reverse_postorder};
use forge_ir::*;
use smallvec::SmallVec;

/// Result of coloring local IR stack slots `0..f.slots.len()`.
#[derive(Clone, Debug)]
pub struct SlotColoring {
    /// Color group index (`0..groups.len()`) for each IR slot `0..f.slots.len()`.
    pub group_of: Vec<u32>,
    /// Required `(size, align)` for each color group.
    pub groups: Vec<(u32, u32)>,
}

impl SlotColoring {
    pub fn identity(slot_size: &[u32], slot_align: &[u32]) -> Self {
        let n = slot_size.len();
        SlotColoring {
            group_of: (0..n as u32).collect(),
            groups: slot_size.iter().copied().zip(slot_align.iter().copied()).collect(),
        }
    }
}

const MAX_SLOTS: usize = 1024;
/// Words of one block-indexed slot bitset (`blocks * ceil(slots / 64)`), at
/// most. Each of the per-block sets (touched, read, killed, in, out) is this
/// size, so the cap bounds the memory of a huge function with many slots; a
/// block count alone would reject a function where the sets stay small.
const MAX_BLOCK_WORDS: usize = 1 << 17;

const ORIG_UNSEEN: u32 = u32::MAX;
const ORIG_NON_SLOT: u32 = u32::MAX - 1;
const ORIG_MULTI: u32 = u32::MAX - 2;

/// What an instruction does to a slot it touches.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
enum TouchKind {
    /// A load, store, memop or call of the slot's memory (see the flags).
    #[default]
    Access,
    /// The `StackAddr` that takes its address.
    Addr,
    /// Any other use of its address: it escapes there.
    Use,
    /// `lifetime_start`.
    Start,
    /// `lifetime_end`.
    End,
}

#[derive(Copy, Clone, Debug, Default)]
struct SlotTouch {
    slot: u32,
    kind: TouchKind,
    read: bool,
    write: bool,
    full_kill: bool,
    /// Constant byte range `[start, end)` written directly to `slot` (for
    /// intra-block full-coverage detection of slots with `size <= 64`).
    write_range: Option<(u8, u8)>,
}

impl SlotTouch {
    fn new(slot: u32, kind: TouchKind) -> Self {
        SlotTouch { slot, kind, ..Default::default() }
    }
    fn access(slot: u32, read: bool, write: bool) -> Self {
        SlotTouch { slot, read, write, ..Default::default() }
    }
}

fn abi_nocapture_param(sig: &Signature, idx: usize) -> Option<ArgPurpose> {
    let p = sig.params.get(idx)?;
    matches!(p.purpose, ArgPurpose::StructReturn | ArgPurpose::ByRef).then_some(p.purpose)
}

fn direct_slot_offset(f: &Function, v: Value) -> Option<(u32, i64)> {
    let v = f.resolve(v);
    match *f.value_inst_data(v)? {
        InstData::StackAddr { slot, offset } => Some((slot.0, i64::from(offset))),
        InstData::Unary { op: UnaryOp::NonNull, arg, .. } => direct_slot_offset(f, arg),
        _ => None,
    }
}

/// Colors local IR stack slots `0..f.slots.len()` using conservative escape
/// analysis and exact CFG lifetime interference.
pub fn color_stack_slots(
    f: &Function,
    decls: &ModuleDecls,
    canary: Option<u32>,
    slot_size: &[u32],
    slot_align: &[u32],
) -> SlotColoring {
    let nslots = f.slots.len();
    debug_assert_eq!(slot_size.len(), nslots);
    debug_assert_eq!(slot_align.len(), nslots);
    let nb = f.blocks.len();
    let max_words = MAX_BLOCK_WORDS / nb.max(1);
    let slot_cap = MAX_SLOTS.min(max_words.saturating_mul(64));
    if nslots < 2
        || nslots >= ORIG_MULTI as usize
        || f.layout.is_empty()
        || slot_cap < 2
    {
        return SlotColoring::identity(slot_size, slot_align);
    }

    // Step 1: Track SSA pointer origins and identify escaped slots.
    let nvals = f.values.len();
    let mut origin = vec![ORIG_UNSEEN; nvals];
    let mut escaped = vec![false; nslots];
    let mut referenced = vec![false; nslots];

    // Entry block parameters are non-slot values (caller arguments).
    if let Some(entry) = f.entry_block() {
        for &p in f.block_params(entry) {
            origin[f.resolve(p).index()] = ORIG_NON_SLOT;
        }
    }

    let mark_esc = |orig: u32, escaped: &mut [bool]| {
        if orig < nslots as u32 {
            escaped[orig as usize] = true;
        }
    };

    let merge_origin = |dst: &mut u32, incoming: u32, escaped: &mut [bool]| -> bool {
        if incoming == ORIG_UNSEEN {
            return false;
        }
        let next = match (*dst, incoming) {
            (ORIG_UNSEEN, x) => x,
            (a, b) if a == b => a,
            (a, b) => {
                mark_esc(a, escaped);
                mark_esc(b, escaped);
                ORIG_MULTI
            }
        };
        let changed = next != *dst;
        *dst = next;
        changed
    };

    // Fixed-point provenance propagation across blocks (usually 1-2 rounds).
    let cfg = Cfg::compute(f);
    let rpo = reverse_postorder(f, &cfg);
    let in_rpo = rpo.len() == f.layout.len();
    let order: &[Block] = if in_rpo { &rpo } else { &f.layout };

    // In reverse postorder, a function without a retreating edge (no loop)
    // sees every predecessor of a block, and so (SSA) every definition,
    // before the uses: the first round reaches the fixed point and a second
    // one would only confirm it. Debug builds still run it, and check.
    let mut visited = vec![false; if in_rpo { f.blocks.len() } else { 0 }];
    let mut acyclic = false;
    let mut prov_settled = false;
    for round in 0..8 {
        let mut changed = false;
        let mut retreats = false;
        for &b in order {
            if round == 0 && in_rpo {
                visited[b.index()] = true;
            }
            for &inst in f.block_insts(b) {
                let d = *f.inst(inst);
                match d {
                    InstData::StackAddr { slot, .. } => {
                        let s = slot.0;
                        if (s as usize) < nslots {
                            referenced[s as usize] = true;
                            let r = f.first_result(inst).index();
                            if origin[r] != s {
                                origin[r] = s;
                                changed = true;
                            }
                        }
                    }
                    InstData::Unary { op: UnaryOp::NonNull, arg, .. } => {
                        let a = origin[f.resolve(arg).index()];
                        let r = f.first_result(inst).index();
                        if merge_origin(&mut origin[r], a, &mut escaped) {
                            changed = true;
                        }
                    }
                    InstData::Binary { op: BinaryOp::Iadd, args: [a, b_arg] } => {
                        let oa = origin[f.resolve(a).index()];
                        let ob = origin[f.resolve(b_arg).index()];
                        let res = match (oa < nslots as u32, ob < nslots as u32) {
                            (true, false) => oa,
                            (false, true) => ob,
                            (true, true) => {
                                mark_esc(oa, &mut escaped);
                                mark_esc(ob, &mut escaped);
                                ORIG_MULTI
                            }
                            (false, false) => {
                                if oa == ORIG_MULTI || ob == ORIG_MULTI {
                                    ORIG_MULTI
                                } else {
                                    ORIG_NON_SLOT
                                }
                            }
                        };
                        let r = f.first_result(inst).index();
                        if merge_origin(&mut origin[r], res, &mut escaped) {
                            changed = true;
                        }
                    }
                    InstData::Binary { op: BinaryOp::Isub, args: [a, b_arg] } => {
                        let oa = origin[f.resolve(a).index()];
                        let ob = origin[f.resolve(b_arg).index()];
                        let res = if oa < nslots as u32 && ob >= nslots as u32 && ob != ORIG_MULTI {
                            oa
                        } else {
                            mark_esc(oa, &mut escaped);
                            mark_esc(ob, &mut escaped);
                            if oa == ORIG_MULTI || ob == ORIG_MULTI || oa < nslots as u32 || ob < nslots as u32 {
                                ORIG_MULTI
                            } else {
                                ORIG_NON_SLOT
                            }
                        };
                        let r = f.first_result(inst).index();
                        if merge_origin(&mut origin[r], res, &mut escaped) {
                            changed = true;
                        }
                    }
                    InstData::Select { cond, args: [a, b_arg] } => {
                        let oc = origin[f.resolve(cond).index()];
                        mark_esc(oc, &mut escaped);
                        let oa = origin[f.resolve(a).index()];
                        let ob = origin[f.resolve(b_arg).index()];
                        let res = if oa == ob {
                            oa
                        } else if oa == ORIG_UNSEEN {
                            ob
                        } else if ob == ORIG_UNSEEN {
                            oa
                        } else {
                            mark_esc(oa, &mut escaped);
                            mark_esc(ob, &mut escaped);
                            ORIG_MULTI
                        };
                        let r = f.first_result(inst).index();
                        if merge_origin(&mut origin[r], res, &mut escaped) {
                            changed = true;
                        }
                    }
                    _ => {
                        for r in f.inst_results(inst) {
                            if origin[r.index()] == ORIG_UNSEEN {
                                origin[r.index()] = ORIG_NON_SLOT;
                            }
                        }
                    }
                }
            }
            if let Some(term) = f.terminator(b) {
                f.for_each_dest(term, |dest| {
                    if round == 0 && in_rpo && visited[dest.block.index()] {
                        retreats = true;
                    }
                    let params = f.block_params(dest.block);
                    for (&arg, &param) in f.list(dest.args).iter().zip(params) {
                        let a = origin[f.resolve(arg).index()];
                        let a = if a == ORIG_UNSEEN { ORIG_NON_SLOT } else { a };
                        if merge_origin(&mut origin[f.resolve(param).index()], a, &mut escaped) {
                            changed = true;
                        }
                    }
                });
            }
        }
        debug_assert!(!(round == 1 && acyclic && changed), "stack slot provenance of loop-free {} moved after one round", f.name);
        if round == 0 {
            acyclic = in_rpo && !retreats;
        }
        if !changed || (acyclic && !cfg!(debug_assertions)) {
            prov_settled = true;
            break;
        }
    }
    if !prov_settled {
        return SlotColoring::identity(slot_size, slot_align);
    }

    // Any unreferenced, zero-size, canary, or debug-variable slot of this
    // function is excluded from sharing (each gets its own frame slot).
    // Non-debug slots in the same function, and all slots in functions
    // without debug variables, still share frame space normally.
    // When more active slots remain than fit in the bitset budget (`slot_cap`),
    // keep the largest slots so large aggregates still share frame space while
    // the remaining smallest slots stay in singleton groups.
    let mut debug_pinned = Vec::new();
    if let Some(dbg) = decls.debug.as_deref()
        && !dbg.vars.is_empty()
        && let Some(fid) = decls.func_by_name(&f.name)
        && dbg.has_vars_for(fid)
    {
        debug_pinned.resize(nslots, false);
        dbg.for_each_var(fid, |dv| {
            if let Some(slot) = dv.slot
                && (slot as usize) < nslots
            {
                debug_pinned[slot as usize] = true;
            }
        });
    }
    // Small volatile-accessed slots (such as `black_box` barriers) keep their
    // own frame space so independent volatile store/reload pairs do not share
    // one stack address and trigger store-queue / mixed-width STLF stalls.
    let mut volatile_pinned = Vec::new();
    for &b in order {
        for &inst in f.block_insts(b) {
            let addr = match *f.inst(inst) {
                InstData::Load { addr, flags, .. } | InstData::Store { addr, flags, .. }
                    if flags.contains(MemFlags::VOLATILE) =>
                {
                    addr
                }
                _ => continue,
            };
            let o = origin[f.resolve(addr).index()];
            if (o as usize) < nslots && slot_size[o as usize] <= 64 {
                if volatile_pinned.is_empty() {
                    volatile_pinned.resize(nslots, false);
                }
                volatile_pinned[o as usize] = true;
            }
        }
    }
    let mut active_slots: Vec<usize> = (0..nslots)
        .filter(|&s| {
            referenced[s]
                && slot_size[s] > 0
                && canary != Some(s as u32)
                && !debug_pinned.get(s).copied().unwrap_or(false)
                && !volatile_pinned.get(s).copied().unwrap_or(false)
        })
        .collect();
    if active_slots.len() > slot_cap {
        active_slots.select_nth_unstable_by(slot_cap, |&a, &b| {
            (slot_size[b], slot_align[b], a).cmp(&(slot_size[a], slot_align[a], b))
        });
        active_slots.truncate(slot_cap);
        active_slots.sort_unstable();
    }
    let mut slot_to_act = vec![u32::MAX; nslots];
    for (ai, &s) in active_slots.iter().enumerate() {
        slot_to_act[s] = ai as u32;
    }
    let na = active_slots.len();
    if na < 2 {
        return SlotColoring::identity(slot_size, slot_align);
    }

    // Step 2: Inspect all uses to finalize `escaped` and record per-instruction
    // memory accesses for active slots.
    let mut inst_touches: Vec<SmallVec<[SlotTouch; 2]>> = Vec::with_capacity(order.iter().map(|&b| f.block_insts(b).len()).sum());
    let mut block_touch_range: Vec<(u32, u32)> = vec![(0, 0); f.blocks.len()];
    let mut block_invoking_idx: Vec<u32> = vec![u32::MAX; f.blocks.len()];

    let mut scoped = vec![false; nslots];
    let orig_of = |v: Value, origin: &[u32]| -> Option<u32> {
        let o = origin[f.resolve(v).index()];
        (o < nslots as u32 && slot_to_act[o as usize] != u32::MAX).then_some(o)
    };

    for &b in order {
        let start = inst_touches.len() as u32;
        let invoking = f.invoking_call(b);
        for (idx, &inst) in f.block_insts(b).iter().enumerate() {
            if invoking == Some(inst) {
                block_invoking_idx[b.index()] = idx as u32;
            }
            let mut touches: SmallVec<[SlotTouch; 2]> = SmallVec::new();
            // A use of a slot's address other than an access through it:
            // the slot escapes, and it is in use there.
            macro_rules! esc {
                ($s:expr) => {{
                    let s = $s;
                    escaped[s as usize] = true;
                    touches.push(SlotTouch::new(s, TouchKind::Use));
                }};
            }
            let d = *f.inst(inst);
            match d {
                InstData::StackAddr { slot, .. } => {
                    // Tracked as an access only if the slot turns out to be
                    // escaped (checked below using `escaped[]`).
                    let s = slot.0;
                    if (s as usize) < nslots && slot_to_act[s as usize] != u32::MAX {
                        touches.push(SlotTouch::new(s, TouchKind::Addr));
                    }
                }
                InstData::Lifetime { kind, slot } => {
                    let s = slot.0;
                    if (s as usize) < nslots && slot_to_act[s as usize] != u32::MAX {
                        scoped[s as usize] = true;
                        touches.push(SlotTouch::new(
                            s,
                            match kind {
                                LifetimeKind::Start => TouchKind::Start,
                                LifetimeKind::End => TouchKind::End,
                            },
                        ));
                    }
                }
                InstData::Load { addr, .. } | InstData::AtomicLoad { addr, .. } => {
                    if let Some(s) = orig_of(addr, &origin) {
                        touches.push(SlotTouch::access(s, true, false));
                    }
                }
                InstData::Store { value, addr, offset, .. } => {
                    if let Some(sv) = orig_of(value, &origin) {
                        esc!(sv);
                    }
                    if let Some(s) = orig_of(addr, &origin) {
                        let vbytes = f.value_type(f.resolve(value)).bytes();
                        let ssz = slot_size[s as usize];
                        let (full_kill, write_range) = match direct_slot_offset(f, addr) {
                            Some((ds, base_off)) if ds == s => {
                                let total = base_off + i64::from(offset);
                                if total == 0 && vbytes >= ssz {
                                    (true, (ssz <= 64).then_some((0, ssz as u8)))
                                } else if ssz <= 64 && total >= 0 && total + i64::from(vbytes) <= i64::from(ssz) {
                                    (false, Some((total as u8, (total as u32 + vbytes) as u8)))
                                } else {
                                    (false, None)
                                }
                            }
                            _ => (false, None),
                        };
                        touches.push(SlotTouch { full_kill, write_range, ..SlotTouch::access(s, false, true) });
                    }
                }
                InstData::AtomicStore { value, addr, .. } => {
                    if let Some(sv) = orig_of(value, &origin) {
                        esc!(sv);
                    }
                    if let Some(s) = orig_of(addr, &origin) {
                        touches.push(SlotTouch::access(s, false, true));
                    }
                }
                InstData::AtomicRmw { addr, value, .. } => {
                    if let Some(sv) = orig_of(value, &origin) {
                        esc!(sv);
                    }
                    if let Some(s) = orig_of(addr, &origin) {
                        touches.push(SlotTouch::access(s, true, true));
                    }
                }
                InstData::AtomicCas { addr, expected, replacement, .. } => {
                    if let Some(sv) = orig_of(expected, &origin) {
                        esc!(sv);
                    }
                    if let Some(sv) = orig_of(replacement, &origin) {
                        esc!(sv);
                    }
                    if let Some(s) = orig_of(addr, &origin) {
                        touches.push(SlotTouch::access(s, true, true));
                    }
                }
                InstData::MemOp { kind, args: [dst, src, len] } => {
                    if let Some(sl) = orig_of(len, &origin) {
                        esc!(sl);
                    }
                    if kind == MemOpKind::Set {
                        if let Some(ss) = orig_of(src, &origin) {
                            esc!(ss);
                        }
                    } else if let Some(ss) = orig_of(src, &origin) {
                        touches.push(SlotTouch::access(ss, true, false));
                    }
                    if let Some(sd) = orig_of(dst, &origin) {
                        let ssz = slot_size[sd as usize];
                        let len_const = f.iconst_value(f.resolve(len)).filter(|&n| n >= 0).map(|n| n as u64);
                        let (full_kill, write_range) = match (direct_slot_offset(f, dst), len_const) {
                            (Some((ds, off)), Some(n)) if ds == sd => {
                                if off == 0 && n >= u64::from(ssz) {
                                    (true, (ssz <= 64).then_some((0, ssz as u8)))
                                } else if ssz <= 64 && off >= 0 && (off as u64) + n <= u64::from(ssz) {
                                    (false, Some((off as u8, (off as u64 + n) as u8)))
                                } else {
                                    (false, None)
                                }
                            }
                            _ => (false, None),
                        };
                        touches.push(SlotTouch { full_kill, write_range, ..SlotTouch::access(sd, false, true) });
                    }
                }
                InstData::Call { callee, args } => {
                    let sig = decls.funcs.get(callee.index()).map(|d| &d.sig);
                    let arg_list = f.list(args);
                    for (k, &a) in arg_list.iter().enumerate() {
                        let Some(s) = orig_of(a, &origin) else { continue };
                        match sig.and_then(|sig| abi_nocapture_param(sig, k)) {
                            Some(ArgPurpose::StructReturn) => {
                                let same_elsewhere = arg_list.iter().enumerate().any(|(j, &other)| j != k && orig_of(other, &origin) == Some(s));
                                // StructReturn storage may be larger than the returned value and
                                // unwritten bytes preserve caller contents, so it is never a full kill.
                                touches.push(SlotTouch::access(s, same_elsewhere, true));
                            }
                            Some(ArgPurpose::ByRef) => {
                                touches.push(SlotTouch::access(s, true, true));
                            }
                            _ => esc!(s),
                        }
                    }
                }
                InstData::CallIndirect { sig, callee, args } => {
                    if let Some(sc) = orig_of(callee, &origin) {
                        esc!(sc);
                    }
                    let sig_data = &f.sigs[sig.index()];
                    let arg_list = f.list(args);
                    for (k, &a) in arg_list.iter().enumerate() {
                        let Some(s) = orig_of(a, &origin) else { continue };
                        match abi_nocapture_param(sig_data, k) {
                            Some(ArgPurpose::StructReturn) => {
                                let same_elsewhere = arg_list.iter().enumerate().any(|(j, &other)| j != k && orig_of(other, &origin) == Some(s));
                                // StructReturn storage may be larger than the returned value and
                                // unwritten bytes preserve caller contents, so it is never a full kill.
                                touches.push(SlotTouch::access(s, same_elsewhere, true));
                            }
                            Some(ArgPurpose::ByRef) => {
                                touches.push(SlotTouch::access(s, true, true));
                            }
                            _ => esc!(s),
                        }
                    }
                }
                InstData::Unary { op: UnaryOp::NonNull, .. }
                | InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. }
                | InstData::Select { .. }
                | InstData::Jump { .. }
                | InstData::Invoke { .. } => {}
                InstData::Brif { cond, .. } => {
                    if let Some(s) = orig_of(cond, &origin) {
                        esc!(s);
                    }
                }
                InstData::Switch { arg, .. } => {
                    if let Some(s) = orig_of(arg, &origin) {
                        esc!(s);
                    }
                }
                _ => {
                    f.for_each_arg(inst, |a| {
                        if let Some(s) = orig_of(a, &origin) {
                            esc!(s);
                        }
                    });
                }
            }
            inst_touches.push(touches);
        }
        block_touch_range[b.index()] = (start, inst_touches.len() as u32);
    }

    // Step 3: Compute forward `touched_in` and backward `read_in` over the CFG.
    let nb = f.blocks.len();
    let w = na.div_ceil(64);
    let set_bit = |bits: &mut [u64], a: usize| bits[a / 64] |= 1u64 << (a % 64);
    let clear_bit = |bits: &mut [u64], a: usize| bits[a / 64] &= !(1u64 << (a % 64));
    let has_bit = |bits: &[u64], a: usize| (bits[a / 64] >> (a % 64)) & 1 != 0;

    let mut escaped_mask = vec![0u64; w];
    for (ai, &s) in active_slots.iter().enumerate() {
        if escaped[s] {
            set_bit(&mut escaped_mask, ai);
        }
    }

    // Per-block summaries (a `lifetime_start` of a non-escaping slot counts
    // as a full overwrite that touches nothing):
    // - `touch_gen`: slots accessed in `b` (for escaped slots: `StackAddr` or
    //   any access; for non-escaping slots: any read or write). For escaped
    //   scoped slots: `lifetime_start` or any use, after their last
    //   `lifetime_end` in `b`.
    // - `touch_kill`: escaped scoped slots whose last event in `b` is a
    //   `lifetime_end`.
    // - `read_gen`: non-escaping slots read (or partially accessed) before a full kill.
    // - `full_kill`: non-escaping slots provably overwritten in full before any read
    //   and before `invoking_call(b)`.
    // - `first_kill_pos`: instruction index within `b` of the first write of a
    //   `full_kill` slot (used during the intra-block backward walk).
    let mut touch_gen = vec![0u64; nb * w];
    let mut touch_kill = vec![0u64; nb * w];
    let mut read_gen = vec![0u64; nb * w];
    let mut full_kill = vec![0u64; nb * w];
    let mut block_first_kill: Vec<SmallVec<[(u32, u32); 4]>> = vec![SmallVec::new(); nb];
    // Per slot, within the current block: the bytes its stores cover so far
    // and where its first write is. `written` lists the slots that have
    // them set, so a block resets only those (a function of hundreds of
    // slots has thousands of blocks that write one or two).
    let mut byte_mask = vec![0u64; na];
    let mut first_write_idx = vec![u32::MAX; na];
    let mut written: Vec<u32> = Vec::new();

    for &b in order {
        let bi = b.index();
        let (ts, te) = block_touch_range[bi];
        let inv_idx = block_invoking_idx[bi];
        for ai in written.drain(..) {
            byte_mask[ai as usize] = 0;
            first_write_idx[ai as usize] = u32::MAX;
        }
        let tg = &mut touch_gen[bi * w..(bi + 1) * w];
        let tk = &mut touch_kill[bi * w..(bi + 1) * w];
        let rg = &mut read_gen[bi * w..(bi + 1) * w];
        let fk = &mut full_kill[bi * w..(bi + 1) * w];

        for (rel, touches) in inst_touches[ts as usize..te as usize].iter().enumerate() {
            let before_invoke = (rel as u32) < inv_idx;
            for t in touches {
                let ai = slot_to_act[t.slot as usize] as usize;
                if ai == u32::MAX as usize {
                    continue;
                }
                let is_esc = escaped[t.slot as usize];
                if is_esc && scoped[t.slot as usize] {
                    // Live from `lifetime_start` or any use (not from its
                    // `StackAddr`) to `lifetime_end`.
                    match t.kind {
                        TouchKind::Addr => {}
                        TouchKind::End => {
                            clear_bit(tg, ai);
                            set_bit(tk, ai);
                        }
                        _ => set_bit(tg, ai),
                    }
                    continue;
                }
                if is_esc {
                    // Escaped slot starts being live at StackAddr or any access.
                    set_bit(tg, ai);
                    continue;
                }
                if t.kind == TouchKind::Start {
                    // The contents are new: nothing reads what was there
                    // before, as after a full overwrite (but no access).
                    if !has_bit(fk, ai) && !has_bit(rg, ai) {
                        set_bit(fk, ai);
                        block_first_kill[bi].push((ai as u32, rel as u32));
                    }
                    continue;
                }
                if !t.read && !t.write {
                    // Pure StackAddr of a non-escaping slot does not touch
                    // memory, nor does its `lifetime_end`.
                    continue;
                }
                set_bit(tg, ai);
                if has_bit(fk, ai) || has_bit(rg, ai) {
                    continue;
                }
                if t.read {
                    set_bit(rg, ai);
                    continue;
                }
                if t.write && before_invoke {
                    if first_write_idx[ai] == u32::MAX {
                        first_write_idx[ai] = rel as u32;
                        written.push(ai as u32);
                    }
                    let mut killed = t.full_kill;
                    if !killed
                        && let Some((lo, hi)) = t.write_range
                    {
                        let ssz = slot_size[t.slot as usize];
                        if ssz <= 64 && hi > lo {
                            let bits = if hi - lo == 64 { u64::MAX } else { ((1u64 << (hi - lo)) - 1) << lo };
                            byte_mask[ai] |= bits;
                            let want = if ssz == 64 { u64::MAX } else { (1u64 << ssz) - 1 };
                            if byte_mask[ai] == want {
                                killed = true;
                            }
                        }
                    }
                    if killed {
                        set_bit(fk, ai);
                        block_first_kill[bi].push((ai as u32, first_write_idx[ai]));
                    }
                }
            }
        }
    }

    // Forward dataflow: `touched_in[b]` = union of `touched_out[p]` over preds `p`.
    let mut touched_in = vec![0u64; nb * w];
    let mut touched_out = vec![0u64; nb * w];
    for &b in order {
        let bi = b.index();
        for k in 0..w {
            touched_out[bi * w + k] = touch_gen[bi * w + k];
        }
    }
    // A round looks again only at the blocks a predecessor of which changed
    // since their last visit: any other one would compute what it has. The
    // rounds are those of a visit of every block (same sets after each, as
    // many of them), without walking thousands of blocks again for the few
    // that still move.
    let mut dirty = vec![true; nb];
    let mut fwd_settled = false;
    for _ in 0..32 {
        let mut changed = false;
        for &b in order {
            let bi = b.index();
            if !std::mem::take(&mut dirty[bi]) {
                continue;
            }
            let mut out_changed = false;
            for k in 0..w {
                let mut tin = touched_in[bi * w + k];
                for &p in cfg.preds(b) {
                    tin |= touched_out[p.index() * w + k];
                }
                if tin != touched_in[bi * w + k] {
                    touched_in[bi * w + k] = tin;
                    changed = true;
                }
                let tout = touch_gen[bi * w + k] | (tin & !touch_kill[bi * w + k]);
                if tout != touched_out[bi * w + k] {
                    touched_out[bi * w + k] = tout;
                    out_changed = true;
                }
            }
            if out_changed {
                changed = true;
                for &s in cfg.succs(b) {
                    dirty[s.index()] = true;
                }
            }
        }
        if !changed {
            fwd_settled = true;
            break;
        }
    }
    if !fwd_settled {
        return SlotColoring::identity(slot_size, slot_align);
    }

    // Backward dataflow: `read_in[b]` = `read_gen[b] | (read_out[b] & !full_kill[b])`.
    let mut read_in = vec![0u64; nb * w];
    for &b in order {
        let bi = b.index();
        for k in 0..w {
            read_in[bi * w + k] = read_gen[bi * w + k];
        }
    }
    // As above, the other way: a block is looked at again when one of its
    // successors changed.
    dirty.fill(true);
    let mut settled = false;
    for _ in 0..32 {
        let mut changed = false;
        for &b in order.iter().rev() {
            let bi = b.index();
            if !std::mem::take(&mut dirty[bi]) {
                continue;
            }
            let mut in_changed = false;
            for k in 0..w {
                let mut rout = 0u64;
                for &s in cfg.succs(b) {
                    rout |= read_in[s.index() * w + k];
                }
                let rin = read_gen[bi * w + k] | (rout & !full_kill[bi * w + k]);
                if rin != read_in[bi * w + k] {
                    read_in[bi * w + k] = rin;
                    in_changed = true;
                }
            }
            if in_changed {
                changed = true;
                for &p in cfg.preds(b) {
                    dirty[p.index()] = true;
                }
            }
        }
        if !changed {
            settled = true;
            break;
        }
    }
    if !settled {
        return SlotColoring::identity(slot_size, slot_align);
    }

    // Step 4: Build symmetric interference matrix over `active_slots`.
    let mut interfere = vec![0u64; na * w];
    let mut fwd_state: Vec<u64> = Vec::new();
    let mut live_read = vec![0u64; w];
    let mut live_now = vec![0u64; w];
    let mut cur_touched = vec![0u64; w];

    for &b in order {
        let bi = b.index();
        let (ts, te) = block_touch_range[bi];
        let ninst = (te - ts) as usize;
        if ninst == 0 {
            continue;
        }

        // Record `touched_before[rel]` for each instruction in `b` (forward pass).
        fwd_state.clear();
        fwd_state.reserve(ninst * w);
        cur_touched.copy_from_slice(&touched_in[bi * w..(bi + 1) * w]);
        for touches in &inst_touches[ts as usize..te as usize] {
            fwd_state.extend_from_slice(&cur_touched);
            for t in touches {
                let ai = slot_to_act[t.slot as usize] as usize;
                if ai == u32::MAX as usize {
                    continue;
                }
                if escaped[t.slot as usize] && scoped[t.slot as usize] {
                    match t.kind {
                        TouchKind::Addr => {}
                        TouchKind::End => clear_bit(&mut cur_touched, ai),
                        _ => set_bit(&mut cur_touched, ai),
                    }
                } else if escaped[t.slot as usize] || t.read || t.write {
                    set_bit(&mut cur_touched, ai);
                }
            }
        }

        // Backward walk through `b`, intersecting `touched_before` with `live_read`
        // (and treating escaped slots as always read once touched).
        live_read.fill(0);
        for &s in cfg.succs(b) {
            for k in 0..w {
                live_read[k] |= read_in[s.index() * w + k];
            }
        }
        let inv_idx = block_invoking_idx[bi];
        // The block's first kills by position, met from the last one on the
        // way back (rather than all of them looked at for each instruction).
        block_first_kill[bi].sort_unstable_by_key(|&(_, kill_rel)| kill_rel);
        let kills = &block_first_kill[bi];
        let mut kc = kills.len();

        for rel in (0..ninst).rev() {
            let touches = &inst_touches[ts as usize + rel];
            if touches.is_empty() {
                continue;
            }
            let tb = &fwd_state[rel * w..(rel + 1) * w];
            for k in 0..w {
                // Live right AFTER this instruction (for escaped slots, once
                // touched before or at this instruction, always live).
                live_now[k] = (tb[k] & live_read[k]) | (tb[k] & escaped_mask[k]);
            }

            // Collect active slots touched by this instruction.
            let mut inst_slots: SmallVec<[usize; 4]> = SmallVec::new();
            for t in touches {
                let ai = slot_to_act[t.slot as usize] as usize;
                if ai == u32::MAX as usize {
                    continue;
                }
                let is_esc = escaped[t.slot as usize];
                if !is_esc && !t.read && !t.write {
                    continue;
                }
                // A scoped slot is not in use at its `StackAddr`, nor at
                // its `lifetime_end` (live until then anyway).
                if is_esc && scoped[t.slot as usize] && matches!(t.kind, TouchKind::Addr | TouchKind::End) {
                    continue;
                }
                if !inst_slots.contains(&ai) {
                    inst_slots.push(ai);
                }
                // Any touched slot conflicts with everything currently live.
                for k in 0..w {
                    interfere[ai * w + k] |= live_now[k];
                }
            }
            // Any two slots accessed by the same instruction conflict with each other.
            for idx_a in 0..inst_slots.len() {
                let a = inst_slots[idx_a];
                for &c in &inst_slots[idx_a + 1..] {
                    set_bit(&mut interfere[a * w..(a + 1) * w], c);
                    set_bit(&mut interfere[c * w..(c + 1) * w], a);
                }
            }

            // Update backward `live_read` for instructions before `rel`: apply
            // full kills first, then reads (so an instruction that both reads
            // and writes the same slot keeps it live before the instruction).
            let before_invoke = (rel as u32) < inv_idx;
            for t in touches {
                let ai = slot_to_act[t.slot as usize] as usize;
                if ai == u32::MAX as usize || escaped[t.slot as usize] {
                    continue;
                }
                if (t.write && !t.read && t.full_kill && before_invoke) || t.kind == TouchKind::Start {
                    live_read[ai / 64] &= !(1u64 << (ai % 64));
                }
            }
            while kc > 0 && kills[kc - 1].1 > rel as u32 {
                kc -= 1;
            }
            while kc > 0 && kills[kc - 1].1 == rel as u32 {
                let ai = kills[kc - 1].0 as usize;
                live_read[ai / 64] &= !(1u64 << (ai % 64));
                kc -= 1;
            }
            for t in touches {
                let ai = slot_to_act[t.slot as usize] as usize;
                if ai == u32::MAX as usize || escaped[t.slot as usize] {
                    continue;
                }
                if t.read {
                    set_bit(&mut live_read, ai);
                }
            }
        }
    }

    // Symmetrize interference matrix and clear diagonal.
    for a in 0..na {
        interfere[a * w + a / 64] &= !(1u64 << (a % 64));
        for k in 0..w {
            let mut bits = interfere[a * w + k];
            while bits != 0 {
                let c = 64 * k + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                set_bit(&mut interfere[c * w..(c + 1) * w], a);
            }
        }
    }

    // Step 5: Greedy coloring (largest size & alignment first).
    let mut act_order: Vec<usize> = (0..na).collect();
    act_order.sort_unstable_by(|&a, &b| {
        let (sa, sb) = (active_slots[a], active_slots[b]);
        (slot_size[sb], slot_align[sb], sa).cmp(&(slot_size[sa], slot_align[sa], sb))
    });

    struct Group {
        size: u32,
        align: u32,
        members: SmallVec<[u64; 2]>,
    }
    let mut groups: Vec<(u32, u32)> = Vec::with_capacity(nslots);
    let mut color_groups: Vec<Group> = Vec::new();
    let mut group_of = vec![u32::MAX; nslots];

    let conflicts = |ai: usize, members: &[u64]| -> bool {
        let row = &interfere[ai * w..(ai + 1) * w];
        row.iter().zip(members).any(|(&x, &y)| (x & y) != 0)
    };
    let align_compat = |a: u32, b: u32| -> bool {
        let (lo, hi) = (a.min(b).max(1), a.max(b).max(1));
        hi % lo == 0
    };

    for ai in act_order {
        let s = active_slots[ai];
        let sz = slot_size[s];
        let al = slot_align[s].max(1);
        // Prefer exact (size, align) match, then a group that already satisfies
        // size & align, then a group with size >= sz whose alignment can be
        // bumped cleanly without introducing new over-alignment (>16).
        let picked = color_groups
            .iter()
            .position(|g| g.size == sz && g.align == al && !conflicts(ai, &g.members))
            .or_else(|| {
                color_groups
                    .iter()
                    .position(|g| g.size >= sz && g.align >= al && align_compat(g.align, al) && !conflicts(ai, &g.members))
            })
            .or_else(|| {
                color_groups.iter().position(|g| {
                    g.size >= sz && al <= 16 && align_compat(g.align, al) && !conflicts(ai, &g.members)
                })
            });
        if let Some(gi) = picked {
            let g = &mut color_groups[gi];
            g.align = g.align.max(al);
            groups[gi].1 = g.align;
            set_bit(&mut g.members, ai);
            group_of[s] = gi as u32;
        } else {
            let gi = color_groups.len() as u32;
            let mut members = SmallVec::from_elem(0u64, w);
            set_bit(&mut members, ai);
            color_groups.push(Group { size: sz, align: al, members });
            groups.push((sz, al));
            group_of[s] = gi;
        }
    }

    // Assign each excluded slot (unreferenced, size-0, canary) its own group.
    for s in 0..nslots {
        if group_of[s] == u32::MAX {
            group_of[s] = groups.len() as u32;
            groups.push((slot_size[s], slot_align[s]));
        }
    }

    SlotColoring { group_of, groups }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_ir::builder::{FunctionBuilder, SsaState};

    struct SlotFn { decls: ModuleDecls, f: Function, ssa: SsaState, cur: Block }

    impl SlotFn {
        fn new(name: &str, params: &[Type], rets: &[Type]) -> (Self, Vec<Value>) {
            let mut f = Function::new(name, Signature::new(params, rets));
            let entry = f.append_block();
            let ps = params.iter().map(|&t| f.append_block_param(entry, t)).collect();
            (Self { decls: ModuleDecls::default(), f, ssa: SsaState::default(), cur: entry }, ps)
        }
        fn i64(name: &str) -> Self { Self::new(name, &[], &[Type::I64]).0 }
        fn b(&mut self) -> FunctionBuilder<'_> { let mut b = FunctionBuilder::new(&mut self.f, &mut self.ssa); b.switch_to_block(self.cur); b }
        fn decl(&mut self, name: &str, params: &[Type], rets: &[Type]) -> FuncId { self.decls.declare_func(name, Signature::new(params, rets), Linkage::Import) }
        fn decl_sret(&mut self, name: &str) -> FuncId {
            let mut sig = Signature::new(&[], &[]);
            sig.params.push(AbiParam { ty: Type::I64, purpose: ArgPurpose::StructReturn, ..AbiParam::new(Type::I64) });
            self.decls.declare_func(name, sig, Linkage::Import)
        }
        fn slot(&mut self, sz: u32, align: u32) -> StackSlot { self.f.create_stack_slot(sz, align) }
        fn slots(&mut self, n: usize, sz: u32, align: u32) -> Vec<StackSlot> { (0..n).map(|_| self.slot(sz, align)).collect() }
        fn blk(&mut self) -> Block { self.f.append_block() }
        fn blk_p(&mut self, tys: &[Type]) -> (Block, Vec<Value>) { let b = self.blk(); let ps = tys.iter().map(|&t| self.f.append_block_param(b, t)).collect(); (b, ps) }
        fn at(&mut self, b: Block) { self.cur = b; }
        fn addr(&mut self, s: StackSlot) -> Value { self.b().stack_addr(s, 0) }
        fn k(&mut self, v: i64) -> Value { self.b().iconst(Type::I64, v) }
        fn k32(&mut self, v: i64) -> Value { self.b().iconst(Type::I32, v) }
        fn st(&mut self, v: Value, p: Value, off: i32) { self.b().store(MemFlags::trusted(), v, p, off); }
        fn st_k(&mut self, k: i64, p: Value, off: i32) { let v = self.k(k); self.st(v, p, off); }
        fn ld(&mut self, p: Value, off: i32) -> Value { self.b().load(Type::I64, MemFlags::trusted(), p, off) }
        fn st_ld(&mut self, s: StackSlot, v: Value) -> Value { let p = self.addr(s); self.st(v, p, 0); self.ld(p, 0) }
        fn st_ld_k(&mut self, s: StackSlot, k: i64) -> Value { let v = self.k(k); self.st_ld(s, v) }
        fn add(&mut self, a: Value, b: Value) -> Value { self.b().iadd(a, b) }
        fn add_ret(&mut self, a: Value, b: Value) { let s = self.add(a, b); self.ret(&[s]); }
        fn lt(&mut self, a: Value, b: Value) -> Value { self.b().icmp(IntCC::Ult, a, b) }
        fn life(&mut self, start: bool, s: StackSlot) { self.b().lifetime(if start { LifetimeKind::Start } else { LifetimeKind::End }, s); }
        fn call(&mut self, f: FuncId, args: &[Value], rets: &[Type]) -> Option<Value> {
            let mut b = self.b();
            let i = b.call(f, args, rets);
            (!rets.is_empty()).then(|| b.func.first_result(i))
        }
        fn jmp(&mut self, to: Block, args: &[Value]) { self.b().jump(to, args); }
        fn brif(&mut self, c: Value, t: Block, ta: &[Value], e: Block, ea: &[Value]) { self.b().brif(c, t, ta, e, ea); }
        fn ret(&mut self, vs: &[Value]) { self.b().ret(vs); }
        fn color(&self) -> SlotColoring {
            let sizes: Vec<u32> = self.f.slots.iter().map(|s| s.size).collect();
            let aligns: Vec<u32> = self.f.slots.iter().map(|s| s.align).collect();
            color_stack_slots(&self.f, &self.decls, None, &sizes, &aligns)
        }
        fn rev_chain(&mut self, n: usize, mut step: impl FnMut(&mut Self)) {
            let (dead, chain) = (self.blk(), (0..n).map(|_| self.blk()).collect::<Vec<_>>());
            self.jmp(chain[n - 1], &[]);
            self.at(dead); let z = self.k(0); self.ret(&[z]);
            for i in (1..n).rev() { self.at(chain[i]); step(self); self.jmp(chain[i - 1], &[]); }
            self.at(chain[0]);
        }
    }

    #[test]
    fn disjoint_same_block_slots_share_one_group() {
        let mut g = SlotFn::i64("disjoint");
        let (s0, s1) = (g.slot(16, 8), g.slot(16, 8));
        let (v0, v1) = (g.st_ld_k(s0, 11), g.st_ld_k(s1, 22));
        g.add_ret(v0, v1);
        let c = g.color();
        assert_eq!((c.groups.len(), c.group_of[0]), (1, c.group_of[1]));
    }

    #[test]
    fn disjoint_slots_in_a_function_with_more_blocks_than_the_old_cap_share() {
        let mut g = SlotFn::i64("many_blocks");
        let (s0, s1) = (g.slot(8, 8), g.slot(8, 8));
        let v0 = g.st_ld_k(s0, 11);
        let chain: Vec<Block> = (0..2100).map(|_| g.blk()).collect();
        g.jmp(chain[0], &[]);
        for w in chain.windows(2) { g.at(w[0]); g.jmp(w[1], &[]); }
        g.at(*chain.last().unwrap());
        let v1 = g.st_ld_k(s1, 22);
        g.add_ret(v0, v1);
        let c = g.color();
        assert_eq!((c.groups.len(), c.group_of[0]), (1, c.group_of[1]));
    }

    #[test]
    fn overlapping_same_block_slots_do_not_share() {
        let mut g = SlotFn::i64("overlap");
        let (s0, s1) = (g.slot(8, 8), g.slot(8, 8));
        let (p0, p1) = (g.addr(s0), g.addr(s1));
        g.st_k(11, p0, 0); g.st_k(22, p1, 0);
        let (v0, v1) = (g.ld(p0, 0), g.ld(p1, 0));
        g.add_ret(v0, v1);
        let c = g.color();
        assert!(c.groups.len() == 2 && c.group_of[0] != c.group_of[1]);
    }

    #[test]
    fn loop_carried_slot_does_not_share_with_loop_local_slot() {
        let (mut g, ps) = SlotFn::new("loop_carry", &[Type::I64], &[Type::I64]);
        let (s0, s1, (hdr, hps), exit) = (g.slot(8, 8), g.slot(8, 8), g.blk_p(&[Type::I64]), g.blk());
        let (p0, z) = (g.addr(s0), g.k(0));
        g.st(z, p0, 0); g.jmp(hdr, &[z]);
        g.at(hdr);
        let acc = g.ld(p0, 0);
        let next_acc = g.add(acc, hps[0]);
        g.st(next_acc, p0, 0);
        let (tmp, one) = (g.st_ld(s1, hps[0]), g.k(1));
        let next_i = g.add(tmp, one);
        let cond = g.lt(next_i, ps[0]);
        g.brif(cond, hdr, &[next_i], exit, &[]);
        g.at(exit); let res = g.ld(p0, 0); g.ret(&[res]);
        let c = g.color();
        assert!(c.groups.len() == 2 && c.group_of[0] != c.group_of[1]);
    }

    #[test]
    fn escaped_slot_held_across_call_does_not_share() {
        let mut g = SlotFn::i64("escaped");
        let (ext, ext_use) = (g.decl("ext_capture", &[Type::I64], &[]), g.decl("ext_use", &[], &[Type::I64]));
        let (s0, s1) = (g.slot(8, 8), g.slot(8, 8));
        let p0 = g.addr(s0); g.st_k(42, p0, 0); g.call(ext, &[p0], &[]);
        let (v1, r0) = (g.st_ld_k(s1, 99), g.call(ext_use, &[], &[Type::I64]).unwrap());
        g.add_ret(v1, r0);
        let c = g.color();
        assert!(c.groups.len() == 2 && c.group_of[0] != c.group_of[1]);
    }

    #[test]
    fn pointer_comparison_escapes_slots() {
        let (mut g, _) = SlotFn::new("ptr_cmp", &[], &[Type::I8]);
        let (s0, s1) = (g.slot(8, 8), g.slot(8, 8));
        let (p0, p1) = (g.addr(s0), g.addr(s1));
        let eq = g.b().icmp(IntCC::Eq, p0, p1);
        g.ret(&[eq]);
        let c = g.color();
        assert!(c.groups.len() == 2 && c.group_of[0] != c.group_of[1]);
    }

    #[test]
    fn disjoint_full_killed_slots_inside_loop_share() {
        let (mut g, ps) = SlotFn::new("loop_disjoint", &[Type::I64], &[Type::I64]);
        let (s0, s1, (hdr, hps), (exit, eps)) = (g.slot(16, 8), g.slot(16, 8), g.blk_p(&[Type::I64, Type::I64]), g.blk_p(&[Type::I64]));
        let z = g.k(0); g.jmp(hdr, &[z, z]);
        g.at(hdr);
        let p0 = g.addr(s0); g.st(hps[0], p0, 0); g.st(hps[1], p0, 8);
        let (a0, a1) = (g.ld(p0, 0), g.ld(p0, 8));
        let t0 = g.add(a0, a1);
        let p1 = g.addr(s1); g.st(t0, p1, 0); g.st(hps[0], p1, 8);
        let (b0, b1) = (g.ld(p1, 0), g.ld(p1, 8));
        let (next_acc, one) = (g.add(b0, b1), g.k(1));
        let next_i = g.add(hps[0], one);
        let cond = g.lt(next_i, ps[0]);
        g.brif(cond, hdr, &[next_i, next_acc], exit, &[next_acc]);
        g.at(exit); g.ret(&[eps[0]]);
        let c = g.color();
        assert_eq!((c.groups.len(), c.group_of[0]), (1, c.group_of[1]));
    }

    #[test]
    fn alignment_preserved_when_merging_disjoint_slots() {
        let mut g = SlotFn::i64("align_merge");
        let (s0, s1) = (g.slot(16, 4), g.slot(16, 16));
        let (v0, v1) = (g.st_ld_k(s0, 1), g.st_ld_k(s1, 2));
        g.add_ret(v0, v1);
        assert_eq!(g.color().groups, [(16, 16)]);
    }

    #[test]
    fn same_instruction_memcpy_slots_do_not_share() {
        let mut g = SlotFn::i64("memcpy_overlap");
        let (s0, s1) = (g.slot(16, 8), g.slot(16, 8));
        let (p0, p1, len) = (g.addr(s0), g.addr(s1), g.k(16));
        g.st_k(7, p0, 0); g.b().memop(MemOpKind::Copy, p1, p0, len);
        let v1 = g.ld(p1, 0); g.ret(&[v1]);
        let c = g.color();
        assert!(c.groups.len() == 2 && c.group_of[0] != c.group_of[1]);
    }

    #[test]
    fn sret_nocapture_disjoint_slots_share() {
        let mut g = SlotFn::i64("sret_disjoint");
        let make = g.decl_sret("make_pair");
        let (s0, s1) = (g.slot(24, 8), g.slot(24, 8));
        let p0 = g.addr(s0); g.call(make, &[p0], &[]); let v0 = g.ld(p0, 0);
        let p1 = g.addr(s1); g.call(make, &[p1], &[]); let v1 = g.ld(p1, 0);
        g.add_ret(v0, v1);
        let c = g.color();
        assert_eq!((c.groups.len(), c.group_of[0]), (1, c.group_of[1]));
    }

    #[test]
    fn forward_dataflow_unconverged_reverse_chain_does_not_merge() {
        let mut g = SlotFn::i64("rev_chain_unconverged");
        let (esc, h) = (g.decl("escape_ptr", &[Type::I64], &[]), g.decl("h", &[], &[Type::I64]));
        let (s_a, s_c) = (g.slot(8, 8), g.slot(8, 8));
        let p_a = g.addr(s_a); g.st_k(42, p_a, 0); g.call(esc, &[p_a], &[]);
        g.rev_chain(40, |_| {});
        let (v_c, r_h) = (g.st_ld_k(s_c, 99), g.call(h, &[], &[Type::I64]).unwrap());
        g.add_ret(v_c, r_h);
        let c = g.color();
        assert_ne!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn sret_does_not_full_kill_preserved_tail_bytes() {
        let mut g = SlotFn::i64("sret_partial_preserve");
        let make8 = g.decl_sret("make8");
        let (big, tmp) = (g.slot(16, 8), g.slot(16, 8));
        let p_big = g.addr(big); g.st_k(0x1111, p_big, 8);
        let v_tmp = g.st_ld_k(tmp, 0x2222);
        g.call(make8, &[p_big], &[]);
        let tail = g.ld(p_big, 8);
        g.add_ret(v_tmp, tail);
        let c = g.color();
        assert_ne!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn provenance_unconverged_nonnull_chain_does_not_merge() {
        let mut g = SlotFn::i64("prov_unconverged");
        let (s_a, s_c) = (g.slot(8, 8), g.slot(8, 8));
        let mut p = g.addr(s_a); g.st_k(42, p, 0);
        g.rev_chain(16, |g| p = g.b().unary(UnaryOp::NonNull, Type::I64, p));
        p = g.b().unary(UnaryOp::NonNull, Type::I64, p);
        let (v_c, v_a) = (g.st_ld_k(s_c, 99), g.ld(p, 0));
        g.add_ret(v_c, v_a);
        let c = g.color();
        assert_ne!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn dirty_block_rounds_carry_liveness_through_a_reversed_chain_and_a_loop() {
        let (mut g, ps) = SlotFn::new("reversed_loop", &[Type::I64], &[Type::I64]);
        let s = g.slots(3, 8, 8);
        let p_a = g.addr(s[0]); g.st_k(7, p_a, 0);
        g.rev_chain(12, |_| {});
        let ((hdr, hps), body, exit) = (g.blk_p(&[Type::I64]), g.blk(), g.blk());
        let z = g.k(0); g.jmp(hdr, &[z]);
        g.at(hdr); let more = g.lt(hps[0], ps[0]); g.brif(more, body, &[], exit, &[]);
        g.at(body); let (v_b, one) = (g.st_ld(s[1], hps[0]), g.k(1)); let next = g.add(v_b, one); g.jmp(hdr, &[next]);
        g.at(exit); let v_a = g.ld(p_a, 0); let v_c = g.st_ld(s[2], v_a); g.ret(&[v_c]);
        let c = g.color();
        assert!(c.group_of[0] != c.group_of[1] && c.groups.len() == 2, "{:?}", c.group_of);
    }

    #[test]
    fn covered_bytes_of_one_block_do_not_complete_a_store_of_the_next() {
        let mut g = SlotFn::i64("halves");
        let (s_a, s_b, second) = (g.slot(8, 8), g.slot(8, 8), g.blk());
        let (p_a, lo, hi) = (g.addr(s_a), g.k32(1), g.k32(2));
        g.st(lo, p_a, 0); g.st(hi, p_a, 4);
        let whole = g.ld(p_a, 0);
        let v_b = g.st_ld(s_b, whole);
        g.jmp(second, &[]);
        g.at(second); let lo2 = g.k32(3); g.st(lo2, p_a, 0);
        let again = g.ld(p_a, 0);
        g.add_ret(again, v_b);
        let c = g.color();
        assert_ne!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn many_slots_killed_in_turn_in_one_block_share_one_group() {
        let mut g = SlotFn::i64("in_turn");
        let slots = g.slots(40, 8, 8);
        let mut acc = g.k(0);
        for (k, &s) in slots.iter().enumerate() {
            let p = g.addr(s);
            if k % 2 == 0 { g.st_k(k as i64, p, 0); }
            else { let lo = g.k32(k as i64); g.st(lo, p, 4); g.st(lo, p, 0); }
            let v = g.ld(p, 0); acc = g.add(acc, v);
        }
        g.ret(&[acc]);
        assert_eq!(g.color().groups.len(), 1);
    }

    #[test]
    fn loop_free_pointer_origins_settle_in_one_round() {
        let (mut g, ps) = SlotFn::new("diamonds", &[Type::I64], &[Type::I64]);
        let s = g.slots(5, 8, 8);
        let (l1, r1, (j1, q)) = (g.blk(), g.blk(), g.blk_p(&[Type::I64]));
        let (l2, r2, (j2, r)) = (g.blk(), g.blk(), g.blk_p(&[Type::I64]));
        let p_a = g.addr(s[0]);
        g.brif(ps[0], l1, &[], r1, &[]);
        for b in [l1, r1] { g.at(b); g.jmp(j1, &[p_a]); }
        g.at(j1); g.st(ps[0], q[0], 0);
        let v_a = g.ld(q[0], 0);
        let v_c = g.st_ld(s[2], v_a);
        g.brif(v_c, l2, &[], r2, &[]);
        g.at(l2); let p_b = g.addr(s[1]); g.jmp(j2, &[p_b]);
        g.at(r2); let p_d = g.addr(s[3]); g.jmp(j2, &[p_d]);
        g.at(j2); g.st(v_c, r[0], 0);
        let (v_e, v_r) = (g.st_ld(s[4], ps[0]), g.ld(r[0], 0));
        g.add_ret(v_e, v_r);
        let c = g.color();
        assert!(c.group_of[0] == c.group_of[2] && c.group_of[1] != c.group_of[4] && c.group_of[3] != c.group_of[4]);
    }

    fn two_escaped_uses(scopes: impl Fn(&mut SlotFn, StackSlot, StackSlot, u32)) -> SlotColoring {
        let (mut g, _) = SlotFn::new("scoped", &[], &[]);
        let ext = g.decl("ext_capture", &[Type::I64], &[]);
        let (s0, s1) = (g.slot(64, 8), g.slot(64, 8));
        let (p0, p1, c) = (g.addr(s0), g.addr(s1), g.k(7));
        scopes(&mut g, s0, s1, 0); g.st(c, p0, 0); g.call(ext, &[p0], &[]);
        scopes(&mut g, s0, s1, 1); g.st(c, p1, 0); g.call(ext, &[p1], &[]);
        scopes(&mut g, s0, s1, 2); g.ret(&[]);
        g.color()
    }

    #[test]
    fn escaped_slots_in_disjoint_scopes_share() {
        let c = two_escaped_uses(|g, s0, s1, ph| match ph {
            0 => g.life(true, s0),
            1 => { g.life(false, s0); g.life(true, s1); }
            _ => g.life(false, s1),
        });
        assert_eq!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn escaped_slots_without_markers_or_in_overlapping_scopes_do_not_share() {
        let check = |f: fn(&mut SlotFn, StackSlot, StackSlot, u32)| { let c = two_escaped_uses(f); assert_ne!(c.group_of[0], c.group_of[1]); };
        check(|_, _, _, _| {});
        check(|g, s0, s1, ph| match ph { 0 => { g.life(true, s0); g.life(true, s1); } 2 => { g.life(false, s1); g.life(false, s0); } _ => {} });
        check(|g, _, s1, ph| match ph { 1 => g.life(true, s1), 2 => g.life(false, s1), _ => {} });
    }

    #[test]
    fn access_after_the_end_of_a_scope_keeps_the_slot_live() {
        let mut g = SlotFn::i64("late");
        let ext = g.decl("ext_capture", &[Type::I64], &[]);
        let (s0, s1) = (g.slot(64, 8), g.slot(64, 8));
        let (p0, p1, c) = (g.addr(s0), g.addr(s1), g.k(7));
        g.life(true, s0); g.st(c, p0, 0); g.call(ext, &[p0], &[]); g.life(false, s0);
        g.life(true, s1); g.st(c, p1, 0); g.call(ext, &[p1], &[]);
        let late = g.ld(p0, 0);
        g.life(false, s1); g.ret(&[late]);
        let col = g.color();
        assert_ne!(col.group_of[0], col.group_of[1]);
    }

    #[test]
    fn scopes_inside_a_loop_share() {
        let (mut g, ps) = SlotFn::new("loop_scopes", &[Type::I64], &[]);
        let ext = g.decl("ext_capture", &[Type::I64], &[]);
        let (s0, s1, hdr, exit) = (g.slot(64, 8), g.slot(64, 8), g.blk(), g.blk());
        let (p0, p1) = (g.addr(s0), g.addr(s1));
        g.jmp(hdr, &[]);
        g.at(hdr);
        for (s, p, off) in [(s0, p0, 0), (s1, p1, 8)] { g.life(true, s); g.st(ps[0], p, off); g.call(ext, &[p], &[]); g.life(false, s); }
        g.brif(ps[0], hdr, &[], exit, &[]);
        g.at(exit); g.ret(&[]);
        let c = g.color();
        assert_eq!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn a_start_ends_what_a_nonescaping_slot_held_on_the_last_turn() {
        for scoped in [false, true] {
            let (mut g, ps) = SlotFn::new("partial", &[Type::I64], &[Type::I64]);
            let (s0, s1, (hdr, hps), exit) = (g.slot(16, 8), g.slot(16, 8), g.blk_p(&[Type::I64]), g.blk());
            let (p0, p1) = (g.addr(s0), g.addr(s1));
            g.jmp(hdr, &[ps[0]]);
            g.at(hdr);
            if scoped { g.life(true, s0); }
            g.st(hps[0], p0, 0); let x = g.ld(p0, 0);
            if scoped { g.life(false, s0); g.life(true, s1); }
            g.st(x, p1, 8); let y = g.ld(p1, 8);
            if scoped { g.life(false, s1); }
            g.brif(y, hdr, &[y], exit, &[]);
            g.at(exit); g.ret(&[y]);
            let c = g.color();
            assert_eq!(c.group_of[0] == c.group_of[1], scoped, "scoped: {scoped}");
        }
    }

    #[test]
    fn crossing_a_bitset_word_keeps_live_slots_apart() {
        let n = 130;
        let mut lifetimes: Vec<(usize, usize, usize)> = (0..65).map(|s| (s, s, 300 + s)).collect();
        lifetimes.extend([(128, 65, 365), (129, 70, 80), (70, 100, 110), (65, 400, 410)]);
        for (idx, s) in (65..n).filter(|s| ![65, 70, 128, 129].contains(s)).enumerate() { lifetimes.push((s, 500 + 2 * idx, 501 + 2 * idx)); }
        let mut events: Vec<_> = lifetimes.iter().flat_map(|&(s, lo, hi)| [(lo, s, false), (hi, s, true)]).collect();
        events.sort_unstable_by_key(|e| e.0);
        let mut g = SlotFn::i64("cross_word");
        let (slots, mut acc) = (g.slots(n, 8, 8), g.k(0));
        for &(_, s, load) in &events {
            let p = g.addr(slots[s]);
            if load { let v = g.ld(p, 0); acc = g.add(acc, v); } else { g.st_k(s as i64, p, 0); }
        }
        g.ret(&[acc]);
        let c = g.color();
        for (i, &(a, lo, hi)) in lifetimes.iter().enumerate() {
            for &(d, lo2, hi2) in &lifetimes[i + 1..] {
                if lo <= hi2 && lo2 <= hi { assert_ne!(c.group_of[a], c.group_of[d], "overlapping {a} and {d}"); }
            }
        }
        assert!(c.group_of[6] != c.group_of[70] && c.group_of[6] != c.group_of[129] && c.group_of[65] == c.group_of[0] && c.groups.len() < n);
    }

    #[test]
    fn disjoint_48_arms_over_slot_cap_still_color_large_slots() {
        let (mut g, ps) = SlotFn::new("big_match_over_cap", &[Type::I64], &[Type::I64]);
        let ext = g.decl("ext_capture", &[Type::I64], &[]);
        let (arms, small_per) = (48usize, 24usize);
        let (mut big_a, mut big_b, mut smalls) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..arms { big_a.push(g.slot(32768, 8)); big_b.push(g.slot(32768, 8)); smalls.extend(g.slots(small_per, 8, 8)); }
        assert!(g.f.slots.len() > MAX_SLOTS);
        let ((exit, eps), def_blk, arm_blks) = (g.blk_p(&[Type::I64]), g.blk(), (0..arms).map(|_| g.blk()).collect::<Vec<_>>());
        let cases: Vec<_> = arm_blks.iter().enumerate().map(|(k, &b)| (k as u64, b)).collect();
        g.b().switch(ps[0], &cases, def_blk);
        g.at(def_blk); let z = g.k(0); g.jmp(exit, &[z]);
        for k in 0..arms {
            g.at(arm_blks[k]);
            let (sa, sb) = (big_a[k], big_b[k]);
            g.life(true, sa); g.life(true, sb);
            let (pa, pb) = (g.addr(sa), g.addr(sb));
            g.call(ext, &[pa], &[]); g.call(ext, &[pb], &[]);
            let (va, vb) = (g.ld(pa, 0), g.ld(pb, 0));
            let mut acc = g.add(va, vb);
            for &ss in &smalls[k * small_per..(k + 1) * small_per] { let vs = g.st_ld(ss, acc); acc = g.add(acc, vs); }
            g.life(false, sb); g.life(false, sa); g.jmp(exit, &[acc]);
        }
        g.at(exit); g.ret(&[eps[0]]);
        let c = g.color();
        assert_eq!(c.groups.iter().filter(|&&(sz, _)| sz >= 32768).map(|&(sz, _)| u64::from(sz)).sum::<u64>(), 65536);
        for k in 0..arms { assert_ne!(c.group_of[big_a[k].index()], c.group_of[big_b[k].index()]); }
    }

    #[test]
    fn large_slot_merged_with_excluded_small_slot_in_select_still_escapes() {
        let (mut g, ps) = SlotFn::new("esc_over_cap", &[Type::I64], &[Type::I64]);
        let (big0, big1, smalls) = (g.slot(4096, 8), g.slot(4096, 8), g.slots(MAX_SLOTS + 16, 8, 8));
        let (p0, p_sm, c1) = (g.addr(big0), g.addr(*smalls.last().unwrap()), g.k(11));
        g.st(c1, p0, 0); g.st(c1, p_sm, 0);
        let chosen = g.b().select(ps[0], p0, p_sm);
        let mut acc = c1;
        for &ss in &smalls[..smalls.len() - 1] { let vs = g.st_ld(ss, acc); acc = g.add(acc, vs); }
        let (v1, vc) = (g.st_ld_k(big1, 22), g.ld(chosen, 0));
        let s1 = g.add(v1, vc);
        g.add_ret(s1, acc);
        let c = g.color();
        assert_ne!(c.group_of[big0.index()], c.group_of[big1.index()]);
    }

    #[test]
    fn slot_read_in_unwind_pad_does_not_share_with_invoke_slot() {
        let (mut g, ps) = SlotFn::new("unwind_interfere", &[Type::I64], &[Type::I64]);
        g.decls.unwind = true;
        let thrower = g.decl("thrower", &[Type::I64, Type::I64], &[]);
        let (s0, s1, normal, pad) = (g.slot(64, 8), g.slot(64, 8), g.blk(), g.blk());
        let (p0, p1) = (g.addr(s0), g.addr(s1));
        g.st(ps[0], p0, 0); g.call(thrower, &[p1, ps[0]], &[]); g.b().invoke(normal, pad, true);
        g.at(normal); let v1 = g.ld(p1, 0); g.ret(&[v1]);
        g.at(pad); let _ = g.b().landingpad(); let v0 = g.ld(p0, 0); g.ret(&[v0]);
        let c = g.color();
        assert_ne!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn debug_vars_pin_only_their_own_function_and_slots() {
        let mut decls = ModuleDecls::default();
        let sig = || Signature::new(&[Type::I64], &[Type::I64]);
        let (big_id, other_id, mixed_id) = (
            decls.declare_func("big_frame", sig(), Linkage::Export),
            decls.declare_func("other_fn", sig(), Linkage::Export),
            decls.declare_func("mixed_frame", sig(), Linkage::Export),
        );
        let dv = |func, name: &str, slot| DebugVar { func, name: name.into(), type_name: "i64".into(), type_size: 8, type_kind: DebugTypeKind::Signed, file: 0, line: 1, arg: false, slot: Some(slot), offset: 0 };
        decls.debug = Some(Box::new(DebugInfo { producer: "test".into(), name: "u".into(), comp_dir: "/".into(), files: vec!["a.rs".into()], vars: vec![dv(other_id, "x", 0), dv(mixed_id, "d0", 8), dv(mixed_id, "d1", 9)], ..Default::default() }));
        let build = |name: &str, extra: usize| {
            let (mut g, ps) = SlotFn::new(name, &[Type::I64], &[Type::I64]);
            g.decls = decls.clone();
            let (bigs, dbgs, mut acc) = (g.slots(8, 1024, 8), g.slots(extra, 8, 8), ps[0]);
            for s in dbgs { acc = g.st_ld(s, acc); }
            for s in bigs { g.life(true, s); let v = g.st_ld(s, acc); g.life(false, s); acc = g.add(acc, v); }
            g.ret(&[acc]);
            g.color()
        };
        assert_eq!((big_id.index(), build("big_frame", 0).groups.iter().map(|g| g.0).sum::<u32>()), (0, 1024));
        let c = build("mixed_frame", 2);
        assert!(c.group_of[8] != c.group_of[9] && c.groups.iter().map(|g| g.0).sum::<u32>() == 1040);
    }

    #[test]
    fn small_volatile_slots_do_not_share_frame_space() {
        let (mut g, ps) = SlotFn::new("volatile_barriers", &[Type::V128, Type::I64], &[Type::V128]);
        let [s_in, s_ptr, s_out, s_na, s_nb] = [g.slot(16, 16), g.slot(8, 8), g.slot(16, 16), g.slot(16, 16), g.slot(16, 16)];
        let mut rw = |s, val, ty, flags| { let p = g.addr(s); g.st(val, p, 0); g.b().load(ty, flags, p, 0) };
        let v1 = rw(s_in, ps[0], Type::V128, MemFlags::VOLATILE);
        let _ = rw(s_ptr, ps[1], Type::I64, MemFlags::VOLATILE);
        let v2 = rw(s_out, v1, Type::V128, MemFlags::VOLATILE);
        let v3 = rw(s_na, v2, Type::V128, MemFlags::trusted());
        let v4 = rw(s_nb, v3, Type::V128, MemFlags::trusted());
        g.ret(&[v4]);
        let c = g.color();
        for (a, b) in [(0, 1), (0, 2), (1, 2), (0, 3)] { assert_ne!(c.group_of[a], c.group_of[b]); }
        assert_eq!(c.group_of[3], c.group_of[4]);
    }
}
