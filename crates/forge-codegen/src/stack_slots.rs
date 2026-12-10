//! Lifetime-based coloring of local IR [`StackSlot`]s.
//!
//! Assigns non-interfering local stack slots to shared frame color groups so
//! backends lay out one stack region per group instead of one per IR slot.
//!
//! Soundness invariants:
//! * Any slot whose address escapes (passed to a non-`sret`/non-`byref` call,
//!   stored to memory, compared with `icmp`, converted, returned, merged in a
//!   `select` or block parameter with another origin, etc.) is treated as live
//!   from its `StackAddr` through every reachable program point (including
//!   around loops), unless `lifetime_start`/`lifetime_end` markers (lowered
//!   from MIR `StorageLive`/`StorageDead`) bound its lifetime: then it is live
//!   only inside the marked ranges, exactly like a non-escaping slot. A slot
//!   whose markers are malformed (an address use or memory access outside the
//!   marked range, a nested start) keeps the conservative escaped treatment.
//! * Non-escaping slots are tracked with exact forward reachability
//!   (`touched_before`) intersected with backward liveness (`used_after`) over
//!   the full CFG, respecting loop back-edges and unwind edges.
//! * A write kills a slot for backward liveness only when it provably
//!   overwrites every byte `[0, size)` before any read (either a single full
//!   `Store`/`MemOp` or, for `size <= 64`, a set of stores in the same block
//!   covering all bytes before any read or invoking call).
//! * Two slots accessed by the same instruction (e.g. `memcpy(dst, src)` or
//!   `call(sret, byref)`) always interfere.
//! * The stack-protector canary slot, zero-sized slots, and slots unreferenced
//!   in the IR layout are never merged with any other slot.

use forge_ir::analysis::{Cfg, reverse_postorder};
use forge_ir::*;
use smallvec::SmallVec;

/// `FORGE_NO_SLOT_COLOR=1` disables local IR stack-slot lifetime coloring.
pub fn slot_color_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FORGE_NO_SLOT_COLOR").is_none())
}

/// Result of coloring local IR stack slots `0..f.slots.len()`.
#[derive(Clone, Debug)]
pub struct SlotColoring {
    /// Color group index (`0..groups.len()`) for each IR slot `0..f.slots.len()`.
    pub group_of: Vec<u32>,
    /// Required `(size, align)` for each color group.
    pub groups: Vec<(u32, u32)>,
}

impl SlotColoring {
    fn identity(slot_size: &[u32], slot_align: &[u32]) -> Self {
        let n = slot_size.len();
        SlotColoring {
            group_of: (0..n as u32).collect(),
            groups: slot_size.iter().copied().zip(slot_align.iter().copied()).collect(),
        }
    }
}

const MAX_SLOTS: usize = 512;
/// Words of one block-indexed slot bitset (`blocks * ceil(slots / 64)`), at
/// most. Each of the per-block sets (touched, read, killed, in, out) is this
/// size, so the cap bounds the memory of a huge function with many slots; a
/// block count alone would reject a function where the sets stay small.
const MAX_BLOCK_WORDS: usize = 1 << 17;

const ORIG_UNSEEN: u32 = u32::MAX;
const ORIG_NON_SLOT: u32 = u32::MAX - 1;
const ORIG_MULTI: u32 = u32::MAX - 2;

#[derive(Copy, Clone, Debug, Default)]
struct SlotTouch {
    slot: u32,
    read: bool,
    write: bool,
    full_kill: bool,
    /// Constant byte range `[start, end)` written directly to `slot` (for
    /// intra-block full-coverage detection of slots with `size <= 64`).
    write_range: Option<(u8, u8)>,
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
    if !slot_color_enabled()
        || !(2..=MAX_SLOTS).contains(&nslots)
        || f.layout.is_empty()
        || f.blocks.len() * nslots.div_ceil(64) > MAX_BLOCK_WORDS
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
    let order: &[Block] = if rpo.len() == f.layout.len() { &rpo } else { &f.layout };

    let mut prov_settled = false;
    for _round in 0..8 {
        let mut changed = false;
        for &b in order {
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
        if !changed {
            prov_settled = true;
            break;
        }
    }
    if !prov_settled {
        return SlotColoring::identity(slot_size, slot_align);
    }

    // Any unreferenced, zero-size, or canary slot is excluded from sharing.
    let mut active_slots: Vec<usize> = Vec::new();
    let mut slot_to_act = vec![u32::MAX; nslots];
    for s in 0..nslots {
        if !referenced[s] || slot_size[s] == 0 || canary == Some(s as u32) {
            continue;
        }
        slot_to_act[s] = active_slots.len() as u32;
        active_slots.push(s);
    }
    let na = active_slots.len();
    if na < 2 {
        return SlotColoring::identity(slot_size, slot_align);
    }

    // Step 2: Inspect all uses to finalize `escaped` and record per-instruction
    // memory accesses for active slots.
    let mut inst_touches: Vec<SmallVec<[SlotTouch; 2]>> = Vec::new();
    // Lifetime markers per instruction, aligned with `inst_touches`:
    // `(active slot, start)`.
    let mut inst_markers: Vec<SmallVec<[(u32, bool); 2]>> = Vec::new();
    let mut block_touch_range: Vec<(u32, u32)> = vec![(0, 0); f.blocks.len()];
    let mut block_invoking_idx: Vec<u32> = vec![u32::MAX; f.blocks.len()];

    let orig_of = |v: Value, origin: &[u32]| -> Option<u32> {
        let o = origin[f.resolve(v).index()];
        (o < nslots as u32).then_some(o)
    };

    for &b in order {
        let start = inst_touches.len() as u32;
        let invoking = f.invoking_call(b);
        for (idx, &inst) in f.block_insts(b).iter().enumerate() {
            if invoking == Some(inst) {
                block_invoking_idx[b.index()] = idx as u32;
            }
            let mut touches: SmallVec<[SlotTouch; 2]> = SmallVec::new();
            let mut markers: SmallVec<[(u32, bool); 2]> = SmallVec::new();
            let d = *f.inst(inst);
            if let InstData::Lifetime { addr, start } = d
                && let Some(s) = orig_of(addr, &origin)
                && slot_to_act[s as usize] != u32::MAX
            {
                markers.push((slot_to_act[s as usize], start));
            }
            match d {
                InstData::StackAddr { slot, .. } => {
                    // Tracked as an access only if the slot turns out to be
                    // escaped (checked below using `escaped[]`).
                    let s = slot.0;
                    if (s as usize) < nslots && slot_to_act[s as usize] != u32::MAX {
                        touches.push(SlotTouch { slot: s, read: false, write: false, full_kill: false, write_range: None });
                    }
                }
                InstData::Load { addr, .. } | InstData::AtomicLoad { addr, .. } => {
                    if let Some(s) = orig_of(addr, &origin) {
                        touches.push(SlotTouch { slot: s, read: true, write: false, full_kill: false, write_range: None });
                    }
                }
                InstData::Store { value, addr, offset, .. } => {
                    if let Some(sv) = orig_of(value, &origin) {
                        escaped[sv as usize] = true;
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
                        touches.push(SlotTouch { slot: s, read: false, write: true, full_kill, write_range });
                    }
                }
                InstData::AtomicStore { value, addr, .. } => {
                    if let Some(sv) = orig_of(value, &origin) {
                        escaped[sv as usize] = true;
                    }
                    if let Some(s) = orig_of(addr, &origin) {
                        touches.push(SlotTouch { slot: s, read: false, write: true, full_kill: false, write_range: None });
                    }
                }
                InstData::AtomicRmw { addr, value, .. } => {
                    if let Some(sv) = orig_of(value, &origin) {
                        escaped[sv as usize] = true;
                    }
                    if let Some(s) = orig_of(addr, &origin) {
                        touches.push(SlotTouch { slot: s, read: true, write: true, full_kill: false, write_range: None });
                    }
                }
                InstData::AtomicCas { addr, expected, replacement, .. } => {
                    if let Some(sv) = orig_of(expected, &origin) {
                        escaped[sv as usize] = true;
                    }
                    if let Some(sv) = orig_of(replacement, &origin) {
                        escaped[sv as usize] = true;
                    }
                    if let Some(s) = orig_of(addr, &origin) {
                        touches.push(SlotTouch { slot: s, read: true, write: true, full_kill: false, write_range: None });
                    }
                }
                InstData::MemOp { kind, args: [dst, src, len] } => {
                    if let Some(sl) = orig_of(len, &origin) {
                        escaped[sl as usize] = true;
                    }
                    if kind == MemOpKind::Set {
                        if let Some(ss) = orig_of(src, &origin) {
                            escaped[ss as usize] = true;
                        }
                    } else if let Some(ss) = orig_of(src, &origin) {
                        touches.push(SlotTouch { slot: ss, read: true, write: false, full_kill: false, write_range: None });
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
                        touches.push(SlotTouch { slot: sd, read: false, write: true, full_kill, write_range });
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
                                touches.push(SlotTouch { slot: s, read: same_elsewhere, write: true, full_kill: false, write_range: None });
                            }
                            Some(ArgPurpose::ByRef) => {
                                touches.push(SlotTouch { slot: s, read: true, write: true, full_kill: false, write_range: None });
                            }
                            _ => escaped[s as usize] = true,
                        }
                    }
                }
                InstData::CallIndirect { sig, callee, args } => {
                    if let Some(sc) = orig_of(callee, &origin) {
                        escaped[sc as usize] = true;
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
                                touches.push(SlotTouch { slot: s, read: same_elsewhere, write: true, full_kill: false, write_range: None });
                            }
                            Some(ArgPurpose::ByRef) => {
                                touches.push(SlotTouch { slot: s, read: true, write: true, full_kill: false, write_range: None });
                            }
                            _ => escaped[s as usize] = true,
                        }
                    }
                }
                InstData::Unary { op: UnaryOp::NonNull, .. }
                | InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. }
                | InstData::Select { .. }
                | InstData::Jump { .. }
                | InstData::Invoke { .. }
                | InstData::Lifetime { .. } => {}
                InstData::Brif { cond, .. } => {
                    if let Some(s) = orig_of(cond, &origin) {
                        escaped[s as usize] = true;
                    }
                }
                InstData::Switch { arg, .. } => {
                    if let Some(s) = orig_of(arg, &origin) {
                        escaped[s as usize] = true;
                    }
                }
                _ => {
                    f.for_each_arg(inst, |a| {
                        if let Some(s) = orig_of(a, &origin) {
                            escaped[s as usize] = true;
                        }
                    });
                }
            }
            inst_touches.push(touches);
            inst_markers.push(markers);
        }
        block_touch_range[b.index()] = (start, inst_touches.len() as u32);
    }

    // Step 3: Compute forward `touched_in` and backward `read_in` over the CFG.
    let nb = f.blocks.len();
    let w = na.div_ceil(64);
    let set_bit = |bits: &mut [u64], a: usize| bits[a / 64] |= 1u64 << (a % 64);
    let has_bit = |bits: &[u64], a: usize| (bits[a / 64] >> (a % 64)) & 1 != 0;

    // Step 2b: bound escaped slots by their lifetime markers. A slot is
    // marker-bounded when its address escaped but every use of that address
    // and every memory access lies inside a range opened by a start marker and
    // closed by an end marker. Anything malformed keeps the conservative
    // "escaped is live forever" treatment for that slot.
    let mut marker_bounded = vec![false; nslots];
    let mut mlive_in = vec![0u64; nb * w];
    {
        let mut has_start = vec![false; nslots];
        let mut has_end = vec![false; nslots];
        for markers in &inst_markers {
            for &(ai, start) in markers {
                let s = active_slots[ai as usize];
                if start {
                    has_start[s] = true;
                } else {
                    has_end[s] = true;
                }
            }
        }
        let mut cand = vec![false; nslots];
        let mut any_cand = false;
        for &s in &active_slots {
            if escaped[s] && has_start[s] && has_end[s] {
                cand[s] = true;
                any_cand = true;
            }
        }
        if any_cand {
            // Forward dataflow: a start opens the range, an end closes it.
            let mut mlive_out = vec![0u64; nb * w];
            let mut settled = false;
            for _ in 0..64 {
                let mut changed = false;
                for &b in order {
                    let bi = b.index();
                    for k in 0..w {
                        let mut lin = 0u64;
                        for &p in cfg.preds(b) {
                            lin |= mlive_out[p.index() * w + k];
                        }
                        if lin != mlive_in[bi * w + k] {
                            mlive_in[bi * w + k] = lin;
                            changed = true;
                        }
                        let mut lout = lin;
                        for markers in &inst_markers[block_touch_range[bi].0 as usize..block_touch_range[bi].1 as usize] {
                            for &(ai, start) in markers {
                                if !cand[active_slots[ai as usize]] {
                                    continue;
                                }
                                if start {
                                    lout |= 1u64 << (ai as usize % 64);
                                } else {
                                    lout &= !(1u64 << (ai as usize % 64));
                                }
                            }
                        }
                        if lout != mlive_out[bi * w + k] {
                            mlive_out[bi * w + k] = lout;
                            changed = true;
                        }
                    }
                }
                if !changed {
                    settled = true;
                    break;
                }
            }
            if settled {
                let mut reachable = vec![false; nb];
                if let Some(entry) = f.entry_block() {
                    let mut stack = vec![entry];
                    reachable[entry.index()] = true;
                    while let Some(b) = stack.pop() {
                        for &s in cfg.succs(b) {
                            if !reachable[s.index()] {
                                reachable[s.index()] = true;
                                stack.push(s);
                            }
                        }
                    }
                }
                let mut bad = vec![false; nslots];
                let mut live = vec![0u64; w];
                for &b in order {
                    let bi = b.index();
                    if !reachable[bi] {
                        continue;
                    }
                    live.copy_from_slice(&mlive_in[bi * w..(bi + 1) * w]);
                    for (rel, &inst) in f.block_insts(b).iter().enumerate() {
                        for &(ai, start) in &inst_markers[block_touch_range[bi].0 as usize + rel] {
                            let s = active_slots[ai as usize];
                            if !cand[s] {
                                continue;
                            }
                            if start {
                                if has_bit(&live, ai as usize) {
                                    bad[s] = true;
                                }
                                set_bit(&mut live, ai as usize);
                            } else {
                                live[ai as usize / 64] &= !(1u64 << (ai as usize % 64));
                            }
                        }
                        for t in &inst_touches[block_touch_range[bi].0 as usize + rel] {
                            let s = t.slot as usize;
                            if cand[s] && (t.read || t.write) && !has_bit(&live, slot_to_act[s] as usize) {
                                bad[s] = true;
                            }
                        }
                        if !matches!(*f.inst(inst), InstData::Lifetime { .. }) {
                            f.for_each_arg(inst, |v| {
                                if let Some(o) = orig_of(v, &origin) {
                                    let s = o as usize;
                                    if cand[s] && !has_bit(&live, slot_to_act[s] as usize) {
                                        bad[s] = true;
                                    }
                                }
                            });
                        }
                    }
                }
                for s in 0..nslots {
                    marker_bounded[s] = cand[s] && !bad[s];
                }
            }
        }
    }

    // A marker-bounded slot's address may still be captured (call argument,
    // store); give every instruction that uses it an explicit read+write
    // touch so it conflicts with whatever is live there instead of pinning
    // the slot live for the rest of the function.
    for &b in order {
        let ts = block_touch_range[b.index()].0 as usize;
        for (rel, &inst) in f.block_insts(b).iter().enumerate() {
            let mut extra: SmallVec<[u32; 2]> = SmallVec::new();
            f.for_each_arg(inst, |v| {
                if let Some(o) = orig_of(v, &origin)
                    && marker_bounded[o as usize]
                    && !extra.contains(&o)
                {
                    extra.push(o);
                }
            });
            for s in extra {
                inst_touches[ts + rel].push(SlotTouch {
                    slot: s,
                    read: true,
                    write: true,
                    full_kill: false,
                    write_range: None,
                });
            }
        }
    }

    let mut escaped_mask = vec![0u64; w];
    let mut bounded_mask = vec![0u64; w];
    for (ai, &s) in active_slots.iter().enumerate() {
        if marker_bounded[s] {
            set_bit(&mut bounded_mask, ai);
        } else if escaped[s] {
            set_bit(&mut escaped_mask, ai);
        }
    }

    // Per-block summaries:
    // - `touch_gen`: slots accessed in `b` (for escaped slots: `StackAddr` or
    //   any access; for non-escaping slots: any read or write).
    // - `read_gen`: non-escaping slots read (or partially accessed) before a full kill.
    // - `full_kill`: non-escaping slots provably overwritten in full before any read
    //   and before `invoking_call(b)`.
    // - `first_kill_pos`: instruction index within `b` of the first write of a
    //   `full_kill` slot (used during the intra-block backward walk).
    let mut touch_gen = vec![0u64; nb * w];
    let mut read_gen = vec![0u64; nb * w];
    let mut full_kill = vec![0u64; nb * w];
    let mut block_first_kill: Vec<SmallVec<[(u32, u32); 4]>> = vec![SmallVec::new(); nb];
    let mut byte_mask = vec![0u64; na];
    let mut first_write_idx = vec![u32::MAX; na];

    for &b in order {
        let bi = b.index();
        let (ts, te) = block_touch_range[bi];
        let inv_idx = block_invoking_idx[bi];
        byte_mask.fill(0);
        first_write_idx.fill(u32::MAX);
        let tg = &mut touch_gen[bi * w..(bi + 1) * w];
        let rg = &mut read_gen[bi * w..(bi + 1) * w];
        let fk = &mut full_kill[bi * w..(bi + 1) * w];

        for (rel, touches) in inst_touches[ts as usize..te as usize].iter().enumerate() {
            let before_invoke = (rel as u32) < inv_idx;
            for &(ai, _) in &inst_markers[ts as usize + rel] {
                if marker_bounded[active_slots[ai as usize]] {
                    set_bit(fk, ai as usize);
                }
            }
            for t in touches {
                let ai = slot_to_act[t.slot as usize] as usize;
                if ai == u32::MAX as usize {
                    continue;
                }
                let is_esc = escaped[t.slot as usize] && !marker_bounded[t.slot as usize];
                if is_esc {
                    // Escaped slot starts being live at StackAddr or any access.
                    set_bit(tg, ai);
                    continue;
                }
                if !t.read && !t.write {
                    // Pure StackAddr of a non-escaping slot does not touch memory.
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
    let mut fwd_settled = false;
    for _ in 0..32 {
        let mut changed = false;
        for &b in order {
            let bi = b.index();
            for k in 0..w {
                let mut tin = touched_in[bi * w + k];
                for &p in cfg.preds(b) {
                    tin |= touched_out[p.index() * w + k];
                }
                if tin != touched_in[bi * w + k] {
                    touched_in[bi * w + k] = tin;
                    changed = true;
                }
                let tout = tin | touch_gen[bi * w + k];
                if tout != touched_out[bi * w + k] {
                    touched_out[bi * w + k] = tout;
                    changed = true;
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
    let mut settled = false;
    for _ in 0..32 {
        let mut changed = false;
        for &b in order.iter().rev() {
            let bi = b.index();
            for k in 0..w {
                let mut rout = 0u64;
                for &s in cfg.succs(b) {
                    rout |= read_in[s.index() * w + k];
                }
                let rin = read_gen[bi * w + k] | (rout & !full_kill[bi * w + k]);
                if rin != read_in[bi * w + k] {
                    read_in[bi * w + k] = rin;
                    changed = true;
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
    let mut cur_mlive = vec![0u64; w];
    let mut mlive_after: Vec<u64> = Vec::new();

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
        mlive_after.clear();
        mlive_after.reserve(ninst * w);
        cur_touched.copy_from_slice(&touched_in[bi * w..(bi + 1) * w]);
        cur_mlive.copy_from_slice(&mlive_in[bi * w..(bi + 1) * w]);
        for (rel, touches) in inst_touches[ts as usize..te as usize].iter().enumerate() {
            fwd_state.extend_from_slice(&cur_touched);
            for &(ai, start) in &inst_markers[ts as usize + rel] {
                if start {
                    set_bit(&mut cur_mlive, ai as usize);
                } else {
                    cur_mlive[ai as usize / 64] &= !(1u64 << (ai as usize % 64));
                }
            }
            mlive_after.extend_from_slice(&cur_mlive);
            for t in touches {
                let ai = slot_to_act[t.slot as usize] as usize;
                if ai == u32::MAX as usize {
                    continue;
                }
                if (escaped[t.slot as usize] && !marker_bounded[t.slot as usize]) || t.read || t.write {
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

        for rel in (0..ninst).rev() {
            let touches = &inst_touches[ts as usize + rel];
            let markers = &inst_markers[ts as usize + rel];
            if touches.is_empty() && markers.is_empty() {
                continue;
            }
            let tb = &fwd_state[rel * w..(rel + 1) * w];
            let ml = &mlive_after[rel * w..(rel + 1) * w];
            for k in 0..w {
                // Live right AFTER this instruction (for escaped slots, once
                // touched before or at this instruction, always live, unless
                // their lifetime markers bound them).
                live_now[k] = (tb[k] & live_read[k]) | (tb[k] & escaped_mask[k]) | (ml[k] & bounded_mask[k]);
            }
            // A start makes the slot live: it conflicts with everything live
            // right after it.
            for &(ai, start) in markers {
                if !start || !marker_bounded[active_slots[ai as usize]] {
                    continue;
                }
                let ai = ai as usize;
                for k in 0..w {
                    interfere[ai * w + k] |= live_now[k];
                }
            }

            // Collect active slots touched by this instruction.
            let mut inst_slots: SmallVec<[usize; 4]> = SmallVec::new();
            for t in touches {
                let ai = slot_to_act[t.slot as usize] as usize;
                if ai == u32::MAX as usize {
                    continue;
                }
                let is_esc = escaped[t.slot as usize] && !marker_bounded[t.slot as usize];
                if !is_esc && !t.read && !t.write {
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
                if t.write && !t.read && t.full_kill && before_invoke {
                    live_read[ai / 64] &= !(1u64 << (ai % 64));
                }
            }
            for &(ai, kill_rel) in &block_first_kill[bi] {
                if kill_rel == rel as u32 {
                    live_read[ai as usize / 64] &= !(1u64 << (ai as usize % 64));
                }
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
            // Both markers end the backward lifetime: reads after a range must
            // not make the slot live before it.
            for &(ai, _) in markers {
                if marker_bounded[active_slots[ai as usize]] {
                    let ai = ai as usize;
                    live_read[ai / 64] &= !(1u64 << (ai % 64));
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

    fn make_decls() -> ModuleDecls {
        ModuleDecls::default()
    }

    #[test]
    fn disjoint_same_block_slots_share_one_group() {
        let mut f = Function::new("disjoint", Signature::new(&[], &[Type::I64]));
        let s0 = f.create_stack_slot(16, 8);
        let s1 = f.create_stack_slot(16, 8);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        b.switch_to_block(entry);
        let p0 = b.stack_addr(s0, 0);
        let c1 = b.iconst(Type::I64, 11);
        b.store(MemFlags::trusted(), c1, p0, 0);
        let v0 = b.load(Type::I64, MemFlags::trusted(), p0, 0);
        let p1 = b.stack_addr(s1, 0);
        let c2 = b.iconst(Type::I64, 22);
        b.store(MemFlags::trusted(), c2, p1, 0);
        let v1 = b.load(Type::I64, MemFlags::trusted(), p1, 0);
        let sum = b.iadd(v0, v1);
        b.ret(&[sum]);

        let c = color_stack_slots(&f, &make_decls(), None, &[16, 16], &[8, 8]);
        assert_eq!(c.groups.len(), 1);
        assert_eq!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn disjoint_slots_in_a_function_with_more_blocks_than_the_old_cap_share() {
        // The per-block slot bitsets are one word per block here: a long
        // chain of blocks with two slots stays far inside the word budget,
        // where a flat block-count cap gave every slot its own group.
        let mut f = Function::new("many_blocks", Signature::new(&[], &[Type::I64]));
        let s0 = f.create_stack_slot(8, 8);
        let s1 = f.create_stack_slot(8, 8);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        b.switch_to_block(entry);
        let p0 = b.stack_addr(s0, 0);
        let c1 = b.iconst(Type::I64, 11);
        b.store(MemFlags::trusted(), c1, p0, 0);
        let v0 = b.load(Type::I64, MemFlags::trusted(), p0, 0);
        let n: usize = 2100;
        let chain: Vec<Block> = (0..n).map(|_| b.create_block()).collect();
        b.jump(chain[0], &[]);
        for i in 0..n - 1 {
            b.switch_to_block(chain[i]);
            b.jump(chain[i + 1], &[]);
        }
        b.switch_to_block(chain[n - 1]);
        let p1 = b.stack_addr(s1, 0);
        let c2 = b.iconst(Type::I64, 22);
        b.store(MemFlags::trusted(), c2, p1, 0);
        let v1 = b.load(Type::I64, MemFlags::trusted(), p1, 0);
        let sum = b.iadd(v0, v1);
        b.ret(&[sum]);

        let c = color_stack_slots(&f, &make_decls(), None, &[8, 8], &[8, 8]);
        assert_eq!(c.groups.len(), 1);
        assert_eq!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn overlapping_same_block_slots_do_not_share() {
        let mut f = Function::new("overlap", Signature::new(&[], &[Type::I64]));
        let s0 = f.create_stack_slot(8, 8);
        let s1 = f.create_stack_slot(8, 8);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        b.switch_to_block(entry);
        let p0 = b.stack_addr(s0, 0);
        let p1 = b.stack_addr(s1, 0);
        let c1 = b.iconst(Type::I64, 11);
        let c2 = b.iconst(Type::I64, 22);
        b.store(MemFlags::trusted(), c1, p0, 0);
        b.store(MemFlags::trusted(), c2, p1, 0);
        let v0 = b.load(Type::I64, MemFlags::trusted(), p0, 0);
        let v1 = b.load(Type::I64, MemFlags::trusted(), p1, 0);
        let sum = b.iadd(v0, v1);
        b.ret(&[sum]);

        let c = color_stack_slots(&f, &make_decls(), None, &[8, 8], &[8, 8]);
        assert_eq!(c.groups.len(), 2);
        assert_ne!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn loop_carried_slot_does_not_share_with_loop_local_slot() {
        let mut f = Function::new("loop_carry", Signature::new(&[Type::I64], &[Type::I64]));
        let s0 = f.create_stack_slot(8, 8);
        let s1 = f.create_stack_slot(8, 8);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        let n = b.append_block_param(entry, Type::I64);
        let header = b.create_block();
        let i = b.append_block_param(header, Type::I64);
        let exit = b.create_block();

        b.switch_to_block(entry);
        let p0 = b.stack_addr(s0, 0);
        let zero = b.iconst(Type::I64, 0);
        b.store(MemFlags::trusted(), zero, p0, 0);
        b.jump(header, &[zero]);

        b.switch_to_block(header);
        // s1 is written while s0 is live across the loop back-edge.
        let acc = b.load(Type::I64, MemFlags::trusted(), p0, 0);
        let next_acc = b.iadd(acc, i);
        b.store(MemFlags::trusted(), next_acc, p0, 0);
        let p1 = b.stack_addr(s1, 0);
        b.store(MemFlags::trusted(), i, p1, 0);
        let tmp = b.load(Type::I64, MemFlags::trusted(), p1, 0);
        let one = b.iconst(Type::I64, 1);
        let next_i = b.iadd(tmp, one);
        let cond = b.icmp(IntCC::Ult, next_i, n);
        b.brif(cond, header, &[next_i], exit, &[]);

        b.switch_to_block(exit);
        let res = b.load(Type::I64, MemFlags::trusted(), p0, 0);
        b.ret(&[res]);

        let c = color_stack_slots(&f, &make_decls(), None, &[8, 8], &[8, 8]);
        assert_eq!(c.groups.len(), 2);
        assert_ne!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn escaped_slot_held_across_call_does_not_share() {
        let mut decls = ModuleDecls::default();
        let ext_fn = decls.declare_func("ext_capture", Signature::new(&[Type::I64], &[]), Linkage::Import);
        let ext_use = decls.declare_func("ext_use", Signature::new(&[], &[Type::I64]), Linkage::Import);

        let mut f = Function::new("escaped", Signature::new(&[], &[Type::I64]));
        let s0 = f.create_stack_slot(8, 8);
        let s1 = f.create_stack_slot(8, 8);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        b.switch_to_block(entry);
        let p0 = b.stack_addr(s0, 0);
        let c1 = b.iconst(Type::I64, 42);
        b.store(MemFlags::trusted(), c1, p0, 0);
        b.call(ext_fn, &[p0], &[]);
        // s1 is non-escaping, used after ext_capture(p0) and before ext_use()
        let p1 = b.stack_addr(s1, 0);
        let c2 = b.iconst(Type::I64, 99);
        b.store(MemFlags::trusted(), c2, p1, 0);
        let v1 = b.load(Type::I64, MemFlags::trusted(), p1, 0);
        let call_i = b.call(ext_use, &[], &[Type::I64]);
        let r0 = b.func.first_result(call_i);
        let sum = b.iadd(v1, r0);
        b.ret(&[sum]);

        let c = color_stack_slots(&f, &decls, None, &[8, 8], &[8, 8]);
        assert_eq!(c.groups.len(), 2);
        assert_ne!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn pointer_comparison_escapes_slots() {
        let mut f = Function::new("ptr_cmp", Signature::new(&[], &[Type::I8]));
        let s0 = f.create_stack_slot(8, 8);
        let s1 = f.create_stack_slot(8, 8);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        b.switch_to_block(entry);
        let p0 = b.stack_addr(s0, 0);
        let p1 = b.stack_addr(s1, 0);
        let eq = b.icmp(IntCC::Eq, p0, p1);
        b.ret(&[eq]);

        let c = color_stack_slots(&f, &make_decls(), None, &[8, 8], &[8, 8]);
        assert_eq!(c.groups.len(), 2);
        assert_ne!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn disjoint_full_killed_slots_inside_loop_share() {
        let mut f = Function::new("loop_disjoint", Signature::new(&[Type::I64], &[Type::I64]));
        let s0 = f.create_stack_slot(16, 8);
        let s1 = f.create_stack_slot(16, 8);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        let n = b.append_block_param(entry, Type::I64);
        let header = b.create_block();
        let i = b.append_block_param(header, Type::I64);
        let acc = b.append_block_param(header, Type::I64);
        let exit = b.create_block();
        let out = b.append_block_param(exit, Type::I64);

        b.switch_to_block(entry);
        let zero = b.iconst(Type::I64, 0);
        b.jump(header, &[zero, zero]);

        b.switch_to_block(header);
        // Full 16-byte init of s0 (two 8-byte stores covering [0..16))
        let p0 = b.stack_addr(s0, 0);
        b.store(MemFlags::trusted(), i, p0, 0);
        b.store(MemFlags::trusted(), acc, p0, 8);
        let a0 = b.load(Type::I64, MemFlags::trusted(), p0, 0);
        let a1 = b.load(Type::I64, MemFlags::trusted(), p0, 8);
        let t0 = b.iadd(a0, a1);
        // Full 16-byte init of s1 (two 8-byte stores covering [0..16))
        let p1 = b.stack_addr(s1, 0);
        b.store(MemFlags::trusted(), t0, p1, 0);
        b.store(MemFlags::trusted(), i, p1, 8);
        let b0 = b.load(Type::I64, MemFlags::trusted(), p1, 0);
        let b1 = b.load(Type::I64, MemFlags::trusted(), p1, 8);
        let next_acc = b.iadd(b0, b1);
        let one = b.iconst(Type::I64, 1);
        let next_i = b.iadd(i, one);
        let cond = b.icmp(IntCC::Ult, next_i, n);
        b.brif(cond, header, &[next_i, next_acc], exit, &[next_acc]);

        b.switch_to_block(exit);
        b.ret(&[out]);

        let c = color_stack_slots(&f, &make_decls(), None, &[16, 16], &[8, 8]);
        assert_eq!(c.groups.len(), 1);
        assert_eq!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn alignment_preserved_when_merging_disjoint_slots() {
        let mut f = Function::new("align_merge", Signature::new(&[], &[Type::I64]));
        let s0 = f.create_stack_slot(16, 4);
        let s1 = f.create_stack_slot(16, 16);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        b.switch_to_block(entry);
        let p0 = b.stack_addr(s0, 0);
        let c1 = b.iconst(Type::I64, 1);
        b.store(MemFlags::trusted(), c1, p0, 0);
        let v0 = b.load(Type::I64, MemFlags::trusted(), p0, 0);
        let p1 = b.stack_addr(s1, 0);
        let c2 = b.iconst(Type::I64, 2);
        b.store(MemFlags::trusted(), c2, p1, 0);
        let v1 = b.load(Type::I64, MemFlags::trusted(), p1, 0);
        let sum = b.iadd(v0, v1);
        b.ret(&[sum]);

        let c = color_stack_slots(&f, &make_decls(), None, &[16, 16], &[4, 16]);
        assert_eq!(c.groups.len(), 1);
        assert_eq!(c.groups[0], (16, 16));
    }

    #[test]
    fn same_instruction_memcpy_slots_do_not_share() {
        let mut f = Function::new("memcpy_overlap", Signature::new(&[], &[Type::I64]));
        let s0 = f.create_stack_slot(16, 8);
        let s1 = f.create_stack_slot(16, 8);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        b.switch_to_block(entry);
        let p0 = b.stack_addr(s0, 0);
        let p1 = b.stack_addr(s1, 0);
        let c1 = b.iconst(Type::I64, 7);
        b.store(MemFlags::trusted(), c1, p0, 0);
        let len = b.iconst(Type::I64, 16);
        b.memop(MemOpKind::Copy, p1, p0, len);
        let v1 = b.load(Type::I64, MemFlags::trusted(), p1, 0);
        b.ret(&[v1]);

        let c = color_stack_slots(&f, &make_decls(), None, &[16, 16], &[8, 8]);
        assert_eq!(c.groups.len(), 2);
        assert_ne!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn sret_nocapture_disjoint_slots_share() {
        let mut decls = ModuleDecls::default();
        let mut sig = Signature::new(&[], &[]);
        sig.params.push(AbiParam { ty: Type::I64, purpose: ArgPurpose::StructReturn, ..AbiParam::new(Type::I64) });
        let make_pair = decls.declare_func("make_pair", sig, Linkage::Import);

        let mut f = Function::new("sret_disjoint", Signature::new(&[], &[Type::I64]));
        let s0 = f.create_stack_slot(24, 8);
        let s1 = f.create_stack_slot(24, 8);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        b.switch_to_block(entry);
        let p0 = b.stack_addr(s0, 0);
        b.call(make_pair, &[p0], &[]);
        let v0 = b.load(Type::I64, MemFlags::trusted(), p0, 0);
        let p1 = b.stack_addr(s1, 0);
        b.call(make_pair, &[p1], &[]);
        let v1 = b.load(Type::I64, MemFlags::trusted(), p1, 0);
        let sum = b.iadd(v0, v1);
        b.ret(&[sum]);

        let c = color_stack_slots(&f, &decls, None, &[24, 24], &[8, 8]);
        assert_eq!(c.groups.len(), 1);
        assert_eq!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn forward_dataflow_unconverged_reverse_chain_does_not_merge() {
        let mut decls = ModuleDecls::default();
        let escape_fn = decls.declare_func("escape_ptr", Signature::new(&[Type::I64], &[]), Linkage::Import);
        let h_fn = decls.declare_func("h", Signature::new(&[], &[Type::I64]), Linkage::Import);

        let mut f = Function::new("rev_chain_unconverged", Signature::new(&[], &[Type::I64]));
        let s_a = f.create_stack_slot(8, 8);
        let s_c = f.create_stack_slot(8, 8);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);

        // Create entry, an unreachable block (forcing `order` to fall back to `f.layout`),
        // and 40 blocks laid out in reverse execution order: entry -> chain[39] -> ... -> chain[0].
        let entry = b.create_block();
        let dead = b.create_block();
        let chain: Vec<Block> = (0..40).map(|_| b.create_block()).collect();

        b.switch_to_block(entry);
        let p_a = b.stack_addr(s_a, 0);
        let c1 = b.iconst(Type::I64, 42);
        b.store(MemFlags::trusted(), c1, p_a, 0);
        b.call(escape_fn, &[p_a], &[]);
        b.jump(chain[39], &[]);

        b.switch_to_block(dead);
        let zero = b.iconst(Type::I64, 0);
        b.ret(&[zero]);

        for i in (1..40).rev() {
            b.switch_to_block(chain[i]);
            b.jump(chain[i - 1], &[]);
        }

        b.switch_to_block(chain[0]);
        let p_c = b.stack_addr(s_c, 0);
        let c2 = b.iconst(Type::I64, 99);
        b.store(MemFlags::trusted(), c2, p_c, 0);
        let v_c = b.load(Type::I64, MemFlags::trusted(), p_c, 0);
        let call_h = b.call(h_fn, &[], &[Type::I64]);
        let r_h = b.func.first_result(call_h);
        let sum = b.iadd(v_c, r_h);
        b.ret(&[sum]);

        let c = color_stack_slots(&f, &decls, None, &[8, 8], &[8, 8]);
        assert_ne!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn sret_does_not_full_kill_preserved_tail_bytes() {
        let mut decls = ModuleDecls::default();
        let mut sig = Signature::new(&[], &[]);
        sig.params.push(AbiParam { ty: Type::I64, purpose: ArgPurpose::StructReturn, ..AbiParam::new(Type::I64) });
        let make8 = decls.declare_func("make8", sig, Linkage::Import);

        let mut f = Function::new("sret_partial_preserve", Signature::new(&[], &[Type::I64]));
        let big = f.create_stack_slot(16, 8);
        let tmp = f.create_stack_slot(16, 8);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        b.switch_to_block(entry);

        let p_big = b.stack_addr(big, 0);
        let c1 = b.iconst(Type::I64, 0x1111);
        b.store(MemFlags::trusted(), c1, p_big, 8);

        let p_tmp = b.stack_addr(tmp, 0);
        let c2 = b.iconst(Type::I64, 0x2222);
        b.store(MemFlags::trusted(), c2, p_tmp, 0);
        let v_tmp = b.load(Type::I64, MemFlags::trusted(), p_tmp, 0);

        b.call(make8, &[p_big], &[]);
        let v_big_tail = b.load(Type::I64, MemFlags::trusted(), p_big, 8);
        let sum = b.iadd(v_tmp, v_big_tail);
        b.ret(&[sum]);

        let c = color_stack_slots(&f, &decls, None, &[16, 16], &[8, 8]);
        assert_ne!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn provenance_unconverged_nonnull_chain_does_not_merge() {
        let mut f = Function::new("prov_unconverged", Signature::new(&[], &[Type::I64]));
        let s_a = f.create_stack_slot(8, 8);
        let s_c = f.create_stack_slot(8, 8);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);

        // Create entry, an unreachable block (forcing `order` to fall back to `f.layout`),
        // and 16 blocks laid out in reverse execution order: entry -> chain[15] -> ... -> chain[0].
        // Each block wraps the pointer to `s_a` in `UnaryOp::NonNull`, requiring >8 provenance
        // propagation rounds to reach `chain[0]`.
        let entry = b.create_block();
        let dead = b.create_block();
        let chain: Vec<Block> = (0..16).map(|_| b.create_block()).collect();

        b.switch_to_block(entry);
        let p_a = b.stack_addr(s_a, 0);
        let c1 = b.iconst(Type::I64, 42);
        b.store(MemFlags::trusted(), c1, p_a, 0);
        b.jump(chain[15], &[]);

        b.switch_to_block(dead);
        let zero = b.iconst(Type::I64, 0);
        b.ret(&[zero]);

        let mut p = p_a;
        for i in (1..16).rev() {
            b.switch_to_block(chain[i]);
            p = b.unary(UnaryOp::NonNull, Type::I64, p);
            b.jump(chain[i - 1], &[]);
        }

        b.switch_to_block(chain[0]);
        p = b.unary(UnaryOp::NonNull, Type::I64, p);
        let p_c = b.stack_addr(s_c, 0);
        let c2 = b.iconst(Type::I64, 99);
        b.store(MemFlags::trusted(), c2, p_c, 0);
        let v_c = b.load(Type::I64, MemFlags::trusted(), p_c, 0);
        let v_a = b.load(Type::I64, MemFlags::trusted(), p, 0);
        let sum = b.iadd(v_c, v_a);
        b.ret(&[sum]);

        let c = color_stack_slots(&f, &make_decls(), None, &[8, 8], &[8, 8]);
        assert_ne!(c.group_of[0], c.group_of[1]);
    }
    use forge_interp::{Interpreter, Val};
    use forge_ir::parse::parse_module;

    /// Interprets the function `name` of `m`. Each imported function is served
    /// by a host that fills the eight bytes at its first pointer argument with
    /// a pattern derived from a per-import call counter, so bytes left behind
    /// by a wrongly shared slot change the result.
    fn run_hosts(m: &Module, name: &str, args: &[Val]) -> Vec<Val> {
        let mut it = Interpreter::new(m);
        for d in &m.decls.funcs {
            if d.linkage != Linkage::Import {
                continue;
            }
            let import = d.name.clone();
            let mut calls = 0u64;
            it.register_host(&import, move |mem, args| {
                calls += 1;
                if let Some(&p) = args.first() {
                    let addr = p.as_u64();
                    if let Ok(bytes) = mem.slice_mut(addr, 8) {
                        for (i, byte) in bytes.iter_mut().enumerate() {
                            *byte = (calls.wrapping_mul(37).wrapping_add(i as u64 * 11)) as u8;
                        }
                    }
                }
                Ok(vec![])
            });
        }
        it.call(name, args).unwrap_or_else(|e| panic!("{e:?}"))
    }

    /// Colors the parsed function `name` and checks with the interpreter that
    /// rewriting every stack address to its group's representative slot does
    /// not change the result: a color group must never be observable.
    fn check_coloring_sound(m: &Module, name: &str, args: &[Val]) -> SlotColoring {
        let f = m.defined_funcs().find(|(_, f)| f.name == name).map(|(_, f)| f.clone()).unwrap();
        let sizes: Vec<u32> = f.slots.iter().map(|s| s.size).collect();
        let aligns: Vec<u32> = f.slots.iter().map(|s| s.align).collect();
        let c = color_stack_slots(&f, &m.decls, None, &sizes, &aligns);

        let want = run_hosts(m, name, args);

        let mut aliased = m.clone();
        let id = aliased.decls.func_by_name(name).unwrap();
        let mut g = aliased.bodies[id.index()].take().unwrap();
        let mut rep = vec![u32::MAX; c.groups.len()];
        for (s, &group) in c.group_of.iter().enumerate() {
            let gi = group as usize;
            if rep[gi] == u32::MAX || (s as u32) < rep[gi] {
                rep[gi] = s as u32;
            }
        }
        for gi in 0..c.groups.len() {
            let r = rep[gi] as usize;
            g.slots[r].size = c.groups[gi].0;
            g.slots[r].align = c.groups[gi].1;
        }
        let slot_rep: Vec<usize> = (0..g.slots.len()).map(|s| rep[c.group_of[s] as usize] as usize).collect();
        for d in &mut g.insts {
            if let InstData::StackAddr { slot, .. } = d {
                *slot = StackSlot::new(slot_rep[slot.index()]);
            }
        }
        aliased.bodies[id.index()] = Some(g);
        assert_eq!(want, run_hosts(&aliased, name, args), "slot coloring changed the interpreted result");
        c
    }

    #[test]
    fn marked_escaped_slots_with_disjoint_ranges_share() {
        let src = r#"
decl @use_buf(i64) import
func @two_ranges() -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0:
  v0 = stack_addr ss0
  lifetime_start v0
  call @use_buf(v0)
  v1 = load.i64 v0
  lifetime_end v0
  v2 = stack_addr ss1
  lifetime_start v2
  call @use_buf(v2)
  v3 = load.i64 v2
  lifetime_end v2
  v4 = iadd v1, v3
  return v4
}
"#;
        let m = parse_module(src).unwrap();
        let c = check_coloring_sound(&m, "two_ranges", &[]);
        assert_eq!(c.groups.len(), 1, "disjoint marked ranges must share one group");
        assert_eq!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn issue_189_sequential_4096_byte_buffers_share_one_group() {
        // The repro from #189: two sequential `[u8; 4096]` buffers whose
        // pointers are passed to an external function reserve 8192 bytes
        // without lifetime markers and 4096 with them.
        let src = r#"
decl @use_buf(i64) import
func @sequential_buffers() -> i64 export {
  ss0 = slot 4096 align 16
  ss1 = slot 4096 align 16
block0:
  v0 = stack_addr ss0
  lifetime_start v0
  call @use_buf(v0)
  v1 = load.i64 v0
  lifetime_end v0
  v2 = stack_addr ss1
  lifetime_start v2
  call @use_buf(v2)
  v3 = load.i64 v2
  lifetime_end v2
  v4 = iadd v1, v3
  return v4
}
"#;
        let m = parse_module(src).unwrap();
        let c = check_coloring_sound(&m, "sequential_buffers", &[]);
        assert_eq!(c.groups, vec![(4096, 16)], "both buffers must share one 4096-byte group");
    }

    #[test]
    fn marked_escaped_slots_with_overlapping_ranges_do_not_share() {
        let src = r#"
decl @use_buf(i64) import
func @overlap() -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0:
  v0 = stack_addr ss0
  lifetime_start v0
  call @use_buf(v0)
  v2 = stack_addr ss1
  lifetime_start v2
  call @use_buf(v2)
  v1 = load.i64 v0
  v3 = load.i64 v2
  lifetime_end v0
  lifetime_end v2
  v4 = iadd v1, v3
  return v4
}
"#;
        let m = parse_module(src).unwrap();
        let c = check_coloring_sound(&m, "overlap", &[]);
        assert_eq!(c.groups.len(), 2, "overlapping marked ranges must not share");
        assert_ne!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn marked_loop_carried_slot_does_not_share_with_loop_local() {
        let src = r#"
decl @use_buf(i64) import
func @loop_marked(i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(v0: i64):
  p0 = stack_addr ss0
  lifetime_start p0
  zero = iconst.i64 0
  store zero, p0
  jump block1(v0)
block1(v1: i64):
  p1 = stack_addr ss1
  lifetime_start p1
  store v1, p1
  t = load.i64 p1
  lifetime_end p1
  acc = load.i64 p0
  next = iadd acc, t
  store next, p0
  one = iconst.i64 1
  i2 = isub v1, one
  cond = icmp ugt i2, zero
  brif cond, block1(i2), block2
block2:
  res = load.i64 p0
  lifetime_end p0
  return res
}
"#;
        let m = parse_module(src).unwrap();
        let c = check_coloring_sound(&m, "loop_marked", &[Val::i64(5)]);
        assert_eq!(c.groups.len(), 2, "a loop-carried marked slot must not share with a loop-local one");
        assert_ne!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn access_outside_marked_range_keeps_escaped_treatment() {
        let src = r#"
decl @use_buf(i64) import
func @outside() -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0:
  v0 = stack_addr ss0
  lifetime_start v0
  call @use_buf(v0)
  lifetime_end v0
  call @use_buf(v0)
  v1 = load.i64 v0
  v2 = stack_addr ss1
  lifetime_start v2
  call @use_buf(v2)
  v3 = load.i64 v2
  lifetime_end v2
  v4 = iadd v1, v3
  return v4
}
"#;
        let m = parse_module(src).unwrap();
        let c = check_coloring_sound(&m, "outside", &[]);
        assert_eq!(c.groups.len(), 2, "a use outside the marked range must keep the slot live forever");
        assert_ne!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn marked_escaped_slot_shares_with_non_escaped_slot() {
        let src = r#"
decl @use_buf(i64) import
func @mixed() -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0:
  v0 = stack_addr ss0
  lifetime_start v0
  call @use_buf(v0)
  v1 = load.i64 v0
  lifetime_end v0
  v2 = stack_addr ss1
  c = iconst.i64 5
  store c, v2
  v3 = load.i64 v2
  v4 = iadd v1, v3
  return v4
}
"#;
        let m = parse_module(src).unwrap();
        let c = check_coloring_sound(&m, "mixed", &[]);
        assert_eq!(c.groups.len(), 1);
    }

    #[test]
    fn marked_slot_without_end_marker_does_not_share() {
        let src = r#"
decl @use_buf(i64) import
func @open_ended() -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0:
  v0 = stack_addr ss0
  lifetime_start v0
  call @use_buf(v0)
  v1 = load.i64 v0
  v2 = stack_addr ss1
  call @use_buf(v2)
  v3 = load.i64 v2
  v4 = iadd v1, v3
  return v4
}
"#;
        let m = parse_module(src).unwrap();
        let c = check_coloring_sound(&m, "open_ended", &[]);
        assert_eq!(c.groups.len(), 2);
    }
}
