//! Wide loads assembled from adjacent narrower ones: vectors of 16 bytes
//! here, integers in [`join_bytes`].
//!
//! ```text
//! a = load.i64 p               v = load.v128 p
//! b = load.i64 p+8        =>   (the word copy dies when the slot has no
//! store a, ss                   other reader)
//! store b, ss+8
//! v = load.v128 ss
//! ```
//! An unaligned vector load (`vld1q_u8`, `_mm_loadu_si128`: a
//! `read_unaligned`) can reach the backend as a two-word copy into the
//! vector's slot followed by the load of the slot. Left alone, each load
//! costs two stores and a 16-byte reload the store buffer cannot forward
//! (memchr's memmem prefilter does two per step).
//!
//! Two 64-bit or four 32-bit loads may pass through a temporary or through
//! lane inserts. Both targets are little-endian: the lowest address supplies
//! lane zero.

use forge_ir::*;
use smallvec::SmallVec;

use crate::util::*;

/// How far back the word loads are looked for.
const WINDOW: usize = 32;

pub fn run(f: &mut Function) -> bool {
    if !f.values.iter().any(|v| v.ty == Type::V128) {
        return false;
    }
    let mut changed = join_loaded_lanes(f);
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let mut k = 2;
        while k < f.blocks[b.index()].insts.len() {
            if let Some((p, off, flags, at)) = find(f, b, k) {
                let l = f.blocks[b.index()].insts[k];
                let (ni, nv) = make1(f, InstData::Load { ty: Type::V128, flags, addr: p, offset: off }, Type::V128);
                let old = f.first_result(l);
                f.replace_uses(old, nv);
                let insts = &mut f.blocks[b.index()].insts;
                insts.remove(k);
                insts.insert(at, ni);
                changed = true;
            }
            k += 1;
        }
    }
    if changed {
        resolve_aliases(f);
    }
    changed
}

/// Combine words assembled into a vector even when the loads are in a
/// dominating block. Put the wide load at the first word and check for
/// interfering instructions between the scalar reads.
fn join_loaded_lanes(f: &mut Function) -> bool {
    let mut matches = Vec::new();
    let mut uses = None;
    for (_, i) in f.layout_insts() {
        if let InstData::Unary { op: UnaryOp::Bitcast, ty: Type::V128, arg } = *f.inst(i) {
            // The two words of an `i128` (a `u128` read from bytes and
            // handed to a vector intrinsic).
            if let Some(words) = joined_words(f, arg)
                && let Some((loads, addr, offset, flags)) = wide_load(f, &words, Type::I64)
            {
                matches.push((i, loads, addr, offset, flags));
            }
            continue;
        }
        let InstData::InsertLane { shape, .. } = *f.inst(i) else { continue };
        let count = match shape {
            VecShape::I32x4 | VecShape::F32x4 => 4,
            VecShape::I64x2 | VecShape::F64x2 => 2,
            _ => continue,
        };
        if let Some((lanes, bases)) = inserted_lanes(f, i, shape, count)
            && let Some((loads, addr, offset, flags)) = wide_load(f, &lanes[..count], shape.lane_ty())
            && (count == 2 || bases.iter().all(|v| uses.get_or_insert_with(|| use_counts(f))[v.index()] == 1))
        {
            matches.push((i, loads, addr, offset, flags));
        }
    }
    if matches.is_empty() { return false }
    let mut positions = vec![(Block::INVALID, 0); f.insts.len()];
    for &block in &f.layout {
        for (index, &i) in f.block_insts(block).iter().enumerate() {
            positions[i.index()] = (block, index);
        }
    }
    let mut loads = Vec::new();
    let mut removed = BitSet::new(f.insts.len());
    for (assemble, parts, addr, offset, flags) in matches {
        let (block, index) = positions[parts[0].index()];
        if !block.is_valid() || parts[1..].iter().any(|i| positions[i.index()].0 != block) {
            continue;
        }
        let (first, last) = parts[1..].iter().fold((index, index), |(lo, hi), i| {
            let pos = positions[i.index()].1;
            (lo.min(pos), hi.max(pos))
        });
        if last - first > WINDOW {
            continue;
        }
        let between = &f.block_insts(block)[first + 1..last];
        if !between.iter().all(|&i| {
            let d = f.inst(i);
            parts.contains(&i) || d.is_pure() || matches!(d, InstData::Load { flags, .. }
                if flags.contains(MemFlags::NOTRAP) && !flags.contains(MemFlags::VOLATILE))
        }) {
            continue;
        }
        let (load, result) = make1(f, InstData::Load { ty: Type::V128, flags, addr, offset }, Type::V128);
        loads.push((block, first, load));
        removed.insert(assemble.index());
        f.replace_uses(f.first_result(assemble), result);
    }
    if loads.is_empty() { return false }
    // Insert backwards so that the original positions stay valid.
    loads.sort_unstable_by_key(|&(block, index, _)| (block, std::cmp::Reverse(index)));
    for (block, index, load) in loads {
        f.blocks[block.index()].insts.insert(index, load);
    }
    for &block in &f.layout {
        f.blocks[block.index()].insts.retain(|i| !removed.contains(i.index()));
    }
    resolve_aliases(f);
    true
}

/// A splat, or one more insert, supplies the one lane the inserts leave
/// alone. Collect the intermediate vectors so the caller can check that
/// their construction dies.
fn inserted_lanes(f: &Function, mut i: Inst, shape: VecShape, count: usize) -> Option<([Value; 4], SmallVec<[Value; 3]>)> {
    let mut lanes = [Value::INVALID; 4];
    let mut bases = SmallVec::new();
    for _ in 1..count {
        let InstData::InsertLane { shape: sh, lane, args: [base, value] } = *f.inst(i) else { return None };
        let k = lane as usize;
        if sh != shape || k >= count || lanes[k].is_valid() {
            return None;
        }
        lanes[k] = value;
        let base = f.resolve(base);
        i = f.value_inst(base)?;
        bases.push(base);
    }
    let missing = lanes[..count].iter().position(|v| !v.is_valid())?;
    lanes[missing] = match *f.inst(i) {
        InstData::Splat { shape: sh, arg } if sh == shape => arg,
        // Every lane inserted (a slot filled word by word and promoted):
        // nothing of the vector underneath is left.
        InstData::InsertLane { shape: sh, lane, args: [_, value] } if sh == shape && lane as usize == missing => value,
        _ => return None,
    };
    Some((lanes, bases))
}

/// The words of an `i128` assembled as `uext(lo) | uext(hi) << 64`, low
/// word first.
fn joined_words(f: &Function, v: Value) -> Option<[Value; 2]> {
    let word = |v: Value| match *f.value_inst_data(f.resolve(v))? {
        InstData::Unary { op: UnaryOp::Uext, ty: Type::I128, arg } if f.value_type(arg) == Type::I64 => Some(f.resolve(arg)),
        _ => None,
    };
    let InstData::Binary { op: BinaryOp::Bor, args } = *f.value_inst_data(f.resolve(v))? else { return None };
    for (lo, hi) in [(args[0], args[1]), (args[1], args[0])] {
        if let Some(lo) = word(lo)
            && let Some(&InstData::Binary { op: BinaryOp::Ishl, args: [x, n] }) = f.value_inst_data(f.resolve(hi))
            && iconst_of(f, n).map(|c| c.1) == Some(64)
            && let Some(hi) = word(x)
        {
            return Some([lo, hi]);
        }
    }
    None
}

fn lane_load(f: &Function, v: Value, ty: Type) -> Option<(Inst, MemFlags, Value, i32)> {
    let i = f.value_inst(f.resolve(v))?;
    match *f.inst(i) {
        InstData::Load { ty: t, flags, addr, offset } if t == ty && !flags.contains(MemFlags::VOLATILE) => {
            Some((i, flags, f.resolve(addr), offset))
        }
        _ => None,
    }
}

/// Find one contiguous 16-byte read supplying the lanes in address order.
fn wide_load(f: &Function, lanes: &[Value], ty: Type) -> Option<(SmallVec<[Inst; 4]>, Value, i32, MemFlags)> {
    let (first, mut flags, addr, offset) = lane_load(f, lanes[0], ty)?;
    let mut loads = SmallVec::new();
    loads.push(first);
    for (k, &v) in lanes.iter().enumerate().skip(1) {
        let (i, fl, a, off) = lane_load(f, v, ty)?;
        if a != addr || i64::from(off) != i64::from(offset) + k as i64 * i64::from(ty.bytes()) {
            return None;
        }
        loads.push(i);
        flags = flags.common(fl);
    }
    Some((loads, addr, offset, flags.widened()))
}

/// The vector load at position `k` of `b` reads lanes just stored:
/// returns the address they were loaded from (base, offset), the flags of
/// the vector load to make and the position to put it at.
fn find(f: &Function, b: Block, k: usize) -> Option<(Value, i32, MemFlags, usize)> {
    let insts = &f.blocks[b.index()].insts;
    let InstData::Load { ty: Type::V128, flags, addr, offset } = *f.inst(insts[k]) else { return None };
    if flags.contains(MemFlags::VOLATILE) {
        return None;
    }
    let InstData::Store { value, .. } = *f.inst(insts[k - 1]) else { return None };
    let ty = f.value_type(value);
    let count = match ty {
        Type::I32 | Type::F32 => 4,
        Type::I64 | Type::F64 => 2,
        _ => return None,
    };
    let at = k.checked_sub(count)?;
    let addr = f.resolve(addr);
    let bytes = i64::from(ty.bytes());
    let mut lanes = [Value::INVALID; 4];
    for &s in &insts[at..k] {
        let InstData::Store { flags: sf, value, addr: sa, offset: so } = *f.inst(s) else { return None };
        let rel = i64::from(so) - i64::from(offset);
        if sf.contains(MemFlags::VOLATILE) || f.resolve(sa) != addr || !(0..16).contains(&rel) || rel % bytes != 0 {
            return None;
        }
        let lane = &mut lanes[(rel / bytes) as usize];
        if lane.is_valid() {
            return None;
        }
        *lane = value;
    }
    let (parts, source, source_off, flags) = wide_load(f, &lanes[..count], ty)?;
    // The lanes were loaded in this block. Delay the wide load only as far
    // as the first store, with no intervening write or observable access.
    let start = at.saturating_sub(WINDOW);
    let mut seen = 0;
    for &i in insts[start..at].iter().rev() {
        let d = f.inst(i);
        if parts.contains(&i) {
            seen += 1;
            if seen == count {
                return Some((source, source_off, flags, at));
            }
        } else if !(d.is_pure() || matches!(d, InstData::Load { flags, .. } if !flags.contains(MemFlags::VOLATILE))) {
            break;
        }
    }
    None
}

/// How far back [`join_bytes`] looks for the loads of an integer: eight
/// single bytes with their extensions, shifts and `or`s are 45 instructions.
const BYTES_WINDOW: usize = 128;
/// The most values [`bytes_of`] looks through for one `or`.
const BYTES_BUDGET: u32 = 64;

/// One byte of an integer put together from others.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Byte {
    Zero,
    /// Byte `.1` of `.0`, the lowest first.
    Of(Value, u8),
}

thread_local! {
    // The partial-load combine's profitability depends on the caller's
    // reaching narrow stores, which may only be exposed by inlining.
    // None allows the combine; Some records whether a candidate was
    // deferred, so late instcombine does not inherit a falsely clean bit.
    static DEFER_LOADED_HALVES: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

pub(crate) struct DeferLoadedHalvesGuard(Option<bool>);

impl DeferLoadedHalvesGuard {
    pub(crate) fn enter() -> Self {
        Self(DEFER_LOADED_HALVES.with(|state| state.replace(Some(false))))
    }

    pub(crate) fn deferred(&self) -> bool {
        DEFER_LOADED_HALVES.with(|state| state.get() == Some(true))
    }
}

impl Drop for DeferLoadedHalvesGuard {
    fn drop(&mut self) {
        DEFER_LOADED_HALVES.with(|state| {
            let deferred = state.get() == Some(true);
            state.set(self.0.map(|outer| outer || deferred));
        });
    }
}

#[inline]
fn defer_loaded_halves() -> bool {
    DEFER_LOADED_HALVES.with(|state| {
        if state.get().is_some() {
            state.set(Some(true));
            true
        } else {
            false
        }
    })
}

/// An integer put together byte by byte is the value the bytes come from, or
/// one load when they are adjacent in memory (both targets are
/// little-endian), with a `bswap` when they are in the reverse order:
///
/// ```text
/// a = load.i16 p               w = load.i32 p
/// b = load.i16 p+2        =>
/// w = uext a | uext b << 16
/// ```
/// The loads are in the block of the `or`, and nothing writes memory or
/// synchronizes between the first of them and the `or`, where the wide load
/// goes.
pub fn join_bytes(f: &mut Function) -> bool {
    join_bytes_with_ctx(f, None)
}

pub(crate) fn join_bytes_with_ctx(f: &mut Function, cx: Option<&crate::PassCtx>) -> bool {
    let mut changed = false;
    let mut partial_or = Vec::new();
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        // Backward: the last `or` of a chain has all the bytes.
        for k in (0..f.blocks[b.index()].insts.len()).rev() {
            let or = f.blocks[b.index()].insts[k];
            let InstData::Binary { op: BinaryOp::Bor, args: [x, _] } = *f.inst(or) else { continue };
            let ty = f.value_type(x);
            if !matches!(ty, Type::I16 | Type::I32 | Type::I64) {
                continue;
            }
            let Some((source, swapped)) = find_source(f, b, k, ty) else {
                if loaded_halves(f, or).is_some() && !defer_loaded_halves() {
                    partial_or.push(or);
                }
                continue;
            };
            let mut at = k;
            let mut v = match source {
                Source::Value(v) => v,
                Source::Memory { addr, offset, flags } => {
                    let (ni, nv) = make1(f, InstData::Load { ty, flags, addr, offset }, ty);
                    f.blocks[b.index()].insts.insert(at, ni);
                    at += 1;
                    nv
                }
            };
            if swapped {
                let (ni, nv) = make1(f, InstData::Unary { op: UnaryOp::Bswap, ty, arg: v }, ty);
                f.blocks[b.index()].insts.insert(at, ni);
                at += 1;
                v = nv;
            }
            f.blocks[b.index()].insts.remove(at);
            let old = f.first_result(or);
            f.replace_uses(old, v);
            changed = true;
        }
    }
    if changed {
        resolve_aliases(f);
    }
    join_loaded_halves(f, &partial_or, cx) | changed
}

/// A single-use chain joining two adjacent narrow loads. This also covers
/// a pointer-sized result whose upper bytes are zero (e.g. two u16 fields
/// assembled into a usize jump target).
struct LoadedHalves {
    loads: [Inst; 2],
    chain: [Inst; 4],
    addr: Value,
    offset: i32,
    ty: Type,
    wide: Type,
    flags: MemFlags,
}

fn loaded_halves(f: &Function, or: Inst) -> Option<LoadedHalves> {
    let InstData::Binary { op: BinaryOp::Bor, args: [a, b] } = *f.inst(or) else { return None };
    let ty = f.value_type(f.first_result(or));
    if !matches!(ty, Type::I16 | Type::I32 | Type::I64) {
        return None;
    }
    let ext_load = |v: Value| {
        let ext = f.value_inst(f.resolve(v))?;
        let InstData::Unary { op: UnaryOp::Uext, arg, .. } = *f.inst(ext) else { return None };
        let ld = f.value_inst(f.resolve(arg))?;
        let InstData::Load { ty, flags, addr, offset } = *f.inst(ld) else { return None };
        if !matches!(ty, Type::I8 | Type::I16) || !flags.contains(MemFlags::NOTRAP) || flags.contains(MemFlags::VOLATILE) {
            return None;
        }
        Some((ext, ld, ty, flags, f.resolve(addr), offset))
    };
    for (lo, hi) in [(a, b), (b, a)] {
        let Some(shift) = f.value_inst(f.resolve(hi)) else { continue };
        let InstData::Binary { op: BinaryOp::Ishl, args: [x, n] } = *f.inst(shift) else { continue };
        let Some((le, ll, half, lf, addr, offset)) = ext_load(lo) else { continue };
        let Some((he, hl, high_ty, hf, high_addr, high_off)) = ext_load(x) else { continue };
        let wide = if half == Type::I8 { Type::I16 } else { Type::I32 };
        let amount = iconst_of(f, f.resolve(n)).or_else(|| {
            let InstData::Unary { op: UnaryOp::Uext, arg, .. } = *f.value_inst_data(f.resolve(n))? else { return None };
            iconst_of(f, f.resolve(arg))
        }).map(|(_, k)| k);
        if ll == hl || half != high_ty || addr != high_addr
            || offset.checked_add(half.bytes() as i32) != Some(high_off)
            || amount != Some(u128::from(half.bits())) || ty.bits() < wide.bits()
        {
            continue;
        }
        return Some(LoadedHalves {
            loads: [ll, hl],
            chain: [le, he, shift, or],
            addr, offset, ty, wide, flags: lf.common(hf).widened(),
        });
    }
    None
}

/// A widened read may no longer forward from a recent partial store.
/// The possibility is not limited to *narrower* stores: a shifted
/// same-width or larger store can also overlap only part of the read.
/// Non-inlined calls and bulk memory operations can write such stores.
#[derive(Clone, Copy)]
enum ForwardingWrite {
    Range(crate::alias::Loc, bool),
    Call,
    Unknown,
}

fn may_issue_store(d: &InstData) -> bool {
    d.writes_memory() && !matches!(d, InstData::Lifetime { .. } | InstData::Fence { .. })
}

fn forwarding_write(f: &Function, i: Inst) -> Option<ForwardingWrite> {
    let (addr, offset, size, exact_forward) = match *f.inst(i) {
        InstData::Store { addr, offset, value, flags } => (
            addr, i64::from(offset), u64::from(f.value_type(value).bytes()),
            flags.contains(MemFlags::ALIGNED) && !flags.contains(MemFlags::VOLATILE),
        ),
        InstData::AtomicStore { addr, value, .. } => (addr, 0, u64::from(f.value_type(value).bytes()), false),
        InstData::AtomicRmw { addr, ty, .. } | InstData::AtomicCas { addr, ty, .. } => (addr, 0, u64::from(ty.bytes()), false),
        InstData::MemOp { args: [dst, _, len], .. } => (
            dst, 0, iconst_of(f, f.resolve(len)).and_then(|(_, n)| u64::try_from(n).ok()).unwrap_or(u64::MAX), false,
        ),
        InstData::Call { .. } | InstData::CallIndirect { .. } => return Some(ForwardingWrite::Call),
        // Lifetime markers, fences and the invoke terminator do not
        // themselves issue a store; the accompanying call is tracked.
        // Treat any future unclassified write conservatively.
        _ => return may_issue_store(f.inst(i)).then_some(ForwardingWrite::Unknown),
    };
    (size != 0).then(|| ForwardingWrite::Range(crate::alias::loc(f, addr, offset, size), exact_forward))
}

struct ReachingWrites {
    sites: Vec<(Inst, usize)>,
    ranges: Vec<(usize, usize)>,
    cfg: Option<std::rc::Rc<Analyses>>,
    alias: Option<crate::alias::AliasInfo>,
}

impl ReachingWrites {
    const LIMIT: usize = 256;

    fn alias_info(&mut self, f: &Function, cx: &crate::PassCtx) -> &crate::alias::AliasInfo {
        self.alias.get_or_insert_with(|| crate::alias::AliasInfo::compute_cx(f, cx))
    }

    /// An address derived from an entry parameter or a fixed object
    /// denotes the same base across iterations. Loop-carried SSA bases
    /// can denote different addresses on the preceding iteration.
    fn stable(f: &Function, base: crate::alias::Base) -> bool {
        use crate::alias::Base::*;
        match base {
            Unknown => false,
            Val(v) => matches!(f.value_def(v), ValueDef::Param(block, _) if Some(block) == f.entry_block()),
            _ => true,
        }
    }

    fn range_conflicts(&mut self, f: &Function, cx: Option<&crate::PassCtx>,
        store: &crate::alias::Loc, load: &crate::alias::Loc, exact_forward: bool, same_execution: bool,
    ) -> bool {
        use crate::alias::Base::*;
        if store.base == load.base {
            if store.base == Unknown || !same_execution && !Self::stable(f, store.base) {
                return true;
            }
            // An identical naturally aligned ordinary store can forward
            // to the combined load. Do not assume this of partially
            // overlapping or possibly split larger/unaligned writes.
            if exact_forward && store.off == load.off && store.size == load.size {
                return false;
            }
            return store.overlaps(load, f.ptr_32);
        }
        if matches!((store.base, load.base),
            (Slot(_), Slot(_) | Sym(_) | Tls(_)) | (Sym(_) | Tls(_), Slot(_)) | (Sym(_), Sym(_)) | (Tls(_), Tls(_)))
        {
            return false;
        }
        // The general alias proof is valid for the same dynamic
        // execution, or for two invariant bases across a CFG edge.
        if let Some(cx) = cx
            && (same_execution || Self::stable(f, store.base) && Self::stable(f, load.base))
        {
            return self.alias_info(f, cx).may_alias(store, load);
        }
        true
    }

    fn call_conflicts(&mut self, f: &Function, cx: Option<&crate::PassCtx>, i: Inst,
        load: &crate::alias::Loc, same_execution: bool,
    ) -> bool {
        let Some(cx) = cx else { return true };
        // A no-write summary is independent of the current dynamic
        // pointer value, even across an iteration or an indirect path.
        if let InstData::Call { callee, .. } = *f.inst(i)
            && (crate::fnattr::summary_of(cx, callee).is_some_and(|s| s.no_write)
                || crate::util::is_pure_backend_intrinsic(cx.decls.func(callee)))
        {
            return false;
        }
        // Reuse the compiler's call/readonly/capture proof for an
        // address in the same execution or a stable base. An unknown
        // loop-carried address must not borrow the next iteration's facts.
        if same_execution || Self::stable(f, load.base) {
            return self.alias_info(f, cx).call_may_write(f, cx, i, load);
        }
        true
    }

    fn block_conflicts(&mut self, f: &Function, cx: Option<&crate::PassCtx>, block: Block,
        before: Option<usize>, load: &crate::alias::Loc, budget: &mut usize,
    ) -> bool {
        let (start, end) = self.ranges[block.index()];
        for idx in start..end {
            let (i, pos) = self.sites[idx];
            if before.is_some_and(|first| pos >= first) {
                break;
            }
            if *budget == 0 {
                return true;
            }
            *budget -= 1;
            let same_execution = before.is_some();
            let conflicts = match forwarding_write(f, i) {
                Some(ForwardingWrite::Range(store, exact_forward)) => self.range_conflicts(f, cx, &store, load, exact_forward, same_execution),
                Some(ForwardingWrite::Call) => self.call_conflicts(f, cx, i, load, same_execution),
                Some(ForwardingWrite::Unknown) => true,
                None => false,
            };
            if conflicts {
                return true;
            }
        }
        false
    }

    fn reaches(&mut self, f: &Function, cx: Option<&crate::PassCtx>, b: Block, first: usize, pair: &LoadedHalves) -> bool {
        let Some(ana) = self.cfg.clone() else { return false };
        let load = crate::alias::loc(f, pair.addr, i64::from(pair.offset), u64::from(pair.wide.bytes()));
        let mut budget = Self::LIMIT;
        if self.block_conflicts(f, cx, b, Some(first), &load, &mut budget) {
            return true;
        }
        // Walk backwards from the actual snapshot, not from the OR.
        // A call after it in an acyclic block cannot cause forwarding
        // trouble; a backedge can reach the entire preceding iteration.
        // Do not mark b visited initially, to include its suffix on a loop.
        let cfg = &ana.cfg;
        let mut seen = BitSet::new(f.blocks.len());
        let mut pending: SmallVec<[Block; 8]> = SmallVec::new();
        let Some(left) = budget.checked_sub(cfg.preds(b).len()) else { return true };
        budget = left;
        pending.extend_from_slice(cfg.preds(b));
        while let Some(pred) = pending.pop() {
            if !seen.insert(pred.index()) {
                continue;
            }
            if self.block_conflicts(f, cx, pred, None, &load, &mut budget) {
                return true;
            }
            let Some(left) = budget.checked_sub(cfg.preds(pred).len()) else { return true };
            budget = left;
            pending.extend_from_slice(cfg.preds(pred));
        }
        false
    }
}

/// Read the packed word at the original snapshot, not at its later use.
/// Both original loads have to be in the same block and cannot fault;
/// there is no store, call, synchronization or volatile access between
/// them. Every component has exactly one use, so joining can never add
/// a load or make the source address live across a call.
fn join_loaded_halves(f: &mut Function, candidates: &[Inst], cx: Option<&crate::PassCtx>) -> bool {
    if candidates.is_empty() {
        return false;
    }
    // The ordinary byte join may have rewritten operands since collection.
    let pairs: Vec<_> = candidates.iter().filter_map(|&i| loaded_halves(f, i)).collect();
    if pairs.is_empty() {
        return false;
    }
    let uses = use_counts(f);
    // A partially assembled word may become part of a wider byte join once
    // the surrounding bounds checks or address expressions simplify. Do
    // not replace its byte provenance with a new, intermediate narrow load.
    let mut assembly_inputs = vec![false; f.values.len()];
    for (_, i) in f.layout_insts() {
        match *f.inst(i) {
            InstData::Binary { op: BinaryOp::Bor | BinaryOp::Band | BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr, args } => {
                for v in args {
                    assembly_inputs[f.resolve(v).index()] = true;
                }
            }
            InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext | UnaryOp::Trunc | UnaryOp::Bswap, arg, .. } => {
                assembly_inputs[f.resolve(arg).index()] = true;
            }
            _ => {}
        }
    }
    let ni = f.insts.len();
    let mut positions = vec![(Block::INVALID, 0); ni];
    let mut sites = Vec::new();
    let mut ranges = vec![(0, 0); f.blocks.len()];
    for &b in &f.layout {
        let start = sites.len();
        for (pos, &i) in f.block_insts(b).iter().enumerate() {
            positions[i.index()] = (b, pos);
            if may_issue_store(f.inst(i)) {
                sites.push((i, pos));
            }
        }
        ranges[b.index()] = (start, sites.len());
    }
    let cfg = (!sites.is_empty()).then(|| analyses(f));
    let mut writes = ReachingWrites { sites, ranges, cfg, alias: None };
    let mut removed = vec![false; ni];
    let mut plans = Vec::new();
    for pair in pairs {
        let [ll, hl] = pair.loads;
        // The OR result may have any number of uses; every input and
        // intermediate must be exclusive to this reconstruction.
        let mut inputs = pair.loads.into_iter().chain(pair.chain[..3].iter().copied());
        let out = f.resolve(f.first_result(pair.chain[3])).index();
        if inputs.any(|i| removed[i.index()] || uses[f.resolve(f.first_result(i)).index()] != 1)
            || removed[pair.chain[3].index()] || uses[out] == 0 || assembly_inputs[out]
        {
            continue;
        }
        let (b, lo) = positions[ll.index()];
        let (b2, hi) = positions[hl.index()];
        if b == Block::INVALID || b != b2 || lo.abs_diff(hi) > BYTES_WINDOW {
            continue;
        }
        let first = lo.min(hi);
        let last = lo.max(hi);
        if writes.reaches(f, cx, b, first, &pair) {
            continue;
        }
        if f.block_insts(b)[first + 1..last].iter().any(|&i| {
            let d = f.inst(i);
            !((d.is_pure() && !matches!(d, InstData::TlsAddr { .. }))
                || matches!(d, InstData::Load { flags, .. } if flags.contains(MemFlags::NOTRAP) && !flags.contains(MemFlags::VOLATILE)))
        }) {
            continue;
        }
        for i in pair.loads.into_iter().chain(pair.chain) {
            removed[i.index()] = true;
        }
        plans.push((pair, b, first));
    }
    if plans.is_empty() {
        return false;
    }
    // All alias/readonly decisions above were made on the original IR.
    // Do not query those facts after replacing uses with new values.
    drop(writes);
    let mut inserts: Vec<(Block, usize, SmallVec<[Inst; 2]>)> = Vec::new();
    for (pair, b, first) in plans {
        let (ld, mut value) = make1(f, InstData::Load { ty: pair.wide, flags: pair.flags, addr: pair.addr, offset: pair.offset }, pair.wide);
        let first_load = f.block_insts(b)[first];
        f.copy_loc(first_load, ld);
        let mut new = smallvec::smallvec![ld];
        if pair.ty != pair.wide {
            let (ext, v) = make1(f, InstData::Unary { op: UnaryOp::Uext, ty: pair.ty, arg: value }, pair.ty);
            f.copy_loc(first_load, ext);
            new.push(ext);
            value = v;
        }
        let old = pair.chain[3];
        f.replace_uses(f.first_result(old), value);
        inserts.push((b, first, new));
    }
    inserts.sort_unstable_by_key(|&(b, pos, _)| (b, std::cmp::Reverse(pos)));
    for (b, pos, insts) in inserts {
        f.blocks[b.index()].insts.splice(pos..pos, insts);
    }
    for &b in &f.layout {
        f.blocks[b.index()].insts.retain(|i| !removed.get(i.index()).copied().unwrap_or(false));
    }
    resolve_aliases(f);
    true
}

/// Where all the bytes of an integer come from.
enum Source {
    Value(Value),
    Memory { addr: Value, offset: i32, flags: MemFlags },
}

/// The source of the `or` of type `ty` at position `k` of `b`, and whether
/// its bytes are in the reverse order.
fn find_source(f: &Function, b: Block, k: usize, ty: Type) -> Option<(Source, bool)> {
    let insts = &f.blocks[b.index()].insts;
    let all = bytes_of(f, f.first_result(insts[k]), &mut { BYTES_BUDGET })?;
    let n = ty.bytes() as usize;
    let mut bytes: SmallVec<[(Value, u8); 8]> = SmallVec::new();
    for &byte in &all[..n] {
        let Byte::Of(v, i) = byte else { return None };
        bytes.push((v, i));
    }
    let first = bytes[0].0;
    if f.value_type(first) == ty && bytes.iter().all(|&(v, _)| v == first) {
        let swapped = bytes[0].1 != 0;
        let in_order = bytes.iter().enumerate().all(|(j, &(_, i))| i as usize == if swapped { n - 1 - j } else { j });
        return in_order.then_some((Source::Value(first), swapped));
    }

    let load = |v: Value| -> Option<(Inst, MemFlags, Value, i64)> {
        let ValueDef::Result(i, 0) = f.value_def(v) else { return None };
        match *f.inst(i) {
            InstData::Load { flags, addr, offset, .. } if !flags.contains(MemFlags::VOLATILE) => {
                Some((i, flags, f.resolve(addr), offset as i64))
            }
            _ => None,
        }
    };
    let (_, mut flags, addr, _) = load(first)?;
    let mut loads: SmallVec<[Inst; 8]> = SmallVec::new();
    let mut offsets: SmallVec<[i64; 8]> = SmallVec::new();
    for &(v, i) in &bytes {
        let (inst, fl, p, offset) = load(v)?;
        if p != addr {
            return None;
        }
        flags = flags.common(fl);
        offsets.push(offset + i as i64);
        if !loads.contains(&inst) {
            loads.push(inst);
        }
    }
    let swapped = offsets[0] > offsets[1];
    if swapped {
        offsets.reverse();
    }
    if !offsets.windows(2).all(|w| w[1] == w[0] + 1) {
        return None;
    }
    // Nothing between the first load and the `or` may write memory or
    // synchronize: the wide load goes at the `or`, so a part would move
    // below a synchronizing access, and read what it publishes.
    let mut left = loads.len();
    for &i in insts[k.saturating_sub(BYTES_WINDOW)..k].iter().rev() {
        if loads.contains(&i) {
            left -= 1;
            if left == 0 {
                let offset = i32::try_from(offsets[0]).ok()?;
                return Some((Source::Memory { addr, offset, flags: flags.widened() }, swapped));
            }
            continue;
        }
        let d = f.inst(i);
        if d.writes_memory() || d.is_sync_barrier() {
            return None;
        }
    }
    None
}

/// The bytes of the integer `v`, the lowest first and zeros past its type.
/// `None` when two values share a byte of an `or`.
fn bytes_of(f: &Function, v: Value, budget: &mut u32) -> Option<[Byte; 8]> {
    let v = f.resolve(v);
    let n = f.value_type(v).bytes() as usize;
    debug_assert!(f.value_type(v).is_int());
    debug_assert!(n <= 8);
    let itself = || std::array::from_fn(|i| if i < n { Byte::Of(v, i as u8) } else { Byte::Zero });
    if *budget == 0 {
        return Some(itself());
    }
    *budget -= 1;
    let byte_shift = |s: Value| match iconst_of(f, s) {
        Some((_, bits)) if bits % 8 == 0 && bits < n as u128 * 8 => Some(bits as usize / 8),
        _ => None,
    };
    Some(match f.value_inst_data(v).copied() {
        Some(InstData::Binary { op: BinaryOp::Bor, args: [x, y] }) => {
            let (x, y) = (bytes_of(f, x, budget)?, bytes_of(f, y, budget)?);
            let mut r = [Byte::Zero; 8];
            for i in 0..n {
                r[i] = match (x[i], y[i]) {
                    (byte, Byte::Zero) | (Byte::Zero, byte) => byte,
                    (p, q) if p == q => p,
                    _ => return None,
                };
            }
            r
        }
        Some(InstData::Binary { op: BinaryOp::Ishl, args: [x, s] }) => {
            let Some(s) = byte_shift(s) else { return Some(itself()) };
            let x = bytes_of(f, x, budget)?;
            std::array::from_fn(|i| if i >= s && i < n { x[i - s] } else { Byte::Zero })
        }
        Some(InstData::Binary { op: BinaryOp::Ushr, args: [x, s] }) => {
            let Some(s) = byte_shift(s) else { return Some(itself()) };
            let x = bytes_of(f, x, budget)?;
            std::array::from_fn(|i| if i + s < n { x[i + s] } else { Byte::Zero })
        }
        Some(InstData::Binary { op: BinaryOp::Band, args: [x, m] }) => {
            let Some((_, mask)) = iconst_of(f, m) else { return Some(itself()) };
            let mask = (mask as u64).to_le_bytes();
            if mask.iter().any(|&m| m != 0 && m != 0xff) {
                return Some(itself());
            }
            let x = bytes_of(f, x, budget)?;
            std::array::from_fn(|i| if mask[i] != 0 { x[i] } else { Byte::Zero })
        }
        Some(InstData::Unary { op: UnaryOp::Bswap, arg, .. }) => {
            let x = bytes_of(f, arg, budget)?;
            std::array::from_fn(|i| if i < n { x[n - 1 - i] } else { Byte::Zero })
        }
        Some(InstData::Unary { op: UnaryOp::Uext, arg, .. }) => bytes_of(f, arg, budget)?,
        Some(InstData::Unary { op: UnaryOp::Trunc, arg, .. }) if f.value_type(arg).bytes() <= 8 => {
            let x = bytes_of(f, arg, budget)?;
            std::array::from_fn(|i| if i < n { x[i] } else { Byte::Zero })
        }
        _ => itself(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{check_refines, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module};

    const READ: &str = r#"
func @read(i64) -> v128 local {
  ss0 = slot 16 align 16
block0(p: i64):
  a = load.i32 notrap aligned p+4
  d = load.i32 notrap aligned p+16
  b = load.i32 aligned p+8
  c = load.i32 notrap aligned p+12
  ASSEMBLE
  return result
}
func @drive() -> v128 export {
  ss0 = slot 32 align 16
block0:
  p = stack_addr ss0
  a = iconst.i32 16909060
  b = iconst.i32 84281096
  c = iconst.i32 151653132
  d = iconst.i32 219025168
  store a, p
  store a, p+4
  store b, p+8
  store c, p+12
  store d, p+16
  store a, p+20
  result = call @read(p)
  return result
}
"#;

    const THROUGH_SLOT: &str = "
  tmp = stack_addr ss0
  store c, tmp+8
  store b, tmp+4
  store a, tmp
  store d, tmp+12
  result = load.v128 notrap aligned tmp";

    const THROUGH_LANES: &str = "
  splat = splat.i32x4 b
  first = insertlane.i32x4 splat, d, 3
  second = insertlane.i32x4 first, a, 0
  result = insertlane.i32x4 second, c, 2";

    fn check(source: &str, should_widen: bool) {
        let original = parse_module(source).unwrap();
        verify_module(&original).unwrap();
        let mut optimized = original.clone();
        let id = optimized.decls.func_by_name("read").unwrap();
        let f = optimized.bodies[id.index()].as_mut().unwrap();
        assert_eq!(run(f), should_widen, "{source}");
        if should_widen {
            let p = f.block_params(f.entry_block().unwrap())[0];
            assert!(f.layout_insts().any(|(_, i)| matches!(*f.inst(i),
                InstData::Load { ty: Type::V128, addr, offset: 4, flags }
                if addr == p && flags == MemFlags::default()
            )));
            let cx = crate::PassCtx { decls: &optimized.decls, level: crate::OptLevel::O2, attrs: None };
            crate::run_passes(&["dse", "dce"], f, &cx);
            assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Load { .. })).count(), 1);
            assert!(!f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::InsertLane { .. } | InstData::Store { .. })));
        }
        verify_module(&optimized).unwrap();
        let driver = original.decls.func_by_name("drive").unwrap();
        let before = run_outcome(&original, driver, &[], 1000);
        assert!(before.result.is_ok(), "{:?}", before.result);
        check_refines(&before, &run_outcome(&optimized, driver, &[], 1000)).unwrap();
    }

    #[test]
    fn four_words_through_a_slot_or_lane_inserts_become_one_load() {
        for assembly in [THROUGH_SLOT, THROUGH_LANES] {
            check(&READ.replace("ASSEMBLE", assembly), true);
        }
    }

    /// Joining the halves of a word moves the first half down to the `or`:
    /// an acquire load or a fence between them may publish a write of those
    /// bytes, which the moved half must not read. A `relaxed` load orders
    /// nothing and still lets them join.
    #[test]
    fn joining_two_halves_stops_at_a_sync_barrier() {
        for (barrier, joined) in [
            ("", true),
            ("ignored = atomic_load.i32 acquire p", false),
            ("fence acquire", false),
            ("ignored = atomic_load.i32 relaxed p", true),
        ] {
            let src = format!(r#"
func @f(i64) -> i64 export {{
block0(p: i64):
  lo = load.i32 notrap p
  e = uext.i64 lo
  {barrier}
  hi = load.i32 notrap p+4
  eh = uext.i64 hi
  s = iconst.i64 32
  sh = ishl eh, s
  w = bor e, sh
  return w
}}
"#);
            let mut m = parse_module(&src).unwrap();
            verify_module(&m).unwrap();
            let id = m.decls.func_by_name("f").unwrap();
            let changed = join_bytes(m.bodies[id.index()].as_mut().unwrap());
            assert_eq!(changed, joined, "{barrier}:\n{}", forge_ir::print::function_to_string(m.body(id).unwrap(), None));
        }
    }

    /// An integer put together byte by byte becomes one load, or the value
    /// its bytes come from. `@drive` stores the bytes 1 to 8.
    #[test]
    fn bytes_put_back_together_are_one_load_or_value() {
        const U16S: &str = "
  a = load.i16 notrap aligned p
  b = load.i16 notrap aligned p+2
  c8 = iconst.i16 8
  a0 = trunc.i8 a
  a1 = ushr a, c8
  b0 = trunc.i8 b
  b1 = ushr b, c8
  w0 = uext.i32 a0
  e1 = uext.i32 a1
  s8 = iconst.i32 8
  w1 = ishl e1, s8
  e2 = uext.i32 b0
  s16 = iconst.i32 16
  w2 = ishl e2, s16
  e3 = uext.i32 b1
  s24 = iconst.i32 24
  w3 = ishl e3, s24
  r1 = bor w0, w1
  r2 = bor r1, w2
  m = iconst.i32 16777215
  r3 = band r2, m
  r = bor w3, r3";
        const REVERSED: &str = "
  a = load.i8 notrap p+3
  b = load.i8 notrap p+4
  ea = uext.i16 a
  eb = uext.i16 b
  s = iconst.i16 8
  h = ishl ea, s
  r = bor h, eb";
        const VALUE: &str = "
  v = load.i32 notrap p+4
  m = iconst.i32 65535
  lo = band v, m
  s = iconst.i32 16
  t = ushr v, s
  hi = ishl t, s
  r = bor lo, hi";
        const VALUE_REVERSED: &str = "
  v = load.i16 notrap p
  s = iconst.i16 8
  lo = ushr v, s
  hi = ishl v, s
  r = bor hi, lo";
        let load = |ty: Type, offset: i32| (ty, offset, false);
        let swapped = |ty: Type, offset: i32| (ty, offset, true);
        for (body, ty, value, joined) in [
            (U16S.to_string(), Type::I32, 0x0403_0201, Some(load(Type::I32, 0))),
            (REVERSED.to_string(), Type::I16, 0x0405, Some(swapped(Type::I16, 3))),
            (VALUE.to_string(), Type::I32, 0x0807_0605, Some(load(Type::I32, 4))),
            (VALUE_REVERSED.to_string(), Type::I16, 0x0102, Some(swapped(Type::I16, 0))),
            // The bytes p+3, p+5.
            (REVERSED.replace("p+4", "p+5"), Type::I16, 0x0406, None),
            // Another base address.
            (REVERSED.replace("load.i8 notrap p+4", "load.i8 notrap q"), Type::I16, 0x0402, None),
            (REVERSED.replace("load.i8 notrap p+4", "load.i8 volatile notrap p+4"), Type::I16, 0x0405, None),
            // The first byte is read before the second is written.
            (REVERSED.replace("  b = load", "  store a, p+4\n  b = load"), Type::I16, 0x0404, None),
            // Byte 1 of the `or` comes from both sides.
            (U16S.replace("iconst.i32 16777215", "iconst.i32 -1").replace("ishl e3, s24", "ishl e3, s16"), Type::I32, 0x0007_0201, None),
            // Half a byte is masked away.
            (VALUE.replace("iconst.i32 65535", "iconst.i32 4095"), Type::I32, 0x0807_0605 & 0xffff_0fff, None),
            // A shift by no whole bytes.
            (VALUE.replace("iconst.i32 16", "iconst.i32 12"), Type::I32, 0x0807_0605 | 0x0605, None),
            // Only the low byte is kept.
            (VALUE.replace("iconst.i32 65535", "iconst.i32 255"), Type::I32, 0x0807_0005, None),
        ] {
            let ty_name = format!("{ty:?}").to_lowercase();
            let source = format!(r#"
func @read(i64, i64) -> {ty_name} local {{
block0(p: i64, q: i64):{body}
  return r
}}
func @drive() -> {ty_name} export {{
  ss0 = slot 8 align 8
block0:
  p = stack_addr ss0
  bytes = iconst.i64 {}
  store bytes, p
  one = iconst.i64 1
  q = iadd p, one
  result = call @read(p, q)
  return result
}}
"#, 0x0807_0605_0403_0201u64);
            let original = parse_module(&source).unwrap();
            verify_module(&original).unwrap();
            let mut optimized = original.clone();
            let id = optimized.decls.func_by_name("read").unwrap();
            let f = optimized.bodies[id.index()].as_mut().unwrap();
            assert_eq!(join_bytes(f), joined.is_some(), "{source}");
            let cx = crate::PassCtx { decls: &optimized.decls, level: crate::OptLevel::O2, attrs: None };
            crate::run_passes(&["dce"], f, &cx);
            verify_module(&optimized).unwrap();
            let f = optimized.body(id).unwrap();
            let insts: Vec<InstData> = f.layout_insts().map(|(_, i)| *f.inst(i)).collect();
            if let Some((ty, offset, swapped)) = joined {
                assert!(matches!(insts[0], InstData::Load { ty: t, offset: o, .. } if t == ty && o == offset), "{source}\n{insts:?}");
                assert_eq!(matches!(insts[1], InstData::Unary { op: UnaryOp::Bswap, .. }), swapped, "{source}\n{insts:?}");
                assert_eq!(insts.len(), 2 + swapped as usize, "{source}\n{insts:?}");
            }
            let driver = original.decls.func_by_name("drive").unwrap();
            for m in [&original, &optimized] {
                let outcome = run_outcome(m, driver, &[], 1000);
                assert_eq!(outcome.result.as_ref().unwrap()[0].bits as u64, value, "{source}");
            }
        }
    }

    #[test]
    fn narrow_halves_keep_the_snapshot_before_a_mutating_call() {
        let source = r#"
func @mutate(i64) local {
block0(p: i64):
  x = iconst.i32 0
  store x, p+12
  return
}
func @read(i64) -> i64 local {
block0(p: i64):
  lo = load.i16 notrap aligned p+12
  hi = load.i16 notrap aligned p+14
  call @mutate(p)
  jump block1
block1:
  a = uext.i64 lo
  b = uext.i64 hi
  sh = iconst.i64 16
  h = ishl b, sh
  r = bor a, h
  return r
}
func @drive() -> i64 export {
  ss0 = slot 16 align 16
block0:
  p = stack_addr ss0
  x = iconst.i32 305419896
  store x, p+12
  r = call @read(p)
  return r
}
"#;
        let original = parse_module(source).unwrap();
        verify_module(&original).unwrap();
        let mut optimized = original.clone();
        let id = optimized.decls.func_by_name("read").unwrap();
        let f = optimized.bodies[id.index()].as_mut().unwrap();
        assert!(join_bytes(f));
        let body = f.block_insts(f.entry_block().unwrap());
        assert!(matches!(*f.inst(body[0]), InstData::Load { ty: Type::I32, offset: 12, flags, .. }
            if flags.contains(MemFlags::NOTRAP) && !flags.contains(MemFlags::ALIGNED)));
        assert!(matches!(*f.inst(body[1]), InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, .. }));
        assert!(matches!(*f.inst(body[2]), InstData::Call { .. }));
        assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Load { .. })).count(), 1);
        verify_module(&optimized).unwrap();
        let d = original.decls.func_by_name("drive").unwrap();
        for m in [&original, &optimized] {
            assert_eq!(run_outcome(m, d, &[], 1000).result.unwrap()[0].bits, 305419896);
        }
    }

    #[test]
    fn narrow_halves_with_high_zeros_and_reversed_load_order() {
        for (half, wide, shift, hi_off) in [("i8", Type::I16, 8, 1), ("i16", Type::I32, 16, 2)] {
            for swapped in [false, true] {
                let loads = if swapped {
                    format!("hi = load.{half} notrap p+{hi_off}\n  lo = load.{half} notrap p")
                } else {
                    format!("lo = load.{half} notrap p\n  hi = load.{half} notrap p+{hi_off}")
                };
                let src = format!("func @f(i64) -> i64 export {{
block0(p: i64):
  {loads}
  a = uext.i64 lo
  b = uext.i64 hi
  s = iconst.i32 {shift}
  k = uext.i64 s
  h = ishl b, k
  r = bor h, a
  return r
}}");
                let mut m = parse_module(&src).unwrap();
                verify_module(&m).unwrap();
                let f = m.bodies.iter_mut().flatten().next().unwrap();
                assert!(join_bytes(f), "{src}");
                let ld = f.block_insts(f.entry_block().unwrap())[0];
                assert!(matches!(*f.inst(ld), InstData::Load { ty, offset: 0, .. } if ty == wide), "{src}");
                assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Load { .. })).count(), 1);
                verify_module(&m).unwrap();
            }
        }
    }

    #[test]
    fn narrow_halves_keep_store_forwarding_across_control_flow() {
        // The branch and backedge stores can reach the widened load even
        // though there is nothing between the two reads.
        let read = "lo = load.i16 notrap p\n  hi = load.i16 notrap p+2\n  a = uext.i64 lo\n  b = uext.i64 hi\n  s = iconst.i64 16\n  h = ishl b, s\n  r = bor a, h";
        let local = format!("func @f(i64, i16) -> i64 export {{\nblock0(p: i64, x: i16):\n  STORE\n  {read}\n  return r\n}}");
        let branch = format!("func @f(i64, i16, i8) -> i64 export {{\nblock0(p: i64, x: i16, c: i8):\n  brif c, block1, block2\nblock1:\n  STORE\n  jump block2\nblock2:\n  {read}\n  return r\n}}");
        let looped = format!("func @f(i64, i16, i64) -> i64 export {{\nblock0(p: i64, x: i16, n: i64):\n  one = iconst.i64 1\n  jump block1(n)\nblock1(i: i64):\n  {read}\n  brif i, block2, block3\nblock2:\n  STORE\n  j = isub i, one\n  jump block1(j)\nblock3:\n  return r\n}}");
        let self_loop = format!("func @f(i64, i16, i64) -> i64 export {{\nblock0(p: i64, x: i16, n: i64):\n  one = iconst.i64 1\n  jump block1(n)\nblock1(i: i64):\n  {read}\n  STORE\n  j = isub i, one\n  brif j, block1(j), block2\nblock2:\n  return r\n}}");
        let possible_alias = format!("func @f(i64, i64, i16, i8) -> i64 export {{\nblock0(p: i64, q: i64, x: i16, c: i8):\n  brif c, block1, block2\nblock1:\n  STORE\n  jump block2\nblock2:\n  {read}\n  return r\n}}");
        let successor_only = format!("func @f(i64, i16) -> i64 export {{\nblock0(p: i64, x: i16):\n  {read}\n  jump block1\nblock1:\n  STORE\n  return r\n}}");
        // On the backedge, p's value changes, so p+4 in the previous
        // iteration may be the same address as p in the next.
        let carried = format!("func @f(i64, i16, i64) -> i64 export {{\nblock0(base: i64, x: i16, n: i64):\n  one = iconst.i64 1\n  four = iconst.i64 4\n  jump block1(base, n)\nblock1(p: i64, i: i64):\n  {read}\n  STORE\n  j = isub i, one\n  q = iadd p, four\n  brif j, block1(q, j), block2\nblock2:\n  return r\n}}");
        for (template, write, should_join) in [
            (&local, "store x, p", false),
            (&local, "store volatile x, p+2", false),
            (&self_loop, "store x, p+2", false),
            (&self_loop, "store x, p+4", true),
            (&possible_alias, "store x, q+8", false),
            (&successor_only, "store x, p+2", true),
            (&carried, "store x, p+4", false),
            (&branch, "store x, p+2", false),
            (&looped, "store x, p\n  store x, p+2", false),
            (&looped, "store x, p+3", false),
            (&local, "store x, p+4", true),
            (&branch, "store x, p+4", true),
            (&looped, "store x, p+4", true),
            (&looped, "", true),
        ] {
            let src = template.replace("STORE", write);
            let mut m = parse_module(&src).unwrap();
            verify_module(&m).unwrap();
            let f = m.bodies.iter_mut().flatten().next().unwrap();
            assert_eq!(join_bytes(f), should_join, "{src}");
            let loads = f.layout_insts().filter_map(|(_, i)| match *f.inst(i) {
                InstData::Load { ty, .. } => Some(ty),
                _ => None,
            }).collect::<Vec<_>>();
            assert_eq!(loads, if should_join { vec![Type::I32] } else { vec![Type::I16, Type::I16] }, "{src}");
            verify_module(&m).unwrap();
        }
    }

    #[test]
    fn narrow_halves_store_forwarding_survives_o3_pipeline() {
        // Distinct pointer arguments can alias at runtime. Keeping the
        // store's address different in the IR also prevents value
        // forwarding from hiding the narrow-load combiner itself.
        let read = "lo = load.i16 notrap p\n  hi = load.i16 notrap p+2\n  a = uext.i64 lo\n  b = uext.i64 hi\n  s = iconst.i64 16\n  h = ishl b, s\n  r = bor a, h";
        let branch = format!("func @f(i64, i64, i16, i8) -> i64 export {{\nblock0(p: i64, q: i64, x: i16, c: i8):\n  brif c, block1, block2\nblock1:\n  STORE\n  jump block2\nblock2:\n  {read}\n  return r\n}}");
        let looped = format!("func @f(i64, i64, i64, i16) -> i64 export {{\nblock0(p: i64, q: i64, n: i64, x: i16):\n  one = iconst.i64 1\n  jump block1(n)\nblock1(i: i64):\n  {read}\n  brif i, block2, block3\nblock2:\n  STORE\n  j = isub i, one\n  jump block1(j)\nblock3:\n  return r\n}}");
        for (template, write, should_join) in [
            (&branch, "store x, q", false),
            (&looped, "xlo = trunc.i16 i\n  store xlo, q\n  store x, q+2", false),
            (&branch, "", true),
            (&looped, "", true),
        ] {
            let mut src = template.replace("STORE", write);
            let args = if template == &branch { "p, p, x, c" } else { "p, p, n, x" };
            src.push_str(&format!(r#"
func @drive() -> i64 export {{
  ss0 = slot 8 align 8
block0:
  p = stack_addr ss0
  bits = iconst.i32 305419896
  store bits, p
  x = iconst.i16 17
  c = iconst.i8 1
  n = iconst.i64 3
  result = call @f({args})
  return result
}}
"#));
            let original = parse_module(&src).unwrap();
            verify_module(&original).unwrap();
            let mut m = original.clone();
            crate::optimize_module(&mut m, crate::OptLevel::O3);
            verify_module(&m).unwrap();
            let id = m.decls.func_by_name("f").unwrap();
            let f = m.body(id).unwrap();
            let wide = f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::I32, .. })).count();
            assert_eq!(wide != 0, should_join, "{src}\n{}", forge_ir::print::function_to_string(f, None));
            let driver = original.decls.func_by_name("drive").unwrap();
            let before = run_outcome(&original, driver, &[], 1000);
            assert!(before.result.is_ok());
            check_refines(&before, &run_outcome(&m, m.decls.func_by_name("drive").unwrap(), &[], 1000)).unwrap();
        }
    }

    #[test]
    fn narrow_halves_store_forwarding_survives_inlining() {
        // The callee is read-only on its own, but a widened load may not
        // forward from a narrow store in the caller once it is inlined.
        let template = r#"
func @read(i64) -> i64 local inlinehint {
block0(p: i64):
  lo = load.i16 notrap p
  hi = load.i16 notrap p+2
  a = uext.i64 lo
  b = uext.i64 hi
  s = iconst.i64 16
  h = ishl b, s
  r = bor a, h
  return r
}
func @caller(i64, i64, i16) -> i64 export {
block0(p: i64, q: i64, x: i16):
  STORE
  r = call @read(p)
  return r
}
func @drive() -> i64 export {
  ss0 = slot 8 align 8
block0:
  p = stack_addr ss0
  bits = iconst.i32 305419896
  store bits, p
  x = iconst.i16 17
  r = call @caller(p, p, x)
  return r
}
"#;
        for (write, narrow, wide) in [
            ("store x, q", 2, 0),
            ("store x, p", 1, 0),
            ("", 0, 1),
        ] {
            let src = template.replace("STORE", write);
            let original = parse_module(&src).unwrap();
            verify_module(&original).unwrap();
            let driver = original.decls.func_by_name("drive").unwrap();
            let before = run_outcome(&original, driver, &[], 1000);
            assert!(before.result.is_ok());
            for split_pipeline in [false, true] {
                let mut m = original.clone();
                if split_pipeline {
                    crate::optimize_module_early(&mut m, crate::OptLevel::O3, &mut |mid| {
                        let f = mid.body(mid.decls.func_by_name("caller").unwrap()).unwrap();
                        let ir = forge_ir::print::function_to_string(f, None);
                        assert!(f.pre_opt);
                        assert!(!f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Call { .. })), "callee was not inlined: {src}\n{ir}");
                        assert!(!f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::I32, .. })), "early body has a widened load: {src}\n{ir}");
                    });
                }
                crate::optimize_module(&mut m, crate::OptLevel::O3);
                verify_module(&m).unwrap();
                let id = m.decls.func_by_name("caller").unwrap();
                let f = m.body(id).unwrap();
                let ir = forge_ir::print::function_to_string(f, None);
                assert!(!f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Call { .. })), "callee was not inlined: {src}\n{ir}");
                assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::I32, .. })).count(), wide, "{src}\n{ir}");
                assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::I16, .. })).count(), narrow, "{src}\n{ir}");
                check_refines(&before, &run_outcome(&m, m.decls.func_by_name("drive").unwrap(), &[], 1000)).unwrap();
            }
        }
    }

    #[test]
    fn narrow_halves_read_only_leaf_is_revisited_late() {
        let source = r#"
func @read(i64) -> i64 export {
block0(p: i64):
  lo = load.i16 notrap p
  hi = load.i16 notrap p+2
  a = uext.i64 lo
  b = uext.i64 hi
  s = iconst.i64 16
  h = ishl b, s
  r = bor a, h
  return r
}
"#;
        let mut m = parse_module(source).unwrap();
        verify_module(&m).unwrap();
        crate::optimize_module_hooked(&mut m, crate::OptLevel::O3, Some(&mut |mid| {
            let f = mid.body(mid.decls.func_by_name("read").unwrap()).unwrap();
            assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::I16, .. })).count(), 2);
            assert!(!f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::I32, .. })));
        }));
        verify_module(&m).unwrap();
        let f = m.body(m.decls.func_by_name("read").unwrap()).unwrap();
        assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::I32, .. })).count(), 1);
        assert!(!f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::I16, .. })));
    }

    #[test]
    fn narrow_halves_reject_partially_overlapping_writes_of_any_width() {
        let src = r#"
func @f(i64, i64, i32, i64, i16, i8) -> i64 export {
block0(p: i64, q: i64, x: i32, y: i64, h: i16, b: i8):
  WRITE
  lo = load.i16 notrap p
  hi = load.i16 notrap p+2
  a = uext.i64 lo
  c = uext.i64 hi
  sh = iconst.i64 16
  t = ishl c, sh
  r = bor a, t
  return r
}
"#;
        for (write, should_join) in [
            ("store x, p+2", false),
            ("store x, p-2", false),
            ("store y, p+2", false),
            ("store x, q", false),
            ("store x, p", false),
            ("store aligned x, p", true),
            ("store x, p+4", true),
            ("store h, p+4", true),
            ("atomic_store relaxed x, q", false),
            ("old = atomic_rmw.i32 add relaxed q, x", false),
            ("old = atomic_cas.i32 seqcst q, x, x", false),
            ("n = iconst.i64 2\n  memcpy p, q, n", false),
            ("n = iconst.i64 2\n  memmove p, q, n", false),
            ("n = iconst.i64 2\n  memset p, b, n", false),
            ("n = iconst.i64 0\n  memset p, b, n", true),
            ("k = iconst.i64 4\n  d = iadd p, k\n  n = iconst.i64 2\n  memset d, b, n", true),
            ("memset p, b, y", false),
        ] {
            let text = src.replace("WRITE", write);
            let mut m = parse_module(&text).unwrap();
            verify_module(&m).unwrap();
            let f = m.bodies.iter_mut().flatten().next().unwrap();
            assert_eq!(join_bytes(f), should_join, "{text}");
            verify_module(&m).unwrap();
        }
    }

    #[test]
    fn narrow_halves_guard_calls_reaching_the_snapshot() {
        let helper = r#"
func @write(i64) local noinline {
block0(q: i64):
  x = iconst.i16 17
  store x, q
  return
}
"#;
        let read = "lo = load.i16 notrap p\n  hi = load.i16 notrap p+2\n  a = uext.i64 lo\n  b = uext.i64 hi\n  s = iconst.i64 16\n  h = ishl b, s\n  r = bor a, h";
        let before = format!("{helper}func @f(i64, i64) -> i64 export {{\nblock0(p: i64, q: i64):\n  call @write(q)\n  {read}\n  return r\n}}");
        let after = format!("{helper}func @f(i64, i64) -> i64 export {{\nblock0(p: i64, q: i64):\n  {read}\n  call @write(q)\n  return r\n}}");
        let branch = format!("{helper}func @f(i64, i64, i8) -> i64 export {{\nblock0(p: i64, q: i64,c: i8):\n  brif c, block1, block2\nblock1:\n  call @write(q)\n  jump block2\nblock2:\n  {read}\n  return r\n}}");
        let looped = format!("{helper}func @f(i64, i64, i64) -> i64 export {{\nblock0(p: i64,q: i64,n: i64):\n  one = iconst.i64 1\n  jump block1(n)\nblock1(i: i64):\n  {read}\n  call @write(q)\n  j = isub i, one\n  brif j, block1(j), block2\nblock2:\n  return r\n}}");
        let indirect_before = format!("func @f(i64, i64, i64) -> i64 export {{\n  sig0 = (i64) -> i64\nblock0(p: i64,q: i64,addr: i64):\n  x = call_indirect sig0, addr(q)\n  {read}\n  return r\n}}");
        let indirect_after = format!("func @f(i64, i64, i64) -> i64 export {{\n  sig0 = (i64) -> i64\nblock0(p: i64,q: i64,addr: i64):\n  {read}\n  x = call_indirect sig0, addr(q)\n  return r\n}}");
        for (text, should_join) in [(&before, false), (&after, true), (&branch, false), (&looped, false),
            (&indirect_before, false), (&indirect_after, true)]
        {
            let mut m = parse_module(text).unwrap();
            verify_module(&m).unwrap();
            let id = m.decls.func_by_name("f").unwrap();
            let f = m.bodies[id.index()].as_mut().unwrap();
            assert_eq!(join_bytes(f), should_join, "{text}");
            verify_module(&m).unwrap();
        }
    }

    #[test]
    fn narrow_halves_guard_noninlined_writes_at_o3() {
        let template = r#"
func @write(i64) local noinline {
block0(q: i64):
  x = iconst.i16 17
  store x, q
  SECOND
  return
}
func @caller(i64, i64) -> i64 export {
block0(p: i64, q: i64):
  BEFORE
  lo = load.i16 notrap p
  hi = load.i16 notrap p+2
  a = uext.i64 lo
  b = uext.i64 hi
  sh = iconst.i64 16
  h = ishl b, sh
  r = bor a, h
  AFTER
  return r
}
func @drive() -> i64 export {
  ss0 = slot 8 align 8
block0:
  p = stack_addr ss0
  bits = iconst.i32 305419896
  store bits, p
  r = call @caller(p, p)
  return r
}
"#;
        for both in [false, true] {
            for call_before in [true, false] {
                let text = template.replace("SECOND", if both { "store x, q+2" } else { "" })
                    .replace("BEFORE", if call_before { "call @write(q)" } else { "" })
                    .replace("AFTER", if call_before { "" } else { "call @write(q)" });
                let original = parse_module(&text).unwrap();
                verify_module(&original).unwrap();
                let mut m = original.clone();
                crate::optimize_module(&mut m, crate::OptLevel::O3);
                verify_module(&m).unwrap();
                let f = m.body(m.decls.func_by_name("caller").unwrap()).unwrap();
                let ir = forge_ir::print::function_to_string(f, None);
                assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Call { .. })).count(), 1, "{text}\n{ir}");
                assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::I32,.. })).count(), usize::from(!call_before), "{text}\n{ir}");
                assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::I16,.. })).count(), if call_before { 2 } else { 0 }, "{text}\n{ir}");
                let driver = original.decls.func_by_name("drive").unwrap();
                let writes_before_reads = f.layout_insts().find_map(|(_, i)| match *f.inst(i) {
                    InstData::Call { .. } => Some(true),
                    InstData::Load { .. } => Some(false),
                    _ => None,
                }).unwrap();
                assert_eq!(writes_before_reads, call_before, "{ir}");
                let before = run_outcome(&original, driver, &[], 1000);
                assert!(before.result.is_ok());
                check_refines(&before, &run_outcome(&m, m.decls.func_by_name("drive").unwrap(), &[], 1000)).unwrap();
            }
        }
    }

    #[test]
    fn narrow_halves_allow_proven_nonwriting_calls() {
        let text = r#"
func @observe(i64) -> i16 local noinline {
block0(q: i64):
  x = load.i16 notrap q
  return x
}
func @caller(i64, i64) -> i64 export {
block0(p: i64, q: i64):
  x = call @observe(q)
  lo = load.i16 notrap p
  hi = load.i16 notrap p+2
  a = uext.i64 lo
  b = uext.i64 hi
  sh = iconst.i64 16
  h = ishl b, sh
  r = bor a, h
  e = uext.i64 x
  result = bxor r, e
  return result
}
"#;
        let mut m = parse_module(text).unwrap();
        verify_module(&m).unwrap();
        crate::optimize_module(&mut m, crate::OptLevel::O3);
        verify_module(&m).unwrap();
        let f = m.body(m.decls.func_by_name("caller").unwrap()).unwrap();
        let ir = forge_ir::print::function_to_string(f, None);
        assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Call { .. })).count(), 1, "{ir}");
        assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::I32,.. })).count(), 1, "{ir}");
    }

    #[test]
    fn narrow_halves_use_readonly_call_facts_for_private_slots() {
        let text = r#"
func @observe_and_write(i64, i64) -> i16 local noinline {
block0(p: i64, q: i64):
  x = load.i16 notrap p
  store x, q
  return x
}
func @caller(i64, i32) -> i64 export {
  ss0 = slot 8 align 8
block0(q: i64, bits: i32):
  p = stack_addr ss0
  store aligned bits, p
  x = call @observe_and_write(p, q)
  lo = load.i16 notrap p
  hi = load.i16 notrap p+2
  a = uext.i64 lo
  b = uext.i64 hi
  sh = iconst.i64 16
  h = ishl b, sh
  r = bor a, h
  e = uext.i64 x
  result = bxor r, e
  return result
}
"#;
        let mut m = parse_module(text).unwrap();
        verify_module(&m).unwrap();
        let summaries = crate::fnattr::solve_module(&m.bodies, &m.decls).unwrap();
        let callee = m.decls.func_by_name("observe_and_write").unwrap();
        let summary = summaries.get(callee).unwrap();
        assert!(!summary.no_write && summary.arg_readonly(0));
        let id = m.decls.func_by_name("caller").unwrap();
        let cx = crate::PassCtx {
            decls: &m.decls, level: crate::OptLevel::O3,
            attrs: Some(crate::fnattr::AttrView { table: &summaries, hidden: None }),
        };
        let f = m.bodies[id.index()].as_mut().unwrap();
        assert!(join_bytes_with_ctx(f, Some(&cx)), "{}", forge_ir::print::function_to_string(f, None));
        assert!(f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::I32,.. })));
        verify_module(&m).unwrap();
    }

    #[test]
    fn narrow_halves_o3_unknown_alias_wide_store_stays_narrow() {
        let text = r#"
func @caller(i64, i64, i32) -> i64 export {
block0(p: i64, q: i64, x: i32):
  store x, q+2
  lo = load.i16 notrap p
  hi = load.i16 notrap p+2
  a = uext.i64 lo
  b = uext.i64 hi
  sh = iconst.i64 16
  h = ishl b, sh
  r = bor a, h
  return r
}
func @drive() -> i64 export {
  ss0 = slot 8 align 8
block0:
  p = stack_addr ss0
  bits = iconst.i64 305419896
  store bits, p
  x = iconst.i32 65555
  r = call @caller(p, p, x)
  return r
}
"#;
        let original = parse_module(text).unwrap();
        verify_module(&original).unwrap();
        let mut m = original.clone();
        crate::optimize_module(&mut m, crate::OptLevel::O3);
        verify_module(&m).unwrap();
        let f = m.body(m.decls.func_by_name("caller").unwrap()).unwrap();
        let ir = forge_ir::print::function_to_string(f, None);
        assert!(!f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::I32,.. })), "{ir}");
        assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::I16,.. })).count(), 2, "{ir}");
        let before = run_outcome(&original, original.decls.func_by_name("drive").unwrap(), &[], 1000);
        assert!(before.result.is_ok());
        check_refines(&before, &run_outcome(&m, m.decls.func_by_name("drive").unwrap(), &[], 1000)).unwrap();
    }

    #[test]
    fn narrow_halves_leave_intermediate_byte_assembly_available() {
        for tail in [
            "c = load.i8 notrap q\n  ec = uext.i32 c\n  s16 = iconst.i32 16\n  hc = ishl ec, s16\n  r = bor pair, hc",
            "s = iconst.i32 8\n  r = ishl pair, s",
            "m = iconst.i32 255\n  r = band pair, m",
        ] {
            let src = format!("func @f(i64, i64) -> i32 export {{
block0(p: i64, q: i64):
  lo = load.i8 notrap p
  hi = load.i8 notrap p+1
  a = uext.i32 lo
  b = uext.i32 hi
  s8 = iconst.i32 8
  h = ishl b, s8
  pair = bor a, h
  {tail}
  return r
}}");
            let mut m = parse_module(&src).unwrap();
            verify_module(&m).unwrap();
            let f = m.bodies.iter_mut().flatten().next().unwrap();
            assert!(!join_bytes(f), "{src}");
        }
    }

    #[test]
    fn narrow_halves_reject_observable_changes_and_shared_inputs() {
        let base = r#"
func @f(i64, i64) -> i64 export {
block0(p: i64, q: i64):
  lo = load.i16 notrap aligned p
  GAP
  hi = load.i16 notrap aligned p+2
  a = uext.i64 lo
  b = uext.i64 hi
  sh = iconst.i64 16
  h = ishl b, sh
  r = bor a, h
  TAIL
}
"#;
        for (gap, tail, lo, hi, should) in [
            ("", "return r", "load.i16 notrap aligned p", "load.i16 notrap aligned p+2", true),
            ("z = iconst.i16 1\n  store z, p+2", "return r", "load.i16 notrap aligned p", "load.i16 notrap aligned p+2", false),
            ("fence acquire", "return r", "load.i16 notrap aligned p", "load.i16 notrap aligned p+2", false),
            ("ignored = atomic_load.i16 acquire p", "return r", "load.i16 notrap aligned p", "load.i16 notrap aligned p+2", false),
            ("ignored = load.i16 notrap volatile p", "return r", "load.i16 notrap aligned p", "load.i16 notrap aligned p+2", false),
            ("", "return r", "load.i16 volatile notrap p", "load.i16 notrap aligned p+2", false),
            ("", "return r", "load.i16 aligned p", "load.i16 notrap aligned p+2", false),
            ("", "return r", "load.i16 notrap aligned p", "load.i16 notrap aligned p+4", false),
            ("", "return r", "load.i16 notrap aligned p", "load.i16 notrap aligned q+2", false),
            ("", "out = bxor r, a\n  return out", "load.i16 notrap aligned p", "load.i16 notrap aligned p+2", false),
            ("", "out = bxor r, b\n  return out", "load.i16 notrap aligned p", "load.i16 notrap aligned p+2", false),
            ("", "out = bxor r, h\n  return out", "load.i16 notrap aligned p", "load.i16 notrap aligned p+2", false),
            ("jump block1\nblock1:", "return r", "load.i16 notrap aligned p", "load.i16 notrap aligned p+2", false),
        ] {
            let src = base.replace("load.i16 notrap aligned p+2", "HIGH").replace("load.i16 notrap aligned p", lo)
                .replace("HIGH", hi).replace("GAP", gap).replace("TAIL", tail);
            let mut m = parse_module(&src).unwrap();
            verify_module(&m).unwrap();
            let f = m.bodies.iter_mut().flatten().next().unwrap();
            assert_eq!(join_bytes(f), should, "{src}");
            verify_module(&m).unwrap();
        }
    }

    #[test]
    fn four_word_load_preserves_aliasing_and_ordered_accesses() {
        for assembly in [THROUGH_SLOT, THROUGH_LANES] {
            let source = READ.replace("ASSEMBLE", assembly);
            for blocked in [
                source.replace("  b = load", "  store a, p+8\n  b = load"),
                source.replace("  b = load", "  ignored = atomic_load.i32 acquire p\n  b = load"),
                source.replace("load.i32 aligned p+8", "load.i32 volatile aligned p+8"),
                source.replace("d = load.i32 notrap aligned p+16", "d = load.i32 notrap aligned p+20"),
            ] {
                check(&blocked, false);
            }
        }
        check(&READ.replace("ASSEMBLE", &THROUGH_LANES.replace("c, 2", "c, 3")), false);
        check(&READ.replace("ASSEMBLE", &THROUGH_LANES.replace("  result =", "  store first, p\n  result =")), false);
    }

    #[test]
    fn contiguous_float_lane_assemblies_become_v128_loads() {
        let f32_lanes = r#"
func @f(i64) -> v128 export {
block0(p: i64):
  a = load.f32 notrap p+4
  b = load.f32 notrap p+8
  c = load.f32 notrap p+12
  d = load.f32 notrap p+16
  v0 = splat.f32x4 a
  v1 = insertlane.f32x4 v0, b, 1
  v2 = insertlane.f32x4 v1, c, 2
  r = insertlane.f32x4 v2, d, 3
  return r
}
"#;
        let f32_slot = r#"
func @f(i64) -> v128 export {
  ss0 = slot 16 align 16
block0(p: i64):
  a = load.f32 notrap p+4
  b = load.f32 notrap p+8
  c = load.f32 notrap p+12
  d = load.f32 notrap p+16
  q = stack_addr ss0
  store notrap stack a, q
  store notrap stack b, q+4
  store notrap stack c, q+8
  store notrap stack d, q+12
  r = load.v128 notrap stack q
  return r
}
"#;
        let f64_lanes = r#"
func @f(i64) -> v128 export {
block0(p: i64):
  a = load.f64 notrap p+8
  b = load.f64 notrap p+16
  v0 = splat.f64x2 a
  r = insertlane.f64x2 v0, b, 1
  return r
}
"#;
        for src in [f32_lanes, f32_slot, f64_lanes] {
            let mut m = parse_module(src).unwrap();
            verify_module(&m).unwrap();
            let id = m.decls.func_by_name("f").unwrap();
            let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
            crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
            verify_module(&m).unwrap();
            let f = m.body(id).unwrap();
            assert!(
                f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::V128, .. })),
                "expected v128 load:\n{}",
                forge_ir::print::function_to_string(f, None)
            );
            assert!(
                !f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::InsertLane { .. })),
                "expected lane inserts gone:\n{}",
                forge_ir::print::function_to_string(f, None)
            );
        }
    }
}
