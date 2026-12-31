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
//! Adjacent words can pass through a temporary or lane inserts. Also
//! recognize complete vectors assembled from byte and halfword loads.
//! Both targets are little-endian. The lowest address supplies lane zero.

use forge_ir::*;
use smallvec::SmallVec;

use crate::devirt::DataReader;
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
            VecShape::I8x16 => 16,
            VecShape::I16x8 => 8,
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
fn inserted_lanes(f: &Function, mut i: Inst, shape: VecShape, count: usize) -> Option<([Value; 16], SmallVec<[Value; 15]>)> {
    let mut lanes = [Value::INVALID; 16];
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

/// Find one contiguous read supplying the parts in address order.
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

/// An integer put together byte by byte is the value the bytes come from, or
/// one load when they are adjacent in memory (both targets are
/// little-endian), with a `bswap` when they are in the reverse order:
///
/// ```text
/// a = load.i32 p               w = load.i64 p
/// b = load.i32 p+4        =>
/// w = uext a | uext b << 32
/// ```
/// The loads are in the block of the `or`, and nothing writes memory or
/// synchronizes between the first of them and the `or`, where the wide load
/// goes.
///
/// A store of one part is forwarded to a load of that part, not to a wider
/// load, which waits for the store to reach the cache (about 12 more cycles
/// on Zen 4). The store may be in a caller or go through another pointer, so
/// the function alone does not tell. This entry point only joins the two
/// halves of a 64-bit word or bytes covered by one of the original loads.
pub fn join_bytes(f: &mut Function) -> bool {
    join_bytes_with_policy(f, false, None)
}

/// The C, LLVM IR and Go frontends also assemble words from individual bytes.
/// With module data, the fallback can join two narrow halves proved to
/// lie within an immutable table. Leave wider parts of arbitrary pointers
/// to `load_combine` because CSE can rebuild an early wide load from its
/// narrow inputs before they are removed.
pub(crate) fn join_bytes_with_policy(f: &mut Function, byte_loads: bool, data: Option<&DataReader>) -> bool {
    let mut pairs = Vec::new();
    let mut changed = false;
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
            let Some((source, swapped)) = find_source(f, b, k, ty, byte_loads) else {
                if let Some(data) = data && let Some(pair) = loaded_halves(f, or, data) {
                    pairs.push(pair);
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
        // An earlier byte join may have rewritten a candidate's operands.
        if let Some(data) = data {
            pairs = pairs.into_iter().filter_map(|p| loaded_halves(f, p.or, data)).collect();
        }
    }
    changed |= join_loaded_halves(f, pairs);
    changed
}

/// The two loads, their zero extensions and the shift must all die when
/// the OR is replaced. Its result may have more than one reader.
struct LoadedHalves {
    inputs: [Inst; 5],
    or: Inst,
    addr: Value,
    offset: i32,
    wide: Type,
    flags: MemFlags,
}

/// Match `uext(lo) | (uext(hi) << half_bits)`, including a result wider
/// than the packed word. On little-endian targets the low half must have
/// the lower address, regardless of which load executes first.
fn loaded_halves(f: &Function, or: Inst, data: &DataReader) -> Option<LoadedHalves> {
    let InstData::Binary { op: BinaryOp::Bor, args: [a, b] } = *f.inst(or) else { return None };
    let result = f.first_result(or);
    if f.resolve(result) != result {
        return None;
    }
    let extension = |v| {
        let i = f.value_inst(v)?;
        let InstData::Unary { op: UnaryOp::Uext, arg, .. } = *f.inst(i) else { return None };
        Some((i, arg))
    };
    for (lo, hi) in [(a, b), (b, a)] {
        let Some(shift) = f.value_inst(hi) else { continue };
        let InstData::Binary { op: BinaryOp::Ishl, args: [x, n] } = *f.inst(shift) else { continue };
        let (le, lo) = extension(lo)?;
        let (he, hi) = extension(x)?;
        let half = f.value_type(lo);
        let wide = match half {
            Type::I8 => Type::I16,
            Type::I16 => Type::I32,
            _ => return None,
        };
        let (_, amount) = iconst_of(f, n).or_else(|| {
            let InstData::Unary { op: UnaryOp::Uext, arg, .. } = *f.value_inst_data(n)? else { return None };
            iconst_of(f, arg)
        })?;
        if amount != u128::from(half.bits()) || f.value_type(result).bits() < wide.bits() {
            return None;
        }
        let (loads, addr, offset, flags) = wide_load(f, &[lo, hi], half)?;
        if !flags.contains(MemFlags::NOTRAP) || !immutable_table(f, data, addr, offset, wide) {
            return None;
        }
        return Some(LoadedHalves { inputs: [loads[0], loads[1], le, he, shift], or, addr, offset, wide, flags });
    }
    None
}

/// A caller may have just stored one field even through a readonly argument.
/// Require a final read-only definition and prove that every possible index
/// stays inside plain bytes of that table, including the last high half.
fn immutable_table(f: &Function, data: &DataReader, addr: Value, offset: i32, wide: Type) -> bool {
    let Some(&InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) = f.value_inst_data(addr) else { return false };
    for (base, index) in [(x, y), (y, x)] {
        let Some(&InstData::SymbolAddr { sym: Symbol::Data(d), offset: addend }) = f.value_inst_data(base) else {
            continue;
        };
        // Bound (i & mask) << shift without wrapping at pointer width.
        let (index, scale) = match f.value_inst_data(index) {
            Some(&InstData::Binary { op: BinaryOp::Ishl, args: [v, n] }) => {
                let Some((_, shift)) = iconst_of(f, n) else { continue };
                if shift >= u128::from(f.ptr_ty().bits()) {
                    continue;
                }
                (v, 1u128 << shift)
            }
            _ => (index, 1),
        };
        let Some(&InstData::Binary { op: BinaryOp::Band, args }) = f.value_inst_data(index) else { continue };
        let Some((_, mask)) = args.into_iter().find_map(|v| iconst_of(f, v)) else { continue };
        let start = i64::from(addend) + i64::from(offset);
        let Some(max) = mask.checked_mul(scale).and_then(|m| i64::try_from(m).ok()) else { continue };
        let Some(len) = max.checked_add(i64::from(wide.bytes())) else { continue };
        if f.ptr_32 && start.checked_add(len).is_none_or(|end| end > 1 << 32) {
            continue;
        }
        let Ok(len) = usize::try_from(len) else { continue };
        return data.read_plain_bytes(f.ptr_32, d, start, len).is_some();
    }
    false
}

/// Take the snapshot at the first load. No store, call, synchronization
/// or possibly trapping instruction may separate the two loads.
fn join_loaded_halves(f: &mut Function, pairs: Vec<LoadedHalves>) -> bool {
    if pairs.is_empty() {
        return false;
    }
    let uses = use_counts(f);
    let mut positions = vec![(Block::INVALID, 0); f.insts.len()];
    let mut assembly_inputs = BitSet::new(f.values.len());
    for &b in &f.layout {
        for (pos, &i) in f.block_insts(b).iter().enumerate() {
            positions[i.index()] = (b, pos);
            // Keep the original byte sources available to larger assemblies
            // that a later pass may be able to finish.
            match *f.inst(i) {
                InstData::Binary {
                    op: BinaryOp::Bor | BinaryOp::Band | BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr,
                    args,
                } => {
                    for v in args {
                        assembly_inputs.insert(f.resolve(v).index());
                    }
                }
                InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext | UnaryOp::Trunc | UnaryOp::Bswap, arg, .. } => {
                    assembly_inputs.insert(f.resolve(arg).index());
                }
                _ => {}
            }
        }
    }
    let mut removed = BitSet::new(f.insts.len());
    for pair in pairs {
        let old = f.first_result(pair.or);
        if uses[old.index()] == 0 || assembly_inputs.contains(old.index())
            || pair.inputs.iter().any(|&i| uses[f.first_result(i).index()] != 1)
        {
            continue;
        }
        let [ll, hl, ..] = pair.inputs;
        let (b, lo) = positions[ll.index()];
        let (other, hi) = positions[hl.index()];
        if !b.is_valid() || b != other || lo.abs_diff(hi) > BYTES_WINDOW {
            continue;
        }
        let (first, last) = (lo.min(hi), lo.max(hi));
        if !f.block_insts(b)[first + 1..last].iter().all(|&i| match f.inst(i) {
            InstData::Load { flags, .. } => flags.contains(MemFlags::NOTRAP) && !flags.contains(MemFlags::VOLATILE),
            InstData::TlsAddr { .. } => false,
            d => d.is_pure(),
        }) {
            continue;
        }
        // Single-use inputs make the pairs disjoint. Reuse the two slots
        // so other positions stay valid even for interleaved pairs.
        let ty = f.value_type(old);
        let load = InstData::Load { ty: pair.wide, flags: pair.flags, addr: pair.addr, offset: pair.offset };
        let (ld, mut value) = make1(f, load, pair.wide);
        f.copy_loc(f.block_insts(b)[first], ld);
        f.blocks[b.index()].insts[first] = ld;
        if ty != pair.wide {
            let (ext, v) = make1(f, InstData::Unary { op: UnaryOp::Uext, ty, arg: value }, ty);
            f.copy_loc(f.block_insts(b)[last], ext);
            f.blocks[b.index()].insts[last] = ext;
            value = v;
        }
        f.replace_uses(old, value);
        removed.insert(pair.or.index());
        for i in pair.inputs {
            removed.insert(i.index());
        }
    }
    if removed.is_empty() {
        return false;
    }
    for &b in &f.layout {
        f.blocks[b.index()].insts.retain(|i| !removed.contains(i.index()));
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
fn find_source(
    f: &Function,
    b: Block,
    k: usize,
    ty: Type,
    byte_loads: bool,
) -> Option<(Source, bool)> {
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
    let mut parts: SmallVec<[(i64, i64); 8]> = SmallVec::new();
    for &(v, i) in &bytes {
        let (inst, fl, p, offset) = load(v)?;
        if p != addr {
            return None;
        }
        flags = flags.common(fl);
        offsets.push(offset + i as i64);
        if !loads.contains(&inst) {
            loads.push(inst);
            parts.push((offset, offset + i64::from(f.value_type(v).bytes())));
        }
    }
    let swapped = offsets[0] > offsets[1];
    if swapped {
        offsets.reverse();
    }
    if !offsets.windows(2).all(|w| w[1] == w[0] + 1) {
        return None;
    }
    let (start, end) = (offsets[0], offsets[n - 1] + 1);
    let window = if parts.iter().any(|&(lo, hi)| lo <= start && end <= hi)
        || byte_loads && parts.iter().all(|&(lo, hi)| hi == lo + 1)
    {
        BYTES_WINDOW
    } else if is_two_halves(f, insts[k], &loads) {
        WINDOW
    } else {
        return None;
    };
    // Nothing between the first load and the `or` may write memory or
    // synchronize: the wide load goes at the `or`, so a part would move
    // below a synchronizing access, and read what it publishes.
    let mut left = loads.len();
    for &i in insts[k.saturating_sub(window)..k].iter().rev() {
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

/// Whether the `or`, whose bytes are all in `loads`, is
/// `uext lo | uext hi << 32` of two 4-byte loads.
fn is_two_halves(f: &Function, or: Inst, loads: &[Inst]) -> bool {
    let InstData::Binary { op: BinaryOp::Bor, args } = *f.inst(or) else { return false };
    let data = |v: Value| f.value_inst_data(f.resolve(v)).copied();
    args.iter().all(|&v| {
        let v = match data(v) {
            Some(InstData::Binary { op: BinaryOp::Ishl, args: [x, _] }) => x,
            _ => v,
        };
        matches!(data(v), Some(InstData::Unary { op: UnaryOp::Uext, arg, .. })
            if f.value_type(arg) == Type::I32 && f.value_inst(f.resolve(arg)).is_some_and(|i| loads.contains(&i)))
    })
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
    fn narrow_lane_assemblies_require_contiguous_uninterrupted_loads() {
        for (ty, count, step) in [("i8", 16, 1), ("i16", 8, 2)] {
            let shape = format!("{ty}x{count}");
            let mut series = String::new();
            for lane in 0..count {
                series.push_str(&format!("  x{lane} = load.{ty} p+{}\n", 4 + step * lane));
            }
            series.push_str(&format!("  v0 = splat.{shape} x0\n"));
            for lane in 1..count {
                let name = if lane == count - 1 { "result".to_string() } else { format!("v{lane}") };
                series.push_str(&format!("  {name} = insertlane.{shape} v{}, x{lane}, {lane}\n", lane - 1));
            }
            let start = READ.find("  a = load").unwrap();
            let end = READ.find("  return result").unwrap();
            let ir = format!("{}{}{}", &READ[..start], series, &READ[end..]);
            check(&ir, true);
            let mut module = parse_module(&ir).unwrap();
            let id = module.decls.func_by_name("read").unwrap();
            let f = module.bodies[id.index()].as_mut().unwrap();
            let cx = crate::PassCtx { decls: &module.decls, level: crate::OptLevel::O2, attrs: None };
            crate::instcombine::run(f, &cx);
            assert!(f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Load { ty: Type::V128, .. })));
            check(&ir.replace("  x4 =", "  store x0, p+4\n  x4 ="), false);
            check(&ir.replace(&format!("x3 = load.{ty} "), &format!("x3 = load.{ty} volatile ")), false);
            check(&ir.replace(&format!("p+{}\n", 4 + step * 3), "p+3\n"), false);
        }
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
        const HALVES: &str = "
  a = load.i32 notrap aligned p
  b = load.i32 notrap aligned p+4
  ea = uext.i64 a
  eb = uext.i64 b
  s = iconst.i64 32
  h = ishl eb, s
  r = bor ea, h";
        // The two low bytes of a word, the first one on top.
        const NARROWER: &str = "
  v = load.i32 notrap p+4
  s = iconst.i32 8
  t = ushr v, s
  a = trunc.i8 t
  b = trunc.i8 v
  ea = uext.i16 a
  eb = uext.i16 b
  c = iconst.i16 8
  h = ishl eb, c
  r = bor ea, h";
        let load = |ty: Type, offset: i32| (ty, offset, false);
        let swapped = |ty: Type, offset: i32| (ty, offset, true);
        for (body, ty, value, joined) in [
            (HALVES.to_string(), Type::I64, 0x0807_0605_0403_0201, Some(load(Type::I64, 0))),
            (NARROWER.to_string(), Type::I16, 0x0506, Some(swapped(Type::I16, 4))),
            // Wider than its parts, one of which a store may just have written.
            (U16S.to_string(), Type::I32, 0x0403_0201, None),
            (REVERSED.to_string(), Type::I16, 0x0405, None),
            (VALUE.to_string(), Type::I32, 0x0807_0605, Some(load(Type::I32, 4))),
            (VALUE_REVERSED.to_string(), Type::I16, 0x0102, Some(swapped(Type::I16, 0))),
            // The halves p, p+3.
            (HALVES.replace("aligned p+4", "p+3"), Type::I64, 0x0706_0504_0403_0201, None),
            // Another base address.
            (HALVES.replace("aligned p+4", "q"), Type::I64, 0x0504_0302_0403_0201, None),
            (HALVES.replace("load.i32 notrap aligned p+4", "load.i32 volatile notrap aligned p+4"), Type::I64, 0x0807_0605_0403_0201, None),
            // The first half is read before the second is written.
            (HALVES.replace("  b = load", "  store a, p+4\n  b = load"), Type::I64, 0x0403_0201_0403_0201, None),
            // The halves the other way round.
            (HALVES.replace("ishl eb", "ishl ea").replace("bor ea", "bor eb"), Type::I64, 0x0403_0201_0807_0605, None),
            // Byte 1 of the `or` comes from both sides.
            (VALUE.replace("ishl t, s", "ishl t, e").replace("  t = ", "  e = iconst.i32 8\n  t = "), Type::I32, 0x0008_0705, None),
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

    /// A store of one part, then a wider load over it, is not forwarded. The
    /// store may be in the caller, where `@read` cannot see it, so the parts
    /// stay apart at every level, in a loop that only reads as well. The
    /// halves of a 64-bit word are one load.
    #[test]
    fn parts_a_store_may_have_just_written_stay_apart() {
        let m = |name: &str, ty: &str, half: &str, bytes: u32| format!(r#"
func @{name}(i64) -> {ty} export noinline {{
block0(p: i64):
  lo = load.{half} notrap aligned p+8
  hi = load.{half} notrap aligned p+{}
  el = uext.{ty} lo
  eh = uext.{ty} hi
  s = iconst.{ty} {}
  sh = ishl eh, s
  r = bor el, sh
  return r
}}
func @{name}_after_store(i64, i64, i64) -> i64 export {{
block0(p: i64, n: i64, x: i64):
  zero = iconst.i64 0
  jump block1(zero, x)
block1(i: i64, y: i64):
  more = icmp ult i, n
  brif more, block2, block3
block2:
  part = trunc.{half} y
  store notrap aligned part, p+8
  t = call @{name}(p)
  w = uext.i64 t
  z = iadd w, i
  one = iconst.i64 1
  j = iadd i, one
  jump block1(j, z)
block3:
  return y
}}
func @{name}_chain(i64, i64, i64) -> i64 export {{
block0(p: i64, n: i64, x: i64):
  zero = iconst.i64 0
  jump block1(zero, x)
block1(i: i64, y: i64):
  more = icmp ult i, n
  brif more, block2, block3
block2:
  three = iconst.i64 4
  scaled = ishl y, three
  q = iadd p, scaled
  lo = load.{half} notrap aligned q+8
  hi = load.{half} notrap aligned q+{}
  el = uext.{ty} lo
  eh = uext.{ty} hi
  s = iconst.{ty} {}
  sh = ishl eh, s
  r = bor el, sh
  w = uext.i64 r
  one = iconst.i64 1
  j = iadd i, one
  jump block1(j, w)
block3:
  return y
}}
"#, 8 + bytes, bytes * 8, 8 + bytes, bytes * 8);
        for level in [crate::OptLevel::O1, crate::OptLevel::O2, crate::OptLevel::O3] {
            for (ty, half, bytes) in [("i32", "i16", 2), ("i16", "i8", 1)] {
                let mut module = parse_module(&m("read", ty, half, bytes)).unwrap();
                verify_module(&module).unwrap();
                crate::optimize_module(&mut module, level);
                verify_module(&module).unwrap();
                for (_, f) in module.defined_funcs() {
                    let wide = f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Load { ty, .. } if ty.bytes() > bytes));
                    assert!(!wide, "{level:?}:\n{}", forge_ir::print::function_to_string(f, None));
                }
            }
        }
        let mut words = parse_module(&m("read", "i64", "i32", 4).replace("uext.i64 t\n", "iadd t, zero\n").replace("uext.i64 r\n", "iadd r, zero\n")).unwrap();
        verify_module(&words).unwrap();
        crate::optimize_module(&mut words, crate::OptLevel::O2);
        for (_, f) in words.defined_funcs() {
            let loads: Vec<Type> = f.layout_insts().filter_map(|(_, i)| match *f.inst(i) {
                InstData::Load { ty, .. } => Some(ty),
                _ => None,
            }).collect();
            assert!(loads.iter().all(|&ty| ty == Type::I64), "{}", forge_ir::print::function_to_string(f, None));
        }
    }

    const TABLE: &str = r#"
data @tab local rodata align 4 = "abcdefghijklmnoP"
func @read(i64) -> i64 export {
block0(i: i64):
  tab = symbol_addr @tab
  mask = iconst.i64 12
  idx = band i, mask
  p = iadd tab, idx
  hi = load.i16 notrap aligned p+2
  lo = load.i16 notrap aligned p
  a = uext.i64 lo
  b = uext.i64 hi
  s = iconst.i64 16
  h = ishl b, s
  r = bor a, h
  return r
}
"#;

    fn join_table(f: &mut Function, decls: &ModuleDecls) -> bool {
        let data = DataReader::new(decls);
        join_bytes_with_policy(f, crate::load_combine::joins_any_parts(f, decls), Some(&data))
    }

    fn scaled_table(mask: u64, shift: u32) -> String {
        let address = format!("  n = iconst.i64 {shift}\n  off = ishl idx, n\n  p = iadd off, tab");
        TABLE.replace("i64 12", &format!("i64 {mask}")).replace("  p = iadd tab, idx", &address)
    }

    #[test]
    fn indexed_immutable_table_pairs() {
        let bytes = TABLE.replace("i16", "i8").replace("p+2", "p+1")
            .replace("i64 16", "i64 8").replace("i64 12", "i64 14");
        let narrow = bytes.replace(" -> i64", " -> i16").replace("uext.i64", "uext.i16")
            .replace("s = iconst.i64 8", "n = iconst.i8 8\n  s = uext.i16 n");
        // Both halfwords are aligned, but their packed word need not be.
        let unaligned = TABLE.replace("local rodata", "hidden rodata")
            .replace("symbol_addr @tab", "symbol_addr @tab+2")
            .replace("i64 12", "i64 10").replace("bor a, h", "bor h, a")
            .replace("lo = load.i16 notrap", "lo = load.i16 readonly notrap");
        for (src, wide) in [
            (TABLE.to_owned(), Type::I32),
            (scaled_table(3, 2), Type::I32),
            (bytes, Type::I16),
            (narrow, Type::I16),
            (unaligned, Type::I32),
            (format!("ptr32\n{}", TABLE.replace("i64", "i32")), Type::I32),
        ] {
            let original = parse_module(&src).unwrap();
            verify_module(&original).unwrap();
            let id = original.decls.func_by_name("read").unwrap();
            for pipeline in [false, true] {
                let mut m = original.clone();
                if pipeline {
                    crate::optimize_module(&mut m, crate::OptLevel::O3);
                } else {
                    assert!(join_table(m.bodies[id.index()].as_mut().unwrap(), &m.decls));
                }
                verify_module(&m).unwrap();
                let f = m.body(id).unwrap();
                let loads: Vec<_> = f.layout_insts().filter_map(|(_, i)| match *f.inst(i) {
                    InstData::Load { ty, .. } => Some(ty),
                    _ => None,
                }).collect();
                assert_eq!(loads, [wide], "{}", forge_ir::print::function_to_string(f, None));
                if !pipeline {
                    assert!(f.layout_insts().any(|(_, i)| matches!(f.inst(i),
                        InstData::Load { flags, .. } if *flags == MemFlags::NOTRAP
                    )));
                }
                for i in (0..16).chain([u64::MAX]) {
                    let args = [forge_interp::Val::new(f.ptr_ty(), i.into())];
                    let before = run_outcome(&original, id, &args, 1000);
                    assert!(before.result.is_ok());
                    check_refines(&before, &run_outcome(&m, id, &args, 1000)).unwrap();
                }
            }
        }
    }

    #[test]
    fn interleaved_table_pairs_survive_a_byte_join() {
        let src = TABLE.replace("i64 12", "i64 8")
            .replace("idx = band i, mask", "j = bor i, i\n  idx = band j, mask")
            .replace("  hi =", "  x = load.i16 notrap p+4\n  hi =")
            .replace("  lo =", "  y = load.i16 notrap p+6\n  lo =")
            .replace("  return r", "  c = uext.i64 x
  d = uext.i64 y
  t = ishl d, s
  w = bor c, t
  sum = iadd r, w
  return sum");
        let original = parse_module(&src).unwrap();
        verify_module(&original).unwrap();
        let id = original.decls.func_by_name("read").unwrap();
        let mut m = original.clone();
        let f = m.bodies[id.index()].as_mut().unwrap();
        assert!(join_table(f, &m.decls));
        let offsets: Vec<_> = f.layout_insts().filter_map(|(_, i)| match *f.inst(i) {
            InstData::Load { ty, offset, .. } => Some((ty, offset)),
            _ => None,
        }).collect();
        assert_eq!(offsets, [(Type::I32, 4), (Type::I32, 0)]);
        assert!(!f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Binary { op: BinaryOp::Bor, .. })));
        verify_module(&m).unwrap();
        for i in [0, 8] {
            let args = [forge_interp::Val::u64(i)];
            let before = run_outcome(&original, id, &args, 1000);
            assert!(before.result.is_ok());
            check_refines(&before, &run_outcome(&m, id, &args, 1000)).unwrap();
        }
    }

    #[test]
    fn indexed_table_calls_preserve_the_original_snapshot() {
        let writer = r#"
func @write(i64) local noinline {
block0(q: i64):
  x = iconst.i16 17
  store x, q
  return
}
"#;
        for immutable in [false, true] {
            for (at, position) in [("  hi =", 0), ("  lo =", 1), ("  a =", 2)] {
                let mut src = TABLE.replace("read(i64)", "read(i64, i64)").replace("i: i64):", "i: i64, q: i64):");
                if !immutable {
                    src = src.replace("local rodata", "local data");
                }
                src = src.replace(at, &format!("  call @write(q)\n{at}"));
                src.push_str(writer);
                let mut m = parse_module(&src).unwrap();
                verify_module(&m).unwrap();
                let id = m.decls.func_by_name("read").unwrap();
                let f = m.bodies[id.index()].as_mut().unwrap();
                // Even a later call cannot rule out an earlier caller store.
                let joined = immutable && position != 1;
                assert_eq!(join_table(f, &m.decls), joined);
                let events: Vec<_> = f.layout_insts().filter_map(|(_, i)| match *f.inst(i) {
                    InstData::Load { ty, .. } => Some(ty.bytes()),
                    InstData::Call { .. } => Some(0),
                    _ => None,
                }).collect();
                let mut expected = if joined { vec![4] } else { vec![2, 2] };
                expected.insert(position.min(expected.len()), 0);
                assert_eq!(events, expected);
                verify_module(&m).unwrap();
            }
        }
    }

    #[test]
    fn indexed_immutable_table_requires_proof() {
        for src in [
            TABLE.replace("ijklmnoP\"", &format!("{}\" reloc 8 @read", "\\00".repeat(8))),
            TABLE.replace("p+2", "p+4").replace("aligned p\n", "aligned p+2\n"),
            TABLE.replace("  return r", "  q = band r, mask\n  return q"),
            scaled_table(4, 2),
            scaled_table(4, 62),
            scaled_table(1, 64),
            format!("ptr32\n{}", scaled_table(4, 30).replace("i64", "i32")),
            TABLE.replace("symbol_addr @tab", "symbol_addr @tab-2"),
            TABLE.replace("symbol_addr @tab", "symbol_addr @tab+2"),
            TABLE.replace("hi = load.i16 notrap aligned p+2", "hi = load.i16 notrap aligned tab+2"),
            TABLE.replace("ishl b, s", "ishl a, s").replace("bor a, h", "bor b, h"),
            TABLE.replace("i64 16", "i64 15"),
            TABLE.replace("uext.i64 hi", "sext.i64 hi"),
            TABLE.replace("local rodata", "weak rodata"),
            TABLE.replace("local rodata", "export rodata"),
            TABLE.replace("local rodata", "local data"),
            TABLE.replace("i64 12", "i64 13"),
            TABLE.replace("i64 12", "i64 -1"),
            TABLE.replace("iadd tab, idx", "iadd tab, i"),
            TABLE.replace("load.i16 notrap", "load.i16 volatile notrap"),
            TABLE.replace("load.i16 notrap", "load.i16"),
            TABLE.replace("lo = load.i16 notrap", "lo = load.i16"),
            TABLE.replace("  lo =", "  fence acquire\n  lo ="),
            TABLE.replace("  lo =", "  v = load.i8 p\n  lo ="),
            TABLE.replace("  lo =", "  v = load.i8 volatile notrap p\n  lo ="),
            TABLE.replace("  lo =", "  jump block1\nblock1:\n  lo ="),
            TABLE.replace("  return r", "  jump block1\nblock1:\n  q = iadd r, a\n  return q"),
        ] {
            let mut m = parse_module(&src).unwrap();
            verify_module(&m).unwrap();
            assert!(!join_table(m.bodies.iter_mut().flatten().next().unwrap(), &m.decls), "{src}");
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
