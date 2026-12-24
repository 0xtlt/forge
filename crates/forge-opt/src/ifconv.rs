//! If-conversion: turns small diamonds and triangles into `select`s.
//!
//! ```text
//! h: brif c, t, e        h: ...t insts...; ...e insts...
//! t: x = ...; jump j(x)   =>   v = select c, x, y; jump j(v)
//! e: y = ...; jump j(y)
//! ```
//! Converts non-cold side blocks that are small and safe to speculate (pure
//! ops, dereferenceable/covered/previously-loaded scalars), pairs private
//! return arms with private or bare shared returns, and folds pointer-select
//! swaps (`swap_loads`), SIB load diamonds (`select_load_arms`), and late
//! single-bit constant address-displacement diamonds (`bit_const_diamond`).

use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::*;

const MAX_ROUNDS: usize = 6;
/// Rounds beyond `MAIN_ROUNDS` only flatten loop-internal float diamonds so
/// multi-arm float ladders finish without changing integer flattening.
const MAIN_ROUNDS: usize = 3;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    // Converting an inner diamond can make its enclosing diamond convertible.
    let mut a = cx.level == crate::OptLevel::O3
        && cx.decls.x86_64
        && f.opt_size.level() == 0
        && select_load_arms(f);
    if f.layout.len() >= 2 {
        for round in 0..MAX_ROUNDS {
            if !ifconv_where(f, None, round >= MAIN_ROUNDS) {
                break;
            }
            a = true;
        }
        if a {
            // Merge the blocks left behind so both loads of a swap meet.
            crate::run_pass("cfg_simplify", f, cx);
        }
    }
    let b = swap_loads(f);
    if b {
        resolve_aliases(f);
    }
    a | b
}

/// Matches a single-bit test (including sign compares); returns `(input, bit, set_when_true)`.
fn tested_bit(f: &Function, cond: Value) -> Option<(Value, u32, bool)> {
    let band = |v: Value| -> Option<(Value, u32)> {
        let InstData::Binary { op: BinaryOp::Band, args: [a, b] } = *f.value_inst_data(v)? else { return None };
        let (x, mask) = if let Some((_, k)) = iconst_of(f, b) { (a, k) } else { (b, iconst_of(f, a)?.1) };
        if !f.value_type(x).is_int() || !matches!(f.value_type(x), Type::I32 | Type::I64) || !mask.is_power_of_two() {
            return None;
        }
        Some((f.resolve(x), mask.trailing_zeros()))
    };
    if let Some((x, bit)) = band(cond) { return Some((x, bit, true)); }
    let InstData::Icmp { cc, args: [a, b] } = *f.value_inst_data(cond)? else { return None };
    let (x, cc) = if iconst_of(f, b).is_some_and(|(_, k)| k == 0) {
        (a, cc)
    } else if iconst_of(f, a).is_some_and(|(_, k)| k == 0) {
        (b, cc.swap())
    } else { return None; };
    match cc {
        IntCC::Eq | IntCC::Ne => band(x).map(|(v, bit)| (v, bit, cc == IntCC::Ne)),
        IntCC::Slt | IntCC::Sge if matches!(f.value_type(x), Type::I32 | Type::I64) => {
            Some((f.resolve(x), f.value_type(x).bits()-1, cc == IntCC::Slt))
        }
        _ => None,
    }
}

/// Folds a two-way constant address-displacement diamond guarded by one input
/// bit (exposed by late tail merging) into shift+mask arithmetic when the
/// offsets differ by a power of two. The selected displacement matches each
/// original edge and no load executes earlier or on an additional path.
pub fn bit_const_diamond(f: &mut Function, cx: &PassCtx) -> bool {
    if cx.level != crate::OptLevel::O3 || !cx.decls.x86_64
        || f.opt_size.level() != 0 || !f.pgo_block_counts.is_empty() || f.layout.len() < 4
    {
        return false;
    }
    let Some(entry) = f.entry_block() else { return false; };
    let mut preds = vec![0u32; f.blocks.len()];
    for &b in &f.layout {
        if let Some(t) = f.terminator(b) {
            f.for_each_dest(t, |d| preds[d.block.index()] += 1);
        }
    }
    let uses = use_counts(f);
    // Private side-effect-free arms passing one constant to a common join.
    let arm = |f: &Function, dest: BlockCall, head: Block| -> Option<(Block, u64)> {
        let b = dest.block;
        if b == head || b == entry || f.blocks[b.index()].cold
            || preds[b.index()] != 1 || !f.list(dest.args).is_empty() || !f.block_params(b).is_empty()
        { return None; }
        let &[i, t] = f.block_insts(b) else { return None; };
        let InstData::Iconst { ty: Type::I64, imm } = *f.inst(i) else { return None; };
        let InstData::Jump { dest: j } = *f.inst(t) else { return None; };
        let val = f.first_result(i);
        if f.list(j.args).len() != 1 || f.resolve(f.list(j.args)[0]) != val
            || uses[val.index()] != 1 || j.block == b || j.block == entry || j.block == head
        { return None; }
        let k = u64::try_from(imm).ok()?;
        // Address displacements must be encodable as positive signed i32.
        if k > i32::MAX as u64 { return None; }
        Some((j.block, k))
    };
    let mut changed = false;
    let blocks = f.layout.clone();
    for h in blocks {
        if f.blocks[h.index()].cold { continue; }
        let Some(term) = f.terminator(h) else { continue; };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { continue; };
        if then_dest.block == else_dest.block { continue; }
        let Some((x, source_bit, set_true)) = tested_bit(f, cond) else { continue; };
        let (Some((j, a)), Some((k, b))) = (arm(f, then_dest, h), arm(f, else_dest, h)) else { continue; };
        if j != k || preds[j.index()] != 2 || j == then_dest.block || j == else_dest.block
            || f.block_params(j).len() != 1 || f.blocks[j.index()].cold
        { continue; }
        let p = f.block_params(j)[0];
        if f.value_type(p) != Type::I64 || uses[p.index()] != 1 { continue; }
        // Restrict to address selection, not arbitrary predictable branches.
        let address = f.block_insts(j).iter().find_map(|&i| {
            let InstData::Binary { op: BinaryOp::Iadd, args: [u,v] } = *f.inst(i) else { return None };
            let (u,v) = (f.resolve(u), f.resolve(v));
            if u == p && v != p { Some((i,v)) }
            else if v == p && u != p { Some((i,u)) }
            else { None }
        });
        let Some((address, base)) = address else { continue };
        let diff = a.abs_diff(b);
        if !diff.is_power_of_two() || diff.trailing_zeros() > source_bit { continue; }
        let common = a.min(b);
        let set_arm = if set_true { a } else { b };
        let invert = set_arm == common;
        let ty = f.value_type(x);
        let mut seq = Vec::new();
        let src = if invert {
            let (i, v) = make1(f, InstData::Unary { op: UnaryOp::Bnot, ty, arg: x }, ty);
            seq.push(i); v
        } else { x };
        let shift = source_bit - diff.trailing_zeros();
        let src = if shift != 0 {
            let (i, v) = make_const(f, ty, u128::from(shift)).unwrap();
            seq.push(i);
            let (i, v) = make1(f, InstData::Binary { op: BinaryOp::Ushr, args: [src, v] }, ty);
            seq.push(i); v
        } else { src };
        let (i, mask) = make_const(f, ty, u128::from(diff)).unwrap();
        seq.push(i);
        let (i, v) = make1(f, InstData::Binary { op: BinaryOp::Band, args: [src, mask] }, ty);
        seq.push(i);
        let v = if ty != Type::I64 {
            let (i,v) = make1(f, InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, arg: v }, Type::I64);
            seq.push(i); v
        } else { v };
        // For carry-containing offset pairs, pass only the delta and reassociate
        // to `(base + delta) + common` so the backend can fold it into one LEA.
        let carry = (a ^ b) != diff;
        if carry {
            let (ki, k) = make_const(f, Type::I64, u128::from(common)).unwrap();
            let (si, sum) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [base,p] }, Type::I64);
            f.copy_loc(address, ki);
            f.copy_loc(address, si);
            let at = f.block_insts(j).iter().position(|&i| i == address).unwrap();
            f.blocks[j.index()].insts.splice(at..at, [si,ki]);
            *f.inst_mut(address) = InstData::Binary { op: BinaryOp::Iadd, args: [sum,k] };
        }
        let v = if common != 0 && !carry {
            let (i,c) = make_const(f, Type::I64, u128::from(common)).unwrap();
            seq.push(i);
            let (i,v) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [v,c] }, Type::I64);
            seq.push(i); v
        } else { v };
        let dest = f.block_call(j, &[v]);
        seq.push(f.make_inst(InstData::Jump { dest }, &[]));
        for &i in &seq { f.copy_loc(term, i); }
        let pos = f.block_insts(h).len()-1;
        f.blocks[h.index()].insts.splice(pos..pos+1, seq);
        changed = true;
    }
    if changed {
        remove_unreachable_blocks(f);
        crate::run_pass("cfg_simplify", f, cx);
    }
    changed
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LoadArmEnd {
    Return,
    Jump(Block),
}

struct LoadArm {
    base: Value,
    offset: i32,
    ty: Type,
    flags: MemFlags,
    end: LoadArmEnd,
}

/// Matches a private arm computing a constant displacement, loading one scalar, and returning/jumping.
fn load_arm(f: &Function, b: Block) -> Option<LoadArm> {
    if f.blocks[b.index()].cold || !f.block_params(b).is_empty() {
        return None;
    }
    let (&term, body) = f.block_insts(b).split_last()?;
    let (&ld, addr_insts) = body.split_last()?;
    if addr_insts.len() > 2 { return None; }
    let InstData::Load { ty, flags, addr, offset } = *f.inst(ld) else { return None };
    if flags.contains(MemFlags::VOLATILE) || ty.is_vector() || f.value_type(addr) != Type::I64 {
        return None;
    }
    let r = f.first_result(ld);
    let (end, args) = match *f.inst(term) {
        InstData::Return { args } => (LoadArmEnd::Return, args),
        InstData::Jump { dest } => (LoadArmEnd::Jump(dest.block), dest.args),
        _ => return None,
    };
    if f.list(args) != [r] { return None; }
    let mut base = f.resolve(addr);
    let mut off = offset;
    let addr_def = f.value_inst(base);
    if let Some(&InstData::Binary { op: BinaryOp::Iadd, args: [a, b] }) = f.value_inst_data(base) {
        let (x, k) = match (iconst_of(f, a), iconst_of(f, b)) {
            (None, Some((_, k))) => (a, k),
            (Some((_, k)), None) => (b, k),
            _ => return None,
        };
        let delta = i32::try_from(k as u64 as i64).ok()?;
        off = off.checked_add(delta)?;
        base = f.resolve(x);
    } else if !addr_insts.is_empty() {
        return None;
    }
    for &i in addr_insts {
        if Some(i) != addr_def && !matches!(f.inst(i), InstData::Iconst { .. }) {
            return None;
        }
    }
    Some(LoadArm { base, offset: off, ty, flags, end })
}

/// Converts a private two-way load diamond whose offset delta fits an x86 SIB
/// scale (`1 | 2 | 4 | 8`) into a conditional address + single load, never
/// speculating the untaken address even when it would trap.
fn select_load_arms(f: &mut Function) -> bool {
    if f.layout.len() < 3 { return false; }
    let Some(entry) = f.entry_block() else { return false };
    let mut npreds = vec![0u32; f.blocks.len()];
    for &b in &f.layout {
        if let Some(t) = f.terminator(b) {
            f.for_each_dest(t, |d| npreds[d.block.index()] += 1);
        }
    }
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let h = f.layout[bi];
        let Some(term) = f.terminator(h) else { continue };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { continue };
        let (tb, eb) = (then_dest.block, else_dest.block);
        if tb == eb || tb == h || eb == h || tb == entry || eb == entry
            || npreds[tb.index()] != 1 || npreds[eb.index()] != 1
            || !f.list(then_dest.args).is_empty() || !f.list(else_dest.args).is_empty()
        {
            continue;
        }
        if !f.pgo_block_counts.is_empty() {
            let t = f.pgo_block_counts.get(tb.index()).copied().unwrap_or(0);
            let e = f.pgo_block_counts.get(eb.index()).copied().unwrap_or(0);
            if u128::from(t.min(e)) * 10 < u128::from(t) + u128::from(e) { continue; }
        }
        let (Some(t), Some(e)) = (load_arm(f, tb), load_arm(f, eb)) else { continue };
        if t.base != e.base || t.ty != e.ty || t.end != e.end { continue; }
        if matches!(t.end, LoadArmEnd::Jump(j) if j == h || j == tb || j == eb) { continue; }
        // A shared input must be defined outside both arms.
        match f.value_def(t.base) {
            ValueDef::Param(b, _) if b == tb || b == eb => continue,
            ValueDef::Result(i, _) if f.block_insts(tb).contains(&i) || f.block_insts(eb).contains(&i) => continue,
            _ => {}
        }
        let delta = i64::from(t.offset).abs_diff(i64::from(e.offset));
        if !matches!(delta, 1 | 2 | 4 | 8) { continue; }
        let ty = Type::I64;
        let (zi, z) = make1(f, InstData::Iconst { ty, imm: 0 }, ty);
        let (oi, o) = make1(f, InstData::Iconst { ty, imm: 1 }, ty);
        let args = if t.offset > e.offset { [o, z] } else { [z, o] };
        let (si, index) = make1(f, InstData::Select { cond: f.resolve(cond), args }, ty);
        let mut inserted = vec![zi, oi, si];
        let scaled = if delta == 1 {
            index
        } else {
            let (ki, k) = make1(f, InstData::Iconst { ty, imm: i64::from(delta.trailing_zeros()) }, ty);
            let (mi, m) = make1(f, InstData::Binary { op: BinaryOp::Ishl, args: [index, k] }, ty);
            inserted.extend([ki, mi]);
            m
        };
        let (ai, addr) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [t.base, scaled] }, ty);
        let (li, val) = make1(f, InstData::Load { ty: t.ty, flags: t.flags.common(e.flags), addr, offset: t.offset.min(e.offset) }, t.ty);
        inserted.extend([ai, li]);
        let end = match t.end {
            LoadArmEnd::Return => InstData::Return { args: f.make_list(&[val]) },
            LoadArmEnd::Jump(j) => {
                npreds[j.index()] -= 1; // two old incoming edges collapse into one
                InstData::Jump { dest: f.block_call(j, &[val]) }
            }
        };
        let insts = &mut f.blocks[h.index()].insts;
        insts.pop();
        insts.extend(inserted);
        insts.push(term);
        f.insts[term.index()] = end;
        npreds[tb.index()] -= 1;
        npreds[eb.index()] -= 1;
        changed = true;
    }
    if changed {
        remove_unreachable_blocks(f);
    }
    changed
}

type Address = (Value, i64);

/// Matches `c ? p : q` as `(cond, (base, off), (base, off))` for pointer or offset selects.
fn select_addr(f: &Function, addr: Value) -> Option<(Value, Address, Address)> {
    match *f.value_inst_data(addr)? {
        InstData::Select { cond, args: [p, q] } => Some((f.resolve(cond), (f.resolve(p), 0), (f.resolve(q), 0))),
        InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
            let (x, y) = (f.resolve(x), f.resolve(y));
            for (base, sel) in [(x, y), (y, x)] {
                if let Some(&InstData::Select { cond, args: [a, b] }) = f.value_inst_data(sel)
                    && let (Some((_, ka)), Some((_, kb))) = (iconst_of(f, a), iconst_of(f, b))
                {
                    return Some((f.resolve(cond), (base, ka as u64 as i64), (base, kb as u64 as i64)));
                }
            }
            None
        }
        _ => None,
    }
}

/// Rewrites a pointer-select swap `x = *(c ? q : p); y = *(c ? p : q)`
/// (sorting networks) into unconditional loads of `p` and `q` followed by
/// `select`s so neither load waits on the compare.
fn swap_loads(f: &mut Function) -> bool {
    let mut has_select = false;
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            if matches!(f.inst(i), InstData::Select { .. }) {
                has_select = true;
                break;
            }
        }
        if has_select {
            break;
        }
    }
    if !has_select {
        return false;
    }
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        if f.blocks[b.index()].insts.len() < 4 {
            continue;
        }
        let mut k = 0;
        while k < f.blocks[b.index()].insts.len() {
            let i1 = f.blocks[b.index()].insts[k];
            let InstData::Load { ty, flags, addr, offset } = *f.inst(i1) else {
                k += 1;
                continue;
            };
            let Some((cond, p, q)) = select_addr(f, addr) else {
                k += 1;
                continue;
            };
            // Scalar Select does not support v128 (which requires VSelect).
            if flags.contains(MemFlags::VOLATILE) || ty.is_vector() {
                k += 1;
                continue;
            }
            let op = (offset as i64).checked_add(p.1).and_then(|o| i32::try_from(o).ok());
            let oq = (offset as i64).checked_add(q.1).and_then(|o| i32::try_from(o).ok());
            let (Some(op), Some(oq)) = (op, oq) else {
                k += 1;
                continue;
            };
            // Find partner load with no intervening memory write, call, or
            // sync barrier (acquire load/fence), since both load at `i1`.
            let mut partner = None;
            for (j, &i2) in f.blocks[b.index()].insts.iter().enumerate().skip(k + 1) {
                let d = *f.inst(i2);
                if let InstData::Load { ty: t2, flags: fl2, addr: a2, offset: o2 } = d
                    && t2 == ty
                    && o2 == offset
                    && !fl2.contains(MemFlags::VOLATILE)
                    && let Some((c2, p2, q2)) = select_addr(f, a2)
                    && c2 == cond
                    && p2 == q
                    && q2 == p
                {
                    partner = Some((j, i2, fl2));
                    break;
                }
                if d.writes_memory() || d.is_sync_barrier() || d.is_call() || d.is_terminator() {
                    break;
                }
            }
            let Some((_, i2, fl2)) = partner else {
                k += 1;
                continue;
            };
            // Both pointers are loaded regardless of `c`; intersect load flags.
            let flags = flags.common(fl2);
            let (li_p, vp) = make1(f, InstData::Load { ty, flags, addr: p.0, offset: op }, ty);
            let (li_q, vq) = make1(f, InstData::Load { ty, flags, addr: q.0, offset: oq }, ty);
            let (s1, v1) = make1(f, InstData::Select { cond, args: [vq, vp] }, ty);
            let (s2, v2) = make1(f, InstData::Select { cond, args: [vp, vq] }, ty);
            f.insts[s1.index()] = InstData::Select { cond, args: [vp, vq] };
            f.insts[s2.index()] = InstData::Select { cond, args: [vq, vp] };
            let r1 = f.first_result(i1);
            let r2 = f.first_result(i2);
            let insts = &mut f.blocks[b.index()].insts;
            insts.retain(|&x| x != i1 && x != i2);
            for (n, ins) in [li_p, li_q, s1, s2].into_iter().enumerate() {
                insts.insert(k + n, ins);
            }
            f.replace_uses(r1, v1);
            f.replace_uses(r2, v2);
            changed = true;
            k += 4;
        }
    }
    changed
}

const MAX_SIDE_INSTS: usize = 3;
/// Pure private side blocks allow one extra op (e.g. an inner `ifconv` result).
const MAX_PURE_SIDE_INSTS: usize = 4;
/// Loop-internal pure float diamonds/triangles get a widened budget so
/// piecewise float ladders flatten into a single chain for `loop_vectorize`.
/// Integer diamonds keep `MAX_PURE_SIDE_INSTS` so predictable scalar decoders
/// do not turn cheap branches into heavy select chains.
const MAX_LOOP_PURE_SIDE_INSTS: usize = 10;
const MAX_LOOP_SHARED_PURE_INSTS: usize = 5;
const MAX_LOOP_DIAMOND_COST: usize = 14;
const MAX_SELECTS: usize = 3;
const MAX_LOOP_SELECTS: usize = 4;

/// True if `cond` is an `fcmp` or any differing selected result is floating-point.
fn is_float_diamond(f: &Function, cond: Value, a: &[Value], b: &[Value]) -> bool {
    matches!(f.value_inst_data(f.resolve(cond)), Some(InstData::Fcmp { .. }))
        || a.iter().zip(b).any(|(&x, &y)| x != y && f.value_type(x).is_float())
}

/// Pure and safe to speculate (`NonNull` is UB on zero; `TlsAddr` is expensive).
fn speculatable_pure(d: &InstData) -> bool {
    d.is_pure()
        && !matches!(
            d,
            InstData::Unary { op: UnaryOp::NonNull, .. } | InstData::TlsAddr { .. }
        )
}

/// Weighted cost of a pure instruction for loop-internal speculation.
fn pure_weight(d: &InstData) -> usize {
    match d {
        InstData::Iconst { .. }
        | InstData::Fconst { .. }
        | InstData::Vconst { .. }
        | InstData::StackAddr { .. }
        | InstData::SymbolAddr { .. } => 0,
        InstData::Binary { op: BinaryOp::Fdiv, .. } | InstData::Unary { op: UnaryOp::Sqrt, .. } => 4,
        _ => 1,
    }
}

/// Lazily computed set of blocks that belong to at least one natural loop.
fn is_in_loop(f: &Function, b: Block, cache: &mut Option<Option<BitSet>>) -> bool {
    let set = cache.get_or_insert_with(|| {
        if !may_have_loops(f) {
            return None;
        }
        let ana = analyses_loops(f);
        let mut bits = BitSet::new(f.blocks.len());
        for l in &ana.li().loops {
            for &lb in &l.blocks {
                bits.insert(lb.index());
            }
        }
        Some(bits)
    });
    set.as_ref().is_some_and(|s| s.contains(b.index()))
}

/// Returns `(dest, shared, weight, widened)` if `b` is a speculatable side block.
/// Shared blocks (`npreds > 1`) are cloned instead of moved into `h`.
#[allow(clippy::too_many_arguments)]
fn side_block(
    f: &Function,
    b: Block,
    npreds: &[u32],
    h: Block,
    entry: Block,
    an: &mut Option<Analyses>,
    uses_cache: &mut Option<Vec<u32>>,
    loop_blocks: &mut Option<Option<BitSet>>,
) -> Option<(BlockCall, bool, usize, bool)> {
    let np = npreds[b.index()];
    if np == 0 || f.blocks[b.index()].cold || b == h || b == entry {
        return None;
    }
    let shared = np > 1;
    let insts = f.block_insts(b);
    let (&last, body) = insts.split_last()?;
    let InstData::Jump { dest } = *f.inst(last) else { return None };
    if dest.block == b || dest.block == h {
        return None;
    }
    // Constants cost nothing to compute on the path that does not need them.
    let non_const = body.iter().filter(|&&i| !matches!(f.inst(i), InstData::Iconst { .. } | InstData::Fconst { .. })).count();
    let all_pure = body.iter().all(|&i| speculatable_pure(f.inst(i)));
    let weight = if all_pure { body.iter().map(|&i| pure_weight(f.inst(i))).sum() } else { non_const };
    if shared {
        // Keep cloned shared blocks tiny and free of dominance-dependent loads;
        // also verify no param/result escapes `b` (e.g. a loop header dominating
        // `h` and `dest.block`), where bypassing `b` would leave uses stale.
        let widened = if non_const <= MAX_SIDE_INSTS && body.len() <= MAX_SIDE_INSTS + 3 {
            false
        } else if all_pure
            && weight <= MAX_LOOP_SHARED_PURE_INSTS
            && body.len() <= MAX_LOOP_SHARED_PURE_INSTS + 3
            && is_in_loop(f, h, loop_blocks)
        {
            true
        } else {
            return None;
        };
        if !all_pure && !body.iter().all(|&i| speculatable_pure(f.inst(i)) || dereferenceable_load(f, i)) {
            return None;
        }
        let mut defs: SmallVec<[Value; 8]> = SmallVec::new();
        for &p in f.block_params(b) {
            let r = f.resolve(p);
            if !defs.contains(&r) {
                defs.push(r);
            }
        }
        for &i in body {
            for r in f.inst_results(i) {
                let r = f.resolve(r);
                if !defs.contains(&r) {
                    defs.push(r);
                }
            }
        }
        if !defs.is_empty() {
            let uses = uses_cache.get_or_insert_with(|| use_counts(f));
            let mut internal: SmallVec<[u32; 8]> = smallvec::smallvec![0; defs.len()];
            for &i in insts {
                f.for_each_arg(i, |v| {
                    let r = f.resolve(v);
                    if let Some(pos) = defs.iter().position(|&d| d == r) {
                        internal[pos] += 1;
                    }
                });
            }
            if defs.iter().enumerate().any(|(idx, &d)| uses[d.index()] > internal[idx]) {
                return None;
            }
        }
        return Some((dest, true, weight, widened));
    }
    let limit = if all_pure { MAX_PURE_SIDE_INSTS } else { MAX_SIDE_INSTS };
    let widened = if non_const <= limit {
        false
    } else if all_pure && weight <= MAX_LOOP_PURE_SIDE_INSTS && is_in_loop(f, h, loop_blocks) {
        true
    } else {
        return None;
    };
    if !all_pure
        && !body
            .iter()
            .all(|&i| speculatable_pure(f.inst(i)) || dereferenceable_load(f, i) || covered_load(f, i, dest.block) || loaded_before_cached(f, i, h, an))
    {
        return None;
    }
    Some((dest, false, weight, widened))
}

/// True if `i` loads within a function-wide `deref_args`/`ro_args` byte range.
fn dereferenceable_load(f: &Function, i: Inst) -> bool {
    use crate::alias::{Base, decompose};
    let InstData::Load { ty, flags, addr, offset } = *f.inst(i) else { return false };
    if flags.contains(MemFlags::VOLATILE) || ty.is_vector() {
        return false;
    }
    let (Base::Val(base), off) = decompose(f, addr, offset as i64) else { return false };
    let Some(entry) = f.entry_block() else { return false };
    let params = f.block_params(entry);
    off >= 0 && f.deref_args.iter().chain(&f.ro_args).any(|&(arg, size)| {
        params.get(arg as usize).is_some_and(|&p| f.resolve(p) == base)
            && off <= i64::from(size) - ty.bytes() as i64
    })
}

/// True if `[off, off + size)` lies in `[base, base + len)` without i64 wrap.
fn within(off: i64, size: i64, base: i64, len: i64) -> bool {
    base <= off && off.checked_add(size).zip(base.checked_add(len)).is_some_and(|(end, limit)| end <= limit)
}

/// True if `i` is an in-bounds stack load or is covered by a load/copy in
/// `join` before any side effect, so faulting early cannot introduce a new
/// fault (e.g. tuple comparison on slice elements copied right after).
fn covered_load(f: &Function, i: Inst, join: Block) -> bool {
    use crate::alias::{Base, decompose};
    let InstData::Load { ty, flags, addr, offset } = *f.inst(i) else { return false };
    if flags.contains(MemFlags::VOLATILE) || ty.is_vector() {
        return false;
    }
    let (b1, o1) = decompose(f, addr, offset as i64);
    if matches!(b1, Base::Unknown) {
        return false;
    }
    let s1 = ty.bytes() as i64;
    // In-bounds loads from this function's stack slots cannot fault.
    if let Base::Slot(s) = b1 {
        return within(o1, s1, 0, f.slots[s.index()].size as i64);
    }
    // Follow unconditional jumps from the join.
    let mut blk = join;
    for _ in 0..4 {
        let insts = f.block_insts(blk);
        let Some((&last, body)) = insts.split_last() else { return false };
        for &j in body {
            match *f.inst(j) {
                InstData::Load { ty: t2, flags: fl2, addr: a2, offset: off2 } if !fl2.contains(MemFlags::VOLATILE) => {
                    let (b2, o2) = decompose(f, a2, off2 as i64);
                    if b2 == b1 && within(o1, s1, o2, t2.bytes() as i64) {
                        return true;
                    }
                }
                // A copy reads its source before writing anything.
                InstData::MemOp { kind: MemOpKind::Copy | MemOpKind::Move, args: [_, src, n] } => {
                    let (b2, o2) = decompose(f, src, 0);
                    return crate::util::iconst_of(f, n)
                        .and_then(|(_, len)| i64::try_from(len).ok())
                        .is_some_and(|len| b2 == b1 && within(o1, s1, o2, len));
                }
                ref d if d.is_pure() => {}
                _ => return false,
            }
        }
        match *f.inst(last) {
            InstData::Jump { dest } if dest.block != blk => blk = dest.block,
            // Both edges to one block (a select not formed yet).
            InstData::Brif { then_dest, else_dest, .. } if then_dest.block == else_dest.block && then_dest.block != blk => {
                blk = then_dest.block
            }
            _ => return false,
        }
    }
    false
}

type Analyses = std::rc::Rc<crate::util::Analyses>;

/// True if the bytes of load `i` were already read on every path to `h` by a
/// load in a dominator of `h` with no intervening call or sync barrier (which
/// could free or publish changes to the memory). Analyses are shared across queries.
fn loaded_before_cached(f: &Function, i: Inst, h: Block, an: &mut Option<Analyses>) -> bool {
    if !matches!(*f.inst(i), InstData::Load { flags, ty, .. } if !flags.contains(MemFlags::VOLATILE) && !ty.is_vector()) {
        return false;
    }
    let ana = an.get_or_insert_with(|| crate::util::analyses_dom(f));
    loaded_before_in(f, &ana.cfg, ana.dt(), i, h)
}

/// [`loaded_before_cached`] with the CFG and dominator tree of `f` at hand.
pub(crate) fn loaded_before_in(f: &Function, cfg: &forge_ir::analysis::Cfg, dt: &forge_ir::analysis::DomTree, i: Inst, h: Block) -> bool {
    use crate::alias::{Base, decompose};
    let InstData::Load { ty, flags, addr, offset } = *f.inst(i) else { return false };
    if flags.contains(MemFlags::VOLATILE) || ty.is_vector() {
        return false;
    }
    let (b1, o1) = decompose(f, addr, offset as i64);
    if matches!(b1, Base::Unknown) {
        return false;
    }
    let s1 = ty.bytes() as i64;
    // Calls or synchronizing atomics may free or publish changes to the memory.
    let is_call = |j: &Inst| f.inst(*j).is_call() || f.inst(*j).is_sync_barrier();
    let mut d = Some(h);
    for _ in 0..64 {
        let Some(db) = d else { return false };
        let ins = f.block_insts(db);
        let cover = ins.iter().rposition(|&j| match *f.inst(j) {
            InstData::Load { ty: t2, flags: fl2, addr: a2, offset: off2 } if !fl2.contains(MemFlags::VOLATILE) => {
                let (b2, o2) = decompose(f, a2, off2 as i64);
                b2 == b1 && within(o1, s1, o2, t2.bytes() as i64)
            }
            _ => false,
        });
        if let Some(k) = cover {
            // No call or barrier after it in its block, nor on any path from it to h.
            if ins[k + 1..].iter().any(is_call) {
                return false;
            }
            if db == h {
                return true;
            }
            let mut seen = vec![false; f.blocks.len()];
            let mut work = vec![h];
            seen[h.index()] = true;
            while let Some(b) = work.pop() {
                if f.block_insts(b).iter().any(is_call) {
                    return false;
                }
                for &p in cfg.preds(b) {
                    if p != db && !seen[p.index()] {
                        seen[p.index()] = true;
                        work.push(p);
                    }
                }
            }
            return true;
        }
        d = dt.idom(db);
    }
    false
}

/// `select` is not defined on `v128` values: such diamonds stay branches.
fn needs_vector_select(f: &Function, a: &[Value], b: &[Value]) -> bool {
    a.iter().zip(b).any(|(&x, &y)| f.resolve(x) != f.resolve(y) && f.value_type(x).is_vector())
}

pub fn ifconv(f: &mut Function) -> bool {
    ifconv_where(f, None, false)
}

/// Runs [`ifconv`] only on branches ending blocks in `blocks`, leaving no aliases.
pub(crate) fn run_in(f: &mut Function, blocks: &BitSet) -> bool {
    let mut changed = false;
    for round in 0..MAX_ROUNDS {
        if !ifconv_where(f, Some(blocks), round >= MAIN_ROUNDS) {
            break;
        }
        changed = true;
    }
    if changed {
        resolve_aliases(f);
        pipe_fast_mark_cfg_dirty();
    }
    changed
}

fn ifconv_where(f: &mut Function, only: Option<&BitSet>, float_loop_only: bool) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    let mut npreds = vec![0u32; f.blocks.len()];
    for &b in &f.layout {
        if let Some(t) = f.terminator(b) {
            f.for_each_dest(t, |bc| npreds[bc.block.index()] += 1);
        }
    }
    let mut changed = false;
    let mut an: Option<Analyses> = None;
    let mut uses_cache: Option<Vec<u32>> = None;
    let mut loop_blocks: Option<Option<BitSet>> = None;
    for bi in 0..f.layout.len() {
        let h = f.layout[bi];
        if only.is_some_and(|s| !s.contains(h.index())) {
            continue;
        }
        if float_loop_only && !is_in_loop(f, h, &mut loop_blocks) {
            continue;
        }
        let Some(t) = f.terminator(h) else { continue };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) else { continue };
        let (tb, eb) = (then_dest.block, else_dest.block);
        if tb == eb {
            // brif c, j(a..), j(b..)  =>  jump j(select c, a, b ..)
            let ta: SmallVec<[Value; 4]> = f.list(then_dest.args).iter().map(|&v| f.resolve(v)).collect();
            let ea: SmallVec<[Value; 4]> = f.list(else_dest.args).iter().map(|&v| f.resolve(v)).collect();
            let is_float = is_float_diamond(f, cond, &ta, &ea);
            if float_loop_only && !is_float {
                continue;
            }
            let nsel = ta.iter().zip(&ea).filter(|(a, b)| a != b).count();
            let max_sel = if nsel > MAX_SELECTS && is_float && is_in_loop(f, h, &mut loop_blocks) {
                MAX_LOOP_SELECTS
            } else {
                MAX_SELECTS
            };
            if nsel > max_sel || needs_vector_select(f, &ta, &ea) {
                continue;
            }
            let cond = f.resolve(cond);
            let mut vals: SmallVec<[Value; 4]> = SmallVec::new();
            let mut new_insts: Vec<Inst> = Vec::new();
            for (&a, &b) in ta.iter().zip(&ea) {
                if a == b {
                    vals.push(a);
                } else {
                    let (si, sv) = make1(f, InstData::Select { cond, args: [a, b] }, f.value_type(a));
                    new_insts.push(si);
                    vals.push(sv);
                }
            }
            let dest = f.block_call(tb, &vals);
            let insts = &mut f.blocks[h.index()].insts;
            let term = insts.pop().unwrap();
            insts.extend(new_insts);
            insts.push(term);
            f.insts[term.index()] = InstData::Jump { dest };
            npreds[tb.index()] -= 1;
            changed = true;
            an = None;
            uses_cache = None;
            loop_blocks = None;
            continue;
        }
        if tb == entry || eb == entry {
            continue;
        }
        if !float_loop_only
            && let Some((tr, er)) = return_arms(f, h, tb, eb, &npreds)
        {
            // Both sides return: merge them into one select + return.
            let targs = subst(f, tb, then_dest.args, tr);
            let eargs = subst(f, eb, else_dest.args, er);
            if targs.iter().zip(&eargs).filter(|(a, b)| a != b).count() > MAX_SELECTS || needs_vector_select(f, &targs, &eargs) {
                continue;
            }
            for (side, bc) in [(tb, then_dest), (eb, else_dest)] {
                // Shared returns keep their params for other edges; `subst` translated ours.
                if npreds[side.index()] > 1 {
                    continue;
                }
                let params: SmallVec<[Value; 4]> = SmallVec::from_slice(f.block_params(side));
                let args: SmallVec<[Value; 4]> = f.list(bc.args).iter().map(|&v| f.resolve(v)).collect();
                for (&p, &a) in params.iter().zip(&args) {
                    f.replace_uses(p, a);
                }
            }
            let mut moved: Vec<Inst> = Vec::new();
            for side in [tb, eb] {
                npreds[side.index()] -= 1;
                if npreds[side.index()] != 0 {
                    continue;
                }
                let insts = std::mem::take(&mut f.blocks[side.index()].insts);
                let (&last, body) = insts.split_last().unwrap();
                moved.extend_from_slice(body);
                f.blocks[side.index()].insts = vec![last];
            }
            let cond = f.resolve(cond);
            let mut vals: SmallVec<[Value; 4]> = SmallVec::new();
            for (&a, &b) in targs.iter().zip(&eargs) {
                let (a, b) = (f.resolve(a), f.resolve(b));
                if a == b {
                    vals.push(a);
                } else {
                    let (si, sv) = make1(f, InstData::Select { cond, args: [a, b] }, f.value_type(a));
                    moved.push(si);
                    vals.push(sv);
                }
            }
            let args = f.make_list(&vals);
            crate::util::drop_speculation_unsafe_flags(f, &moved);
            let insts = &mut f.blocks[h.index()].insts;
            insts.pop();
            insts.extend(moved);
            let r = f.make_inst(InstData::Return { args }, &[]);
            f.append_inst(h, r);
            changed = true;
            an = None;
            uses_cache = None;
            loop_blocks = None;
            continue;
        }
        let ts = side_block(f, tb, &npreds, h, entry, &mut an, &mut uses_cache, &mut loop_blocks);
        let es = side_block(f, eb, &npreds, h, entry, &mut an, &mut uses_cache, &mut loop_blocks);
        // `(join, then_side, else_side, total_weight, any_widened)` where each side is `(blk, dest, shared)`.
        let (join, t_side, e_side, total_weight, any_widened) = match (ts, es) {
            (Some((tj, tsh, tw, twid)), Some((ej, esh, ew, ewid))) if tj.block == ej.block => {
                (tj.block, Some((tb, tj, tsh)), Some((eb, ej, esh)), tw + ew, twid || ewid)
            }
            (Some((tj, tsh, tw, twid)), _) if tj.block == eb => (eb, Some((tb, tj, tsh)), None, tw, twid),
            (_, Some((ej, esh, ew, ewid))) if ej.block == tb => (tb, None, Some((eb, ej, esh)), ew, ewid),
            _ => continue,
        };
        if join == h || join == entry {
            continue;
        }
        // Pre-check operand counts and vector-select constraints before mutating IR.
        let targs_preview = match t_side {
            Some((s, tj, _)) => subst(f, s, then_dest.args, tj.args),
            None => f.list(then_dest.args).iter().map(|&v| f.resolve(v)).collect(),
        };
        let eargs_preview = match e_side {
            Some((s, ej, _)) => subst(f, s, else_dest.args, ej.args),
            None => f.list(else_dest.args).iter().map(|&v| f.resolve(v)).collect(),
        };
        let is_float = is_float_diamond(f, cond, &targs_preview, &eargs_preview);
        if float_loop_only && !is_float {
            continue;
        }
        if any_widened && (!is_float || total_weight > MAX_LOOP_DIAMOND_COST) {
            continue;
        }
        // Cloning a shared side replaces only values defined inside it, so
        // pre-check select count and vector-select constraints conservatively.
        let nsel = targs_preview.iter().zip(&eargs_preview).filter(|(a, b)| a != b).count();
        let max_sel = if nsel > MAX_SELECTS && is_float && is_in_loop(f, h, &mut loop_blocks) {
            MAX_LOOP_SELECTS
        } else {
            MAX_SELECTS
        };
        if nsel > max_sel || needs_vector_select(f, &targs_preview, &eargs_preview) {
            continue;
        }
        let mut moved: Vec<Inst> = Vec::new();
        let mut join_delta: i32 = match (t_side, e_side) {
            (Some(_), Some(_)) => 1,
            _ => 0,
        };
        let mut lower_side = |f: &mut Function, side: Option<(Block, BlockCall, bool)>, bc: BlockCall| -> SmallVec<[Value; 4]> {
            let Some((s, dest, shared)) = side else {
                return f.list(bc.args).iter().map(|&v| f.resolve(v)).collect();
            };
            if !shared {
                let params: SmallVec<[Value; 4]> = SmallVec::from_slice(f.block_params(s));
                let args: SmallVec<[Value; 4]> = f.list(bc.args).iter().map(|&v| f.resolve(v)).collect();
                for (&p, &a) in params.iter().zip(&args) {
                    f.replace_uses(p, a);
                }
                let res: SmallVec<[Value; 4]> = f.list(dest.args).iter().map(|&v| f.resolve(v)).collect();
                let insts = std::mem::take(&mut f.blocks[s.index()].insts);
                let (&last, body) = insts.split_last().unwrap();
                moved.extend_from_slice(body);
                // Keep the (now unreachable) side block well-formed.
                f.blocks[s.index()].insts = vec![last];
                npreds[s.index()] = 0;
                join_delta -= 1;
                res
            } else {
                // Clone `s`'s body into `moved`, leaving `s` intact for other preds.
                let mut vmap: FxHashMap<Value, Value> = FxHashMap::default();
                let params: SmallVec<[Value; 4]> = SmallVec::from_slice(f.block_params(s));
                let args: SmallVec<[Value; 4]> = f.list(bc.args).iter().map(|&v| f.resolve(v)).collect();
                for (&p, &a) in params.iter().zip(&args) {
                    vmap.insert(p, a);
                }
                let body_len = f.block_insts(s).len() - 1;
                for k in 0..body_len {
                    let i = f.block_insts(s)[k];
                    let tys: SmallVec<[Type; 2]> = f.inst_results(i).map(|v| f.value_type(v)).collect();
                    let ni = f.make_inst(*f.inst(i), &tys);
                    let pairs: SmallVec<[(Value, Value); 2]> = f.inst_results(i).zip(f.inst_results(ni)).collect();
                    vmap.extend(pairs);
                    f.copy_loc(i, ni);
                    crate::unroll::remap_inst(f, ni, &vmap);
                    moved.push(ni);
                }
                npreds[s.index()] = npreds[s.index()].saturating_sub(1);
                f.list(dest.args)
                    .iter()
                    .map(|&v| {
                        let r = f.resolve(v);
                        vmap.get(&r).copied().unwrap_or(r)
                    })
                    .collect()
            }
        };
        let targs = lower_side(f, t_side, then_dest);
        let eargs = lower_side(f, e_side, else_dest);
        let cond = f.resolve(cond);
        let mut vals: SmallVec<[Value; 4]> = SmallVec::new();
        for (&a, &b) in targs.iter().zip(&eargs) {
            let (a, b) = (f.resolve(a), f.resolve(b));
            if a == b {
                vals.push(a);
            } else {
                let ty = f.value_type(a);
                let (si, sv) = make1(f, InstData::Select { cond, args: [a, b] }, ty);
                moved.push(si);
                vals.push(sv);
            }
        }
        let dest = f.block_call(join, &vals);
        crate::util::drop_speculation_unsafe_flags(f, &moved);
        let insts = &mut f.blocks[h.index()].insts;
        insts.pop();
        insts.extend(moved);
        let j = f.make_inst(InstData::Jump { dest }, &[]);
        f.append_inst(h, j);
        npreds[join.index()] = (npreds[join.index()] as i32 + join_delta).max(0) as u32;
        changed = true;
        an = None;
        uses_cache = None;
        loop_blocks = None;
    }
    if changed {
        remove_unreachable_blocks(f);
        crate::util::resolve_aliases(f);
    }
    changed
}

/// Matches two return arms where at least one is private (shared arm must be bare).
fn return_arms(f: &Function, h: Block, t: Block, e: Block, npreds: &[u32]) -> Option<(ValueList, ValueList)> {
    let arm = |b: Block| {
        let n = npreds[b.index()];
        if n == 0 || b == h || f.blocks[b.index()].cold {
            return None;
        }
        let (&last, body) = f.block_insts(b).split_last()?;
        let InstData::Return { args } = *f.inst(last) else { return None };
        (n == 1 || body.is_empty()).then_some((args, body))
    };
    let (ta, tb) = arm(t)?;
    let (ea, eb) = arm(e)?;
    let private = (npreds[t.index()] == 1, npreds[e.index()] == 1);
    if private == (false, false) {
        return None;
    }
    let mut insts = tb.iter().chain(eb);
    if private == (true, true) && tb.len().max(eb.len()) <= MAX_SIDE_INSTS {
        return insts.all(|&i| speculatable_pure(f.inst(i)) || dereferenceable_load(f, i)).then_some((ta, ea));
    }
    // Bound combined work across a shared exit or when immediates exceed MAX_SIDE_INSTS.
    if tb.len() + eb.len() > MAX_SIDE_INSTS + 2 {
        return None;
    }
    let mut immediates = 0;
    for &i in insts {
        match *f.inst(i) {
            InstData::Iconst { ty, imm } if ty.bits() <= 64 && (-4095..=4095).contains(&imm) => immediates += 1,
            InstData::Icmp { args: [x, _], .. }
            | InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor, args: [x, _] }
                if f.value_type(x).bits() <= 64 => {}
            _ => return None,
        }
    }
    (immediates <= 2 && tb.len() + eb.len() - immediates <= MAX_SIDE_INSTS).then_some((ta, ea))
}

/// Join args of side block `s` with its params replaced by the branch args.
fn subst(f: &Function, s: Block, branch_args: ValueList, join_args: ValueList) -> SmallVec<[Value; 4]> {
    let params = f.block_params(s);
    let bargs = f.list(branch_args);
    f.list(join_args)
        .iter()
        .map(|&v| {
            let v = f.resolve(v);
            match params.iter().position(|&p| p == v) {
                Some(i) => f.resolve(bargs[i]),
                None => v,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::OptLevel;
    use crate::test_util::{body, check_buf_kernel, count_ops, interp_check, interp_check_i64, parse, run_pass_fn, text};
    use forge_interp::Val;
    use forge_ir::verify::verify_module;

    fn run_ifconv(src: &str) -> (Module, Module, bool) {
        let orig = parse(src);
        let mut m = orig.clone();
        let changed = ifconv(m.bodies.iter_mut().flatten().next().unwrap());
        verify_module(&m).unwrap();
        (orig, m, changed)
    }

    fn run_bit_diamond(src: &str, x86: bool, level: OptLevel) -> (Module, Module, bool) {
        let mut orig = parse(src);
        orig.decls.x86_64 = x86;
        let mut m = orig.clone();
        let id = m.decls.func_by_name("get").unwrap();
        let decls = m.decls.clone();
        let cx = PassCtx { decls: &decls, level, attrs: None };
        let changed = bit_const_diamond(m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        (orig, m, changed)
    }

    #[test]
    fn bit_const_diamond_positive_carry_and_negative_cases() {
        const DIAMOND: &str = "func @get(i64, i32) -> i32 export {\n\
            block0(base: i64, id: i32):\n  mask = iconst.i32 2147483648\n  c = band id, mask\n  brif c, block1, block2\n\
            block1:\n  a = iconst.i64 856\n  jump block3(a)\n\
            block2:\n  b = iconst.i64 888\n  jump block3(b)\n\
            block3(off: i64):\n  p = iadd base, off\n  result = load.i32 p\n  return result\n}\n";

        let mut buf = vec![0u8; 896];
        for (off, val) in [(856usize, 0x1234_5678u32), (888, 0xfeed_beef)] {
            buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
        for cond in [
            "mask = iconst.i32 2147483648\n  c = band id, mask",
            "zero = iconst.i32 0\n  c = icmp slt id, zero",
            "zero = iconst.i32 0\n  c = icmp sge id, zero",
            "mask = iconst.i32 2147483648\n  bits = band id, mask\n  zero = iconst.i32 0\n  c = icmp eq bits, zero",
            "mask = iconst.i32 256\n  c = band id, mask",
        ] {
            for swap in [false, true] {
                let src = DIAMOND.replace("mask = iconst.i32 2147483648\n  c = band id, mask", cond);
                let src = if swap { src.replace("856", "999").replace("888", "856").replace("999", "888") } else { src };
                let (orig, opt, changed) = run_bit_diamond(&src, true, OptLevel::O3);
                assert!(changed, "{src}");
                let f = body(&opt, "get");
                assert!(!f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Brif { .. })), "{opt}");
                assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Load { .. })).count(), 1);
                for id in [0u128, 1, 255, 256, 257, 0x7fff_ffff, 0x8000_0000, 0x8000_0001, 0xffff_ffff] {
                    check_buf_kernel(&orig, &opt, "get", &[buf.as_slice()], |p| vec![Val::u64(p[0]), Val::new(Type::I32, id)]);
                }
            }
        }

        // Single-bit arithmetic delta with carry (1648 vs 1712) feeding multiple loads.
        let carry_base = DIAMOND
            .replace("856", "1648")
            .replace("888", "1712")
            .replace("return result", "other = load.i32 p+4\n  sum = iadd result, other\n  return sum");
        let mut cbuf = vec![0u8; 1720];
        for (off, val) in [(1648usize, 10u32), (1652, 20), (1712, 40), (1716, 80)] {
            cbuf[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
        for swap in [false, true] {
            let src = if swap {
                carry_base.replace("1648", "9999").replace("1712", "1648").replace("9999", "1712")
            } else {
                carry_base.clone()
            };
            let (orig, opt, changed) = run_bit_diamond(&src, true, OptLevel::O3);
            assert!(changed);
            let f = body(&opt, "get");
            assert!(!f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Brif { .. })));
            for id in [0u128, 1, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff] {
                check_buf_kernel(&orig, &opt, "get", &[cbuf.as_slice()], |p| vec![Val::u64(p[0]), Val::new(Type::I32, id)]);
            }
        }

        // Negative gates: non-x86_64, O2, multi-bit mask, non-pow2 diff, low source bit, non-const arm, non-addr use.
        assert!(!run_bit_diamond(DIAMOND, false, OptLevel::O3).2);
        assert!(!run_bit_diamond(DIAMOND, true, OptLevel::O2).2);
        for src in [
            DIAMOND.replace("2147483648", "2147483649"),
            DIAMOND.replace("888", "900"),
            DIAMOND.replace("2147483648", "1"),
            DIAMOND.replace("a = iconst.i64 856", "a = load.i64 base+8"),
            DIAMOND.replace("p = iadd base, off\n  result = load.i32 p", "result = trunc.i32 off"),
        ] {
            assert!(!run_bit_diamond(&src, true, OptLevel::O3).2, "{src}");
        }
    }

    #[test]
    fn select_load_arms_positive_and_negative_cases() {
        const DIAMOND: &str = "func @f(i64, i8) -> i64 export {\nblock0(p: i64, c: i8):\n  brif c, block1, block2\n\
            block1:\n  a = load.i64 p+8\n  return a\nblock2:\n  b = load.i64 p+16\n  return b\n}\n";
        let join = DIAMOND
            .replace("return a", "jump block3(a)")
            .replace("return b", "jump block3(b)\nblock3(v: i64):\n  return v");
        for (src, pgo, expect) in [
            (DIAMOND.to_string(), None, true),
            (join, None, true),
            (DIAMOND.to_string(), Some(vec![1000, 999, 1]), false),
            (DIAMOND.replace("load.i64 p+8", "load.i64 volatile p+8"), None, false),
            (DIAMOND.replace("p+16", "p+24"), None, false),
        ] {
            let mut m = parse(&src);
            let f = m.bodies[0].as_mut().unwrap();
            if let Some(counts) = pgo {
                f.pgo_block_counts = counts;
            }
            assert_eq!(select_load_arms(f), expect, "{src}");
            verify_module(&m).unwrap();
            if expect {
                let f = body(&m, "f");
                assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Load { .. })).count(), 1);
                assert!(!f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Brif { .. })));
            }
        }
    }

    #[test]
    fn return_arms_and_shared_return_cases() {
        const SHARED_RETURN: &str = "func @f(i8, i8, i64, i64) -> i64, i64 export {\n\
            block0(outer: i8, inner: i8, x: i64, y: i64):\n  brif outer, block1, block3(y, x)\n\
            block1:\n  brif inner, block2(y), block3(x, y)\n\
            block2(p: i64):\n  one = iconst.i64 1\n  sum = iadd p, one\n  return sum, y\n\
            block3(a: i64, b: i64):\n  return b, a\n}\n";
        let sr_cases: Vec<Vec<Val>> = [0i8, 1]
            .into_iter()
            .flat_map(|o| [0i8, -1].into_iter().map(move |i| vec![Val::i8(o), Val::i8(i), Val::i64(7), Val::i64(-1)]))
            .collect();
        for branch in ["block2(y), block3(x, y)", "block3(x, y), block2(y)"] {
            let (orig, m, changed) = run_ifconv(&SHARED_RETURN.replace("block2(y), block3(x, y)", branch));
            assert!(changed);
            let ir = text(&m, "f");
            assert_eq!((count_ops(&ir, "brif "), count_ops(&ir, "select "), count_ops(&ir, "return ")), (1, 2, 2), "{ir}");
            interp_check(&orig, &m, "f", &sr_cases);
        }
        for (from, to) in [
            ("block2(p: i64):", "block2(p: i64): cold"),
            ("iadd p, one", "load.i64 p"),
            ("iadd p, one", "udiv one, p"),
            ("iadd p, one", "nonnull.i64 p"),
            ("sum = iadd", "store one, p\n  sum = iadd"),
            ("return b, a", "diff = isub b, a\n  return diff, a"),
        ] {
            assert!(!run_ifconv(&SHARED_RETURN.replace(from, to)).2, "{from} -> {to}");
        }

        // Two shared returns must keep their return sites.
        assert!(
            !run_ifconv(
                "func @f(i8, i8, i64, i64) -> i64 export {\nblock0(a: i8, b: i8, x: i64, y: i64):\n  brif a, block1, block2\n\
                 block1:\n  brif b, block3(x), block4(y)\nblock2:\n  brif b, block3(y), block4(x)\n\
                 block3(p: i64):\n  return p\nblock4(q: i64):\n  return q\n}\n"
            )
            .2
        );

        // Return diamond budgets small literals and total work across both arms.
        let ret_diamond = "func @f(i8, i64) -> i64 export {\nblock0(cond: i8, x: i64):\n  brif cond, block1, block2\n\
            block1:\n  one = iconst.i64 1\n  inc = iadd x, one\n  seven = iconst.i64 7\n  masked = band inc, seven\n  return masked\n\
            block2:\n  diff = isub x, x\n  return diff\n}\n";
        let rd_cases: Vec<Vec<Val>> = [0i8, 3]
            .into_iter()
            .flat_map(|c| [0i64, 6, 7, i64::MAX, -1].into_iter().map(move |x| vec![Val::i8(c), Val::i64(x)]))
            .collect();
        for (other, expect) in [
            ("diff = isub x, x", true),
            ("diff = load.i64 x", false),
            ("tmp = iadd x, x\n  diff = bxor x, tmp", false),
        ] {
            let (orig, m, changed) = run_ifconv(&ret_diamond.replace("diff = isub x, x", other));
            assert_eq!(changed, expect);
            if expect {
                assert_eq!(body(&m, "f").layout.len(), 1);
                interp_check(&orig, &m, "f", &rd_cases);
            }
        }
    }

    /// Load speculation safety: TLS refusal, `deref_args`, `bool` flag dropping,
    /// `loaded_before_in` and `swap_loads` sync barriers, and i64 offset wrap/overflow.
    #[test]
    fn load_speculation_barriers_and_overflow_safety() {
        assert!(!speculatable_pure(&InstData::TlsAddr { data: DataId::new(0) }));
        assert!(speculatable_pure(&InstData::Iconst { ty: Type::I64, imm: 1 }));

        for (bytes, flags, expected) in [(16, "notrap", true), (8, "notrap", false), (16, "notrap volatile", false)] {
            let src = format!(
                "func @f(i64, i64) -> i8 export {{\n  deref_args 0 {bytes} 1 {bytes}\n\
                 block0(v0: i64, v1: i64):\n  v2 = load.i64 notrap v0\n  v3 = load.i64 notrap v1\n  v4 = icmp eq v2, v3\n  brif v4, block1, block2\n\
                 block1:\n  v5 = load.i64 {flags} v0+8\n  v6 = load.i64 {flags} v1+8\n  v7 = icmp eq v5, v6\n  return v7\n\
                 block2:\n  v8 = iconst.i8 0\n  return v8\n}}\n"
            );
            assert_eq!(run_ifconv(&src).2, expected, "{src}");
        }

        // Speculated conditional `bool` load must drop its `bool` range flag.
        let (_, m_bool, ch_bool) = run_ifconv(
            "func @f(i64, i64) -> i64 export {\n  ro_args 0 3\n  deref_args 0 3\n\
             block0(v0: i64, v1: i64):\n  v2 = iconst.i8 0\n  v3 = load.i16 notrap readonly v0\n  v8 = iconst.i16 7\n  v4 = icmp eq v3, v8\n  brif v4, block1, block2(v2)\n\
             block1:\n  v5 = load.i8 notrap readonly bool v0+1\n  jump block2(v5)\n\
             block2(v6: i8):\n  v7 = uext.i64 v6\n  return v7\n}\n",
        );
        assert!(ch_bool);
        let ir_bool = text(&m_bool, "f");
        assert!(ir_bool.contains("select") && !ir_bool.contains("bool"), "{ir_bool}");

        // `loaded_before_in` stops at any synchronizing atomic or fence.
        for (barrier, ok) in [
            ("", true),
            ("v9 = atomic_load.i64 relaxed v1", true),
            ("v9 = atomic_load.i64 acquire v1", false),
            ("v9 = atomic_load.i64 seqcst v1", false),
            ("atomic_store release v1, v1", false),
            ("atomic_store relaxed v1, v1", false),
            ("fence seqcst", false),
            ("v9 = atomic_rmw.i64 add acqrel v1, v1", false),
            ("v9 = atomic_cas.i64 seqcst v1, v1, v1", false),
        ] {
            for in_first in [true, false] {
                let (b0, b1) = if in_first { (barrier, "") } else { ("", barrier) };
                let src = format!(
                    "func @f(i64, i64) -> i64 export {{\nblock0(v0: i64, v1: i64):\n  v2 = load.i64 v0\n  {b0}\n  jump block1\n\
                     block1:\n  {b1}\n  jump block2\nblock2:\n  jump block3\nblock3:\n  v3 = load.i64 v0\n  v4 = iadd v2, v3\n  return v4\n}}\n"
                );
                let m = parse(&src);
                let f = body(&m, "f");
                let ana = crate::util::analyses_dom(f);
                assert_eq!(loaded_before_in(f, &ana.cfg, ana.dt(), f.block_insts(f.layout[3])[0], f.layout[2]), ok, "{src}");
            }
        }

        // `swap_loads` stops at sync barriers and refuses overflowing i64 offsets.
        for (barrier, swapped) in [
            ("", true),
            ("v9 = atomic_load.i64 relaxed v2", true),
            ("v9 = atomic_load.i64 acquire v2", false),
            ("fence acquire", false),
            ("fence seqcst", false),
        ] {
            let src = format!(
                "func @f(i8, i64, i64) -> i64 export {{\nblock0(v0: i8, v1: i64, v2: i64):\n\
                 v3 = select v0, v1, v2\n  v4 = load.i64 v3\n  {barrier}\n  v5 = select v0, v2, v1\n  v6 = load.i64 v5\n  v7 = iadd v4, v6\n  return v7\n}}\n"
            );
            let mut m = parse(&src);
            assert_eq!(swap_loads(m.bodies[0].as_mut().unwrap()), swapped, "{src}");
            verify_module(&m).unwrap();
        }
        let mut m_ovf = parse(
            "func @f(i8, i64) -> i64 export {\nblock0(c: i8, p: i64):\n  big = iconst.i64 9223372036854775807\n  zero = iconst.i64 0\n\
             s = select c, big, zero\n  a = iadd p, s\n  x = load.i64 notrap a+1\n\
             t = select c, zero, big\n  b = iadd p, t\n  y = load.i64 notrap b+1\n  r = iadd x, y\n  return r\n}\n",
        );
        assert!(!swap_loads(m_ovf.bodies[0].as_mut().unwrap()));
        verify_module(&m_ovf).unwrap();

        // Wrapped side-load offsets (pointer and stack slot) are never covered by the join load.
        let mut m_wrap = parse(
            "func @f(i8, i64) -> i64 export {\nblock0(c: i8, p: i64):\n  brif c, block1, block2\n\
             block1:\n  big = iconst.i64 9223372036854775800\n  at = iadd p, big\n  v = load.i64 at\n  jump block3\n\
             block2:\n  jump block3\nblock3:\n  j = load.i64 notrap p\n  return j\n}\n\
             func @g(i8) -> i64 export {\n  ss0 = slot 8 align 8\nblock0(c: i8):\n  s = stack_addr ss0\n  brif c, block1, block2\n\
             block1:\n  big = iconst.i64 9223372036854775800\n  at = iadd s, big\n  v = load.i64 at\n  jump block3\n\
             block2:\n  jump block3\nblock3:\n  j = load.i64 notrap s\n  return j\n}\n",
        );
        for f in m_wrap.bodies.iter_mut().flatten() {
            assert!(!ifconv(f));
        }
    }

    #[test]
    fn shared_side_blocks_and_loop_diamonds() {
        // Chained range check with tiny shared pure block flattens into one branchless block.
        let range_src = "func @range_step(i32, i32, i32, i64) -> i64 export {\n\
            block0(x: i32, lo: i32, hi: i32, half: i64):\n  c1 = icmp ult x, lo\n  brif c1, block2, block1\n\
            block1:\n  c2 = icmp ugt x, hi\n  brif c2, block2, block3\n\
            block2:\n  gt = icmp ugt x, hi\n  one = iconst.i8 1\n  r = bxor gt, one\n  jump block4(r)\n\
            block3:\n  z = iconst.i8 0\n  jump block4(z)\n\
            block4(flag: i8):\n  z64 = iconst.i64 0\n  add = select flag, z64, half\n  return add\n}\n";
        let (orig, m, changed) = run_pass_fn(range_src, "range_step", "ifconv", OptLevel::O3);
        assert!(changed);
        assert_eq!(body(&m, "range_step").layout.len(), 1, "{}", text(&m, "range_step"));
        let mut rcases = Vec::new();
        for lo in [0u32, 10, 100] {
            for hi in [lo, lo + 5] {
                for x in [0u32, lo.saturating_sub(1), lo, lo + 2, hi, hi + 1, u32::MAX] {
                    rcases.push(vec![Val::i32(x as i32), Val::i32(lo as i32), Val::i32(hi as i32), Val::u64(42)]);
                }
            }
        }
        interp_check(&orig, &m, "range_step", &rcases);

        // Shared side block with escaping def (`i1` dominating `block2`) must remain valid and refine.
        let esc_src = "func @loop_dom(i64, i64) -> i64 export {\n\
            block0(n: i64, init: i64):\n  z = iconst.i64 0\n  jump block1(z, init)\n\
            block1(i: i64, acc: i64):\n  one = iconst.i64 1\n  i1 = iadd i, one\n  c1 = icmp ult i, n\n  brif c1, block2, block3(acc)\n\
            block2:\n  acc1 = iadd acc, i1\n  c2 = icmp ult i1, n\n  brif c2, block1(i1, acc1), block3(acc1)\n\
            block3(res: i64):\n  return res\n}\n";
        let (orig_e, m_e, _) = run_pass_fn(esc_src, "loop_dom", "ifconv", OptLevel::O3);
        interp_check_i64(&orig_e, &m_e, "loop_dom", &[&[0, 10], &[1, 10], &[2, 10], &[5, 10]]);

        // Loop float lerp diamond flattens both branches while preserving exact IEEE-754 bits.
        let lerp_src = "func @lerp_loop(i64, i64, i64, i64) export {\n\
            block0(buf: i64, a_ptr: i64, b_ptr: i64, n: i64):\n  zero = iconst.i64 0\n  jump block1(zero)\n\
            block1(i: i64):\n  go = icmp ult i, n\n  brif go, block2, block7\n\
            block2:\n  sh = iconst.i64 2\n  off = ishl i, sh\n  pbuf = iadd buf, off\n  pa = iadd a_ptr, off\n  pb = iadd b_ptr, off\n  al = load.f32 notrap pbuf\n  x = load.f32 notrap pa\n  y = load.f32 notrap pb\n  f0 = fconst.f32 0x0\n  is0 = fcmp eq al, f0\n  brif is0, block6(x), block3\n\
            block3:\n  f1 = fconst.f32 0x3f800000\n  is1 = fcmp eq al, f1\n  brif is1, block6(y), block4\n\
            block4:\n  diff = fsub y, x\n  prod = fmul al, diff\n  res = fadd x, prod\n  jump block6(res)\n\
            block6(v: f32):\n  store notrap v, pbuf\n  one = iconst.i64 1\n  next = iadd i, one\n  jump block1(next)\n\
            block7:\n  return\n}\n";
        let (orig_l, m_l, ch_l) = run_pass_fn(lerp_src, "lerp_loop", "ifconv", OptLevel::O2);
        assert!(ch_l);
        let ir_l = text(&m_l, "lerp_loop");
        assert_eq!((count_ops(&ir_l, "brif "), count_ops(&ir_l, "select ")), (1, 2), "{ir_l}");
        for al in [0.0f32, -0.0, 1.0, 0.5, -0.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for x in [0.0f32, -0.0, 2.0, f32::NAN] {
                for y in [0.0f32, -0.0, 5.0, f32::NAN] {
                    let (b0, b1, b2) = (al.to_le_bytes(), x.to_le_bytes(), y.to_le_bytes());
                    check_buf_kernel(&orig_l, &m_l, "lerp_loop", &[b0.as_slice(), b1.as_slice(), b2.as_slice()], |p| {
                        vec![Val::u64(p[0]), Val::u64(p[1]), Val::u64(p[2]), Val::i64(1)]
                    });
                }
            }
        }

        // Acyclic fdiv diamond stays within MAX_PURE_SIDE_INSTS (not capped by loop weight).
        assert!(
            run_ifconv(
                "func @f(i8, f64, f64) -> f64 export {\nblock0(c: i8, a: f64, b: f64):\n  brif c, block1, block2\n\
                 block1:\n  x1 = fdiv a, b\n  x2 = fdiv x1, b\n  jump block3(x2)\n\
                 block2:\n  y1 = fdiv b, a\n  y2 = fdiv y1, a\n  jump block3(y2)\nblock3(r: f64):\n  return r\n}\n"
            )
            .2
        );

        // Loop-expanded budget still refuses trapping ops, nonnull, unproven loads, 5-op int arms, and heavy fdiv.
        let int_loop = "func @f(i64, i64, i64) -> i64 export {\n\
            block0(n: i64, a: i64, b: i64):\n  z = iconst.i64 0\n  jump block1(z, a)\n\
            block1(i: i64, acc: i64):\n  go = icmp ult i, n\n  brif go, block2, block6\n\
            block2:\n  c = icmp ne b, z\n  brif c, block3, block4\n\
            block3:\n  BODY\n  jump block5(r)\nblock4:\n  jump block5(acc)\n\
            block5(v: i64):\n  one = iconst.i64 1\n  ni = iadd i, one\n  jump block1(ni, v)\nblock6:\n  return acc\n}\n";
        for arm_body in [
            "r = sdiv acc, b",
            "r = udiv acc, b",
            "r = nonnull.i64 b",
            "r = load.i64 b",
            "fa = bitcast.f64 acc\n  fb = bitcast.f64 b\n  d1 = fdiv fa, fb\n  d2 = fdiv d1, fb\n  d3 = fdiv d2, fb\n  r = bitcast.i64 d3",
            "k1 = iconst.i64 3\n  t1 = ishl acc, k1\n  t2 = bxor t1, b\n  t3 = iadd t2, i\n  t4 = imul t3, b\n  r = isub t4, acc",
        ] {
            assert!(!run_ifconv(&int_loop.replace("BODY", arm_body)).2, "must not speculate:\n{arm_body}");
        }
        assert!(
            !run_ifconv(
                "func @heavy_fdiv(i64, f64, f64) -> f64 export {\nblock0(n: i64, a: f64, b: f64):\n  z = iconst.i64 0\n  jump block1(z, a)\n\
                 block1(i: i64, acc: f64):\n  go = icmp ult i, n\n  brif go, block2, block6\n\
                 block2:\n  fz = fconst.f64 0x0\n  c = fcmp gt acc, fz\n  brif c, block3, block4\n\
                 block3:\n  d1 = fdiv acc, b\n  d2 = fdiv d1, b\n  d3 = fdiv d2, b\n  s1 = fadd d3, b\n  r = fmul s1, acc\n  jump block5(r)\n\
                 block4:\n  jump block5(acc)\nblock5(v: f64):\n  one = iconst.i64 1\n  ni = iadd i, one\n  jump block1(ni, v)\nblock6:\n  return acc\n}\n"
            )
            .2
        );
    }
}
