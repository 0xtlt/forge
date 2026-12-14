//! If-conversion: turns small diamonds and triangles into `select`s.
//!
//! ```text
//! h: brif c, t, e        h: ...t insts...; ...e insts...
//! t: x = ...; jump j(x)   =>   v = select c, x, y; jump j(v)
//! e: y = ...; jump j(y)
//! ```
//! Applies when the side blocks have a single predecessor, are not cold,
//! contain at most a few pure instructions, and the join receives at most a
//! few differing values. Triangles (`brif c, t, j` with `t: ...; jump j`)
//! are handled the same way. A private return arm can also be paired with
//! a shared bare return whose operands are available on the branch edge.

use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::*;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    // Converting an inner diamond can make the one around it convertible
    // (`if x == y { if z ^ x { c } else { b } } else { a }`).
    let mut a = false;
    if f.layout.len() >= 2 {
        for _ in 0..3 {
            if !ifconv(f) {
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

type Address = (Value, i64);

/// `addr` as `c ? p : q` with `p`, `q` as (base, constant offset): a select
/// of pointers, or a base plus a select of constants (what instcombine makes
/// of `c ? base + k1 : base + k2`).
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

/// A conditional swap through pointers, `x = *(c ? q : p); y = *(c ? p : q)`
/// (sorting networks: `swap_if_less`), loads both `p` and `q` either way:
/// load them first and select the values, so the loads do not wait for the
/// compare.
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
            // This rewrite selects loaded scalar values. V128 requires a
            // vector mask and VSelect, not the scalar Select formed below.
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
            // The partner load, with nothing writing memory or synchronizing
            // (an acquire load or fence) in between: the rewrite reads both
            // pointers at the first load.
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
            // Each pointer is read by one of the two loads whatever `c` is:
            // keep only the guarantees both loads had.
            let flags = flags.common(fl2);
            let (li_p, vp) = make1(f, InstData::Load { ty, flags, addr: p.0, offset: op }, ty);
            let (li_q, vq) = make1(f, InstData::Load { ty, flags, addr: q.0, offset: oq }, ty);
            let (s1, v1) = make1(f, InstData::Select { cond, args: [vq, vp] }, ty);
            let (s2, v2) = make1(f, InstData::Select { cond, args: [vp, vq] }, ty);
            // x = *(c ? p : q) = c ? *p : *q ; y = *(c ? q : p)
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
/// Pure-only private side blocks may hold one extra instruction (e.g. an inner
/// `ifconv` result `icmp + bxor + select` feeding an enclosing range check).
const MAX_PURE_SIDE_INSTS: usize = 4;
const MAX_SELECTS: usize = 3;

/// If `b` is a candidate side block, returns its jump target and whether it is
/// shared with other predecessors (`npreds[b] > 1`, meaning it must be cloned
/// rather than moved into `h`).
fn side_block(
    f: &Function,
    b: Block,
    npreds: &[u32],
    h: Block,
    entry: Block,
    an: &mut Option<Analyses>,
    uses_cache: &mut Option<Vec<u32>>,
) -> Option<(BlockCall, bool)> {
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
    let all_pure = body.iter().all(|&i| f.inst(i).is_pure());
    if shared {
        // Cloning a shared side block duplicates its instructions into `h`,
        // so keep it tiny and free of dominance-dependent loads. Also verify
        // that none of `b`'s parameters or defined values escape `b` (e.g.
        // when `b` is a loop header dominating `h` and `dest.block`): bypassing
        // `b` on one edge would leave those dominating values stale.
        if non_const > MAX_SIDE_INSTS || body.len() > MAX_SIDE_INSTS + 3 {
            return None;
        }
        if !all_pure && !body.iter().all(|&i| f.inst(i).is_pure() || dereferenceable_load(f, i)) {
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
        return Some((dest, true));
    }
    let limit = if all_pure { MAX_PURE_SIDE_INSTS } else { MAX_SIDE_INSTS };
    if non_const > limit {
        return None;
    }
    if !all_pure && !body.iter().all(|&i| f.inst(i).is_pure() || dereferenceable_load(f, i) || covered_load(f, i, dest.block) || loaded_before_cached(f, i, h, an)) {
        return None;
    }
    Some((dest, false))
}

/// Reference argument guarantees hold throughout this function, including
/// paths on which the original conditional load was not executed.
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

/// Whether `[off, off + size)` stays inside `[base, base + len)` without
/// wrapping the offset arithmetic: a wrapped end must not look in range.
fn within(off: i64, size: i64, base: i64, len: i64) -> bool {
    base <= off && off.checked_add(size).zip(base.checked_add(len)).is_some_and(|(end, limit)| end <= limit)
}

/// A load that may run early: the join block loads a range covering it
/// before any side effect, so if it could fault the program faults anyway
/// (e.g. `(a.0, a.1) < (b.0, b.1)` on slice elements that are then copied
/// as a whole).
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
    // Follow unconditional jumps from the join (inlined comparators end in
    // a block that jumps on to the code using the result).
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
                // A copy reads its source before writing anything (e.g. the
                // element moved into the scratch buffer of a partition).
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

/// The CFG and dominator tree of the function, computed on first use and
/// dropped by the caller whenever it changes the function.
type Analyses = std::rc::Rc<crate::util::Analyses>;

/// A load that may run at the end of `h` because the same bytes were
/// already read on every path to `h`, by a load in a dominator of `h`, and
/// no call (which could free them) lies on any path from that load to `h`
/// (e.g. the pivot of a partition, read once before the loop and compared
/// field by field in it).
/// The analyses are shared between queries.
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
    // A call, or a synchronizing atomic: either may let another thread
    // free or change what the earlier load read.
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
    ifconv_where(f, None)
}

/// [`ifconv`] of the branches that end one of `blocks` (by index), as many
/// rounds as [`run`] makes. Operands are left with no alias.
pub(crate) fn run_in(f: &mut Function, blocks: &BitSet) -> bool {
    let mut changed = false;
    for _ in 0..3 {
        if !ifconv_where(f, Some(blocks)) {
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

fn ifconv_where(f: &mut Function, only: Option<&BitSet>) -> bool {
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
    for bi in 0..f.layout.len() {
        let h = f.layout[bi];
        if only.is_some_and(|s| !s.contains(h.index())) {
            continue;
        }
        let Some(t) = f.terminator(h) else { continue };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) else { continue };
        let (tb, eb) = (then_dest.block, else_dest.block);
        if tb == eb {
            // brif c, j(a..), j(b..)  =>  jump j(select c, a, b ..)
            let ta: SmallVec<[Value; 4]> = f.list(then_dest.args).iter().map(|&v| f.resolve(v)).collect();
            let ea: SmallVec<[Value; 4]> = f.list(else_dest.args).iter().map(|&v| f.resolve(v)).collect();
            if ta.iter().zip(&ea).filter(|(a, b)| a != b).count() > MAX_SELECTS || needs_vector_select(f, &ta, &ea) {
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
            continue;
        }
        if tb == entry || eb == entry {
            continue;
        }
        if let Some((tr, er)) = return_arms(f, h, tb, eb, &npreds) {
            // Both sides return: merge them into one select + return.
            let targs = subst(f, tb, then_dest.args, tr);
            let eargs = subst(f, eb, else_dest.args, er);
            if targs.iter().zip(&eargs).filter(|(a, b)| a != b).count() > MAX_SELECTS || needs_vector_select(f, &targs, &eargs) {
                continue;
            }
            for (side, bc) in [(tb, then_dest), (eb, else_dest)] {
                // A shared return keeps its parameters for the remaining edges.
                // Its return operands on this edge were translated by subst.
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
            continue;
        }
        let ts = side_block(f, tb, &npreds, h, entry, &mut an, &mut uses_cache);
        let es = side_block(f, eb, &npreds, h, entry, &mut an, &mut uses_cache);
        // (join, then-side info, else-side info)
        // Each side is `Option<(Block, BlockCall /* jump dest */, bool /* shared */)>`.
        let (join, t_side, e_side) = match (ts, es) {
            (Some((tj, tsh)), Some((ej, esh))) if tj.block == ej.block => {
                (tj.block, Some((tb, tj, tsh)), Some((eb, ej, esh)))
            }
            (Some((tj, tsh)), _) if tj.block == eb => (eb, Some((tb, tj, tsh)), None),
            (_, Some((ej, esh))) if ej.block == tb => (tb, None, Some((eb, ej, esh))),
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
        // Note: cloning a shared side only replaces values defined inside that
        // side (so two operands equal in preview stay distinct after cloning,
        // while differing types/vectors remain identical). Check the upper bound
        // on selects and vector selects conservatively.
        let nsel = targs_preview.iter().zip(&eargs_preview).filter(|(a, b)| a != b).count();
        if nsel > MAX_SELECTS || needs_vector_select(f, &targs_preview, &eargs_preview) {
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
                // Clone `s`'s body into `moved` without touching `s`, leaving it
                // intact for its remaining predecessor(s).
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
    }
    if changed {
        remove_unreachable_blocks(f);
        crate::util::resolve_aliases(f);
    }
    changed
}

/// At least one return must be private: it moves into the head. A shared
/// return stays in place and supplies only its operands on this edge.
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
        return insts.all(|&i| f.inst(i).is_pure() || dereferenceable_load(f, i)).then_some((ta, ea));
    }
    // Across a shared exit, or when small immediates pushed an arm over
    // its usual limit, bound the cost of executing both sides together.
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
    use forge_interp::{Val, check_refines, run_outcome};

    const SHARED_RETURN: &str = r#"
func @f(i8, i8, i64, i64) -> i64, i64 export {
block0(outer: i8, inner: i8, x: i64, y: i64):
  brif outer, block1, block3(y, x)
block1:
  brif inner, block2(y), block3(x, y)
block2(p: i64):
  one = iconst.i64 1
  sum = iadd p, one
  return sum, y
block3(a: i64, b: i64):
  return b, a
}
"#;

    #[test]
    fn shared_return_keeps_other_edges_and_reorders_results() {
        for branch in ["block2(y), block3(x, y)", "block3(x, y), block2(y)"] {
            let src = SHARED_RETURN.replace("block2(y), block3(x, y)", branch);
            let orig = forge_ir::parse::parse_module(&src).unwrap();
            let mut m = orig.clone();
            let id = m.decls.func_by_name("f").unwrap();
            let f = m.bodies[id.index()].as_mut().unwrap();
            assert!(ifconv(f));
            let text = forge_ir::print::function_to_string(f, None);
            assert_eq!(text.matches("brif ").count(), 1, "{text}");
            assert_eq!(text.matches("select ").count(), 2, "{text}");
            assert_eq!(text.matches("return ").count(), 2, "{text}");
            forge_ir::verify::verify_module(&m).unwrap();
            for outer in [0, 1] {
                for inner in [0, -1] {
                    let args = [Val::i8(outer), Val::i8(inner), Val::i64(7), Val::i64(-1)];
                    check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
                }
            }
        }
    }

    #[test]
    fn shared_return_only_speculates_cheap_private_integer_work() {
        for (from, to) in [
            ("block2(p: i64):", "block2(p: i64): cold"),
            ("iadd p, one", "load.i64 p"),
            ("iadd p, one", "udiv one, p"),
            ("iadd p, one", "nonnull.i64 p"),
            ("sum = iadd", "store one, p\n  sum = iadd"),
            ("return b, a", "diff = isub b, a\n  return diff, a"),
        ] {
            let src = SHARED_RETURN.replace(from, to);
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            forge_ir::verify::verify_module(&m).unwrap();
            let f = m.bodies[0].as_mut().unwrap();
            assert!(!ifconv(f), "{src}");
        }
    }

    #[test]
    fn two_shared_returns_keep_their_original_return_sites() {
        let mut m = forge_ir::parse::parse_module(r#"
func @f(i8, i8, i64, i64) -> i64 export {
block0(a: i8, b: i8, x: i64, y: i64):
  brif a, block1, block2
block1:
  brif b, block3(x), block4(y)
block2:
  brif b, block3(y), block4(x)
block3(p: i64):
  return p
block4(q: i64):
  return q
}
"#).unwrap();
        assert!(!ifconv(m.bodies[0].as_mut().unwrap()));
        forge_ir::verify::verify_module(&m).unwrap();
    }

    #[test]
    fn return_diamond_budgets_small_literals_and_work_on_both_sides() {
        let src = r#"
func @f(i8, i64) -> i64 export {
block0(cond: i8, x: i64):
  brif cond, block1, block2
block1:
  one = iconst.i64 1
  inc = iadd x, one
  seven = iconst.i64 7
  masked = band inc, seven
  return masked
block2:
  diff = isub x, x
  return diff
}
"#;
        for (other, expect) in [
            ("diff = isub x, x", true),
            ("diff = load.i64 x", false),
            ("tmp = iadd x, x\n  diff = bxor x, tmp", false),
        ] {
            let orig = forge_ir::parse::parse_module(&src.replace("diff = isub x, x", other)).unwrap();
            let mut m = orig.clone();
            let id = m.decls.func_by_name("f").unwrap();
            let f = m.bodies[id.index()].as_mut().unwrap();
            assert_eq!(ifconv(f), expect);
            forge_ir::verify::verify_module(&m).unwrap();
            if expect {
                assert_eq!(m.body(id).unwrap().layout.len(), 1);
                for cond in [0, 3] {
                    for x in [0, 6, 7, i64::MAX, -1] {
                        let args = [Val::i8(cond), Val::i64(x)];
                        check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
                    }
                }
            }
        }
    }

    #[test]
    fn reference_fields_can_be_compared_without_short_circuit_branches() {
        for (bytes, flags, expected) in [(16, "notrap", true), (8, "notrap", false), (16, "notrap volatile", false)] {
            let src = format!(r#"
func @f(i64, i64) -> i8 export {{
  deref_args 0 {bytes} 1 {bytes}
block0(v0: i64, v1: i64):
  v2 = load.i64 notrap v0
  v3 = load.i64 notrap v1
  v4 = icmp eq v2, v3
  brif v4, block1, block2
block1:
  v5 = load.i64 {flags} v0+8
  v6 = load.i64 {flags} v1+8
  v7 = icmp eq v5, v6
  return v7
block2:
  v8 = iconst.i8 0
  return v8
}}
"#);
            let mut module = forge_ir::parse::parse_module(&src).unwrap();
            let f = module.bodies[0].as_mut().unwrap();
            assert_eq!(ifconv(f), expected, "{src}");
            forge_ir::verify::verify_function(f, Some(&module.decls)).unwrap();
        }
    }

    /// The side block's load runs unconditionally once it is a select arm:
    /// it can no longer promise a `bool`.
    #[test]
    fn a_speculated_bool_load_drops_its_range() {
        let mut module = forge_ir::parse::parse_module(r#"
func @f(i64, i64) -> i64 export {
  ro_args 0 3
  deref_args 0 3
block0(v0: i64, v1: i64):
  v2 = iconst.i8 0
  v3 = load.i16 notrap readonly v0
  v8 = iconst.i16 7
  v4 = icmp eq v3, v8
  brif v4, block1, block2(v2)
block1:
  v5 = load.i8 notrap readonly bool v0+1
  jump block2(v5)
block2(v6: i8):
  v7 = uext.i64 v6
  return v7
}
"#).unwrap();
        let f = module.bodies[0].as_mut().unwrap();
        assert!(ifconv(f));
        forge_ir::verify::verify_function(f, Some(&module.decls)).unwrap();
        let text = forge_ir::print::function_to_string(f, None);
        assert!(text.contains("select"), "{text}");
        assert!(!text.contains("bool"), "{text}");
    }

    /// An earlier load proves a place readable only while no other thread
    /// can have freed it since: a synchronizing atomic between the two
    /// loads (in the earlier load's block or on the way) breaks the proof.
    #[test]
    fn loaded_before_stops_at_synchronizing_atomics() {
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
            for in_first_block in [true, false] {
                let (b0, b1) = if in_first_block { (barrier, "") } else { ("", barrier) };
                let src = format!(r#"
func @f(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
  v2 = load.i64 v0
  {b0}
  jump block1
block1:
  {b1}
  jump block2
block2:
  jump block3
block3:
  v3 = load.i64 v0
  v4 = iadd v2, v3
  return v4
}}
"#);
                let m = forge_ir::parse::parse_module(&src).unwrap();
                let f = m.bodies.iter().flatten().next().unwrap();
                let ana = crate::util::analyses_dom(f);
                // `h` is where the load at the head of the next block moves.
                let h = f.layout[2];
                let i = f.block_insts(f.layout[3])[0];
                assert_eq!(loaded_before_in(f, &ana.cfg, ana.dt(), i, h), ok, "{src}");
            }
        }
    }

    /// Both loads are read where the first one was: an acquire load or a
    /// fence between them would let the second read data before it is
    /// published.
    #[test]
    fn swap_loads_stop_at_sync_barriers() {
        for (barrier, swapped) in [
            ("", true),
            ("v9 = atomic_load.i64 relaxed v2", true),
            ("v9 = atomic_load.i64 acquire v2", false),
            ("fence acquire", false),
            ("fence seqcst", false),
        ] {
            let src = format!(r#"
func @f(i8, i64, i64) -> i64 export {{
block0(v0: i8, v1: i64, v2: i64):
  v3 = select v0, v1, v2
  v4 = load.i64 v3
  {barrier}
  v5 = select v0, v2, v1
  v6 = load.i64 v5
  v7 = iadd v4, v6
  return v7
}}
"#);
            let mut module = forge_ir::parse::parse_module(&src).unwrap();
            let f = module.bodies[0].as_mut().unwrap();
            assert_eq!(swap_loads(f), swapped, "{src}");
            forge_ir::verify::verify_function(f, Some(&module.decls)).unwrap();
        }
    }

    /// A wrapped offset must not look like it stays inside the join's load:
    /// `p + 2^63 - 8` names memory far away, so the join's 8 bytes at `p` do
    /// not prove the side load readable. Same for a stack slot.
    #[test]
    fn a_wrapped_side_load_offset_is_not_covered_by_the_join_load() {
        let mut m = forge_ir::parse::parse_module(
            r#"
func @f(i8, i64) -> i64 export {
block0(c: i8, p: i64):
  brif c, block1, block2
block1:
  big = iconst.i64 9223372036854775800
  at = iadd p, big
  v = load.i64 at
  jump block3
block2:
  jump block3
block3:
  j = load.i64 notrap p
  return j
}
func @g(i8) -> i64 export {
  ss0 = slot 8 align 8
block0(c: i8):
  s = stack_addr ss0
  brif c, block1, block2
block1:
  big = iconst.i64 9223372036854775800
  at = iadd s, big
  v = load.i64 at
  jump block3
block2:
  jump block3
block3:
  j = load.i64 notrap s
  return j
}
"#,
        )
        .unwrap();
        for f in m.bodies.iter_mut().flatten() {
            assert!(!ifconv(f), "{}", forge_ir::print::function_to_string(f, Some(&m.decls)));
        }
    }

    /// `1 + i64::MAX` wraps i64: the load offsets are not the ones the select
    /// arms name, so the pair is left alone.
    #[test]
    fn a_swap_offset_that_overflows_i64_is_not_swapped() {
        let mut m = forge_ir::parse::parse_module(
            r#"
func @f(i8, i64) -> i64 export {
block0(c: i8, p: i64):
  big = iconst.i64 9223372036854775807
  zero = iconst.i64 0
  s = select c, big, zero
  a = iadd p, s
  x = load.i64 notrap a+1
  t = select c, zero, big
  b = iadd p, t
  y = load.i64 notrap b+1
  r = iadd x, y
  return r
}
"#,
        )
        .unwrap();
        let f = m.bodies[0].as_mut().unwrap();
        assert!(!swap_loads(f));
        forge_ir::verify::verify_function(f, Some(&m.decls)).unwrap();
    }

    /// Range-table binary search comparator (`if x < lo -> shared; else if x > hi -> shared; else -> join(0)`):
    /// cloning the tiny shared pure block lets both branches if-convert to `select`.
    #[test]
    fn if_converts_chained_range_check_with_shared_side_block() {
        let orig = forge_ir::parse::parse_module(
            r#"
func @range_step(i32, i32, i32, i64) -> i64 export {
block0(x: i32, lo: i32, hi: i32, half: i64):
  c1 = icmp ult x, lo
  brif c1, block2, block1
block1:
  c2 = icmp ugt x, hi
  brif c2, block2, block3
block2:
  gt = icmp ugt x, hi
  one = iconst.i8 1
  r = bxor gt, one
  jump block4(r)
block3:
  z = iconst.i8 0
  jump block4(z)
block4(flag: i8):
  z64 = iconst.i64 0
  add = select flag, z64, half
  return add
}
"#,
        )
        .unwrap();
        forge_ir::verify::verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("range_step").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(run(m.bodies[id.index()].as_mut().unwrap(), &cx));
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.body(id).unwrap();
        assert_eq!(f.layout.len(), 1, "expected branchless single block:\n{}", forge_ir::print::function_to_string(f, Some(&m.decls)));
        for lo in [0u32, 10, 100] {
            for hi in [lo, lo + 5] {
                for x in [0u32, lo.saturating_sub(1), lo, lo + 2, hi, hi + 1, u32::MAX] {
                    let args = [Val::i32(x as i32), Val::i32(lo as i32), Val::i32(hi as i32), Val::u64(42)];
                    check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
                }
            }
        }
    }

    #[test]
    fn shared_side_block_with_escaping_def_is_not_if_converted() {
        let orig = forge_ir::parse::parse_module(
            r#"
func @loop_dom(i64, i64) -> i64 export {
block0(n: i64, init: i64):
  z = iconst.i64 0
  jump block1(z, init)
block1(i: i64, acc: i64):
  one = iconst.i64 1
  i1 = iadd i, one
  c1 = icmp ult i, n
  brif c1, block2, block3(acc)
block2:
  acc1 = iadd acc, i1
  c2 = icmp ult i1, n
  brif c2, block1(i1, acc1), block3(acc1)
block3(res: i64):
  return res
}
"#,
        )
        .unwrap();
        forge_ir::verify::verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("loop_dom").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let _ = run(m.bodies[id.index()].as_mut().unwrap(), &cx);
        forge_ir::verify::verify_module(&m).unwrap();
        for n in [0i64, 1, 2, 5] {
            let args = [Val::i64(n), Val::i64(10)];
            check_refines(&run_outcome(&orig, id, &args, 1000), &run_outcome(&m, id, &args, 1000)).unwrap();
        }
    }
}
