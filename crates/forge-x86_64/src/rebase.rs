//! Constant offsets folded back into the accesses that use them.
//!
//! Loop-invariant code motion takes `t = p + C` out of a loop when `t` is
//! the base of a table read inside it (`r.tables[LITLEN_TABLE].fast_lookup
//! [i]` in `miniz_oxide`'s inflate loop: four tables at four offsets of one
//! struct). On AArch64 that saves an add per access (`[x, i, lsl #1]` has no
//! displacement); x86-64 addressing has one (`[p + i*2 + C]`), and every
//! such `t` held across the loop is a register the loop no longer has. Here
//! each access through `t` reads `p` plus the constant instead, when every
//! use of `t` is such an access (directly, or through `t + x` used only as
//! addresses), so `t` dies and only `p` stays live:
//!
//! ```text
//! t = iadd p, 512            ...
//! a = iadd i2, t        =>   a = iadd i2, p
//! v = load.i16 a             v = load.i16 a+512
//! ```
//! The same bytes are read and written: only how the address is spelled
//! changes.

use forge_ir::*;

/// `t = p + C` (possibly behind a `nonnull`), `C` a displacement.
fn offset_base(f: &Function, t: Value) -> Option<(Value, i32)> {
    let mut v = f.resolve(t);
    if let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(v) {
        v = f.resolve(arg);
    }
    if f.value_type(v) != Type::I64 {
        return None;
    }
    let &InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } = f.value_inst_data(v)? else { return None };
    let k = |x: Value| match f.value_inst_data(f.resolve(x)) {
        Some(&InstData::Iconst { imm, .. }) => Some(imm),
        _ => None,
    };
    let (p, c) = match (k(a), k(b)) {
        (None, Some(c)) => (a, c),
        (Some(c), None) => (b, c),
        _ => return None,
    };
    Some((f.resolve(p), i32::try_from(c).ok()?))
}

/// The address operand of a load or store, and its offset.
fn access(d: &InstData) -> Option<(Value, i32)> {
    match *d {
        InstData::Load { addr, offset, .. } | InstData::Store { addr, offset, .. } => Some((addr, offset)),
        _ => None,
    }
}

/// `func` with the accesses through such `t` rebased on `p`, or `None`
/// when there is none.
pub(crate) fn rebase(func: &Function) -> Option<Function> {
    let offsets = rebase_offsets(func);
    let absolute = rebase_absolute(offsets.as_ref().unwrap_or(func)).or(offsets);
    rebase_shared_absolute(absolute.as_ref().unwrap_or(func)).or(absolute)
}

fn rebase_offsets(func: &Function) -> Option<Function> {
    let f = func;
    // Cheap test first: an access whose address is `t` or `t + x`.
    let through = |a: Value| -> Option<Value> {
        let a = f.resolve(a);
        if offset_base(f, a).is_some() {
            return Some(a);
        }
        let &InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } = f.value_inst_data(a)? else { return None };
        [x, y].into_iter().map(|v| f.resolve(v)).find(|&v| offset_base(f, v).is_some())
    };
    if !f.layout_insts().any(|(_, i)| access(f.inst(i)).is_some_and(|(a, _)| through(a).is_some())) {
        return None;
    }
    // Only collect the layout for the repeated scans below when there
    // is an address to investigate.
    let mut insts = Vec::with_capacity(f.insts.len());
    let nv = f.values.len();
    let mut uses = vec![0u32; nv];
    // Uses as the address of an access.
    let mut addr_uses = vec![0u32; nv];
    for (_, i) in f.layout_insts() {
        insts.push(i);
        f.for_each_arg(i, |v| uses[f.resolve(v).index()] += 1);
        if let Some((a, _)) = access(f.inst(i)) {
            let a = f.resolve(a);
            // A store of the address itself is no address use.
            if !matches!(*f.inst(i), InstData::Store { value, .. } if f.resolve(value) == a) {
                addr_uses[a.index()] += 1;
            }
        }
    }
    // `t` -> the uses that fold: direct accesses, plus each `t + x` whose
    // only uses are accesses.
    let mut folds = vec![0u32; nv];
    let mut sums: Vec<(Value, Value)> = Vec::new(); // (t + x, t)
    for &i in &insts {
        let InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } = *f.inst(i) else { continue };
        let a = f.first_result(i);
        if f.value_type(a) != Type::I64 || uses[a.index()] == 0 || addr_uses[a.index()] != uses[a.index()] {
            continue;
        }
        let (x, y) = (f.resolve(x), f.resolve(y));
        if x == y {
            continue;
        }
        if let Some(t) = [x, y].into_iter().find(|&v| offset_base(f, v).is_some()) {
            folds[t.index()] += 1;
            sums.push((a, t));
        }
    }
    for v in 0..nv {
        folds[v] += addr_uses[v];
    }
    // Every use of `t` folds, and `t` is the only use of the add behind a
    // `nonnull`.
    let rebased = |t: Value| -> Option<(Value, i32)> {
        let (p, c) = offset_base(f, t)?;
        if folds[t.index()] != uses[t.index()] {
            return None;
        }
        if let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(t)
            && uses[f.resolve(arg).index()] != 1
        {
            return None;
        }
        Some((p, c))
    };
    // Every access through each rebased `t` must take the larger offset.
    let fits = |o: i32, c: i32| o.checked_add(c).is_some();
    let mut ok = vec![true; nv];
    let sum_of: rustc_hash::FxHashMap<Value, Value> = sums.iter().copied().collect();
    for &i in &insts {
        let Some((a, o)) = access(f.inst(i)) else { continue };
        let a = f.resolve(a);
        let t = sum_of.get(&a).copied().unwrap_or(a);
        if let Some((_, c)) = rebased(t)
            && !fits(o, c)
        {
            ok[t.index()] = false;
        }
    }
    let plan = |t: Value| rebased(t).filter(|_| ok[t.index()]);
    if !insts.iter().any(|&i| {
        access(f.inst(i)).is_some_and(|(a, _)| {
            let a = f.resolve(a);
            plan(sum_of.get(&a).copied().unwrap_or(a)).is_some()
        })
    }) {
        return None;
    }
    let mut g = func.clone();
    for &(a, t) in &sums {
        let Some((p, _)) = plan(t) else { continue };
        let d = f.value_inst(a).expect("an add");
        g.map_args(d, |v| if f.resolve(v) == t { p } else { v });
    }
    for &i in &insts {
        let Some((a, _)) = access(f.inst(i)) else { continue };
        let a = f.resolve(a);
        let (t, sum) = match sum_of.get(&a) {
            Some(&t) => (t, true),
            None => (a, false),
        };
        let Some((p, c)) = plan(t) else { continue };
        match g.insts[i.index()] {
            InstData::Load { ref mut addr, ref mut offset, .. } | InstData::Store { ref mut addr, ref mut offset, .. } => {
                if !sum {
                    *addr = p;
                }
                *offset += c;
            }
            _ => unreachable!(),
        }
    }
    Some(g)
}

/// An address computed from a dynamic index and a constant too large for a
/// signed displacement. These constants otherwise need separate movabs
/// instructions even if they differ by only a field offset.
fn absolute_base(f: &Function, a: Value) -> Option<(Value, i64)> {
    if f.value_type(a) != Type::I64 {
        return None;
    }
    let &InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } = f.value_inst_data(a)? else {
        return None;
    };
    let k = |v: Value| match f.value_inst_data(f.resolve(v)) {
        Some(&InstData::Iconst { imm, .. }) => Some(imm),
        _ => None,
    };
    let (base, c) = match (k(x), k(y)) {
        (Some(c), None) => (x, c),
        (None, Some(c)) => (y, c),
        _ => return None,
    };
    // Keep both the original base and the representative as actual full-width
    // constants. A signed i32 could have been folded without a register.
    if i32::try_from(c).is_ok() || (c as u64) <= u64::from(u32::MAX) {
        return None;
    }
    Some((f.resolve(base), c))
}

/// Share a nearby absolute base between address-only adds in one block, e.g.
/// `(i << 3) + 0x1000000008` and `(j << 3) + 0x1000000010`.
/// Reuse the first base's existing SSA definition and put the difference into
/// each load/store's displacement. No constants or addresses change meaning,
/// and no extra base register is introduced. Bound the reuse window and
/// exclude cross-block accesses and calls to avoid lengthening live ranges
/// across control flow or call-clobbered registers.
fn rebase_absolute(f: &Function) -> Option<Function> {
    if !f.layout_insts().any(|(_, i)| access(f.inst(i)).is_some_and(|(a, _)| absolute_base(f, f.resolve(a)).is_some())) {
        return None;
    }
    let uses = f.use_counts();
    let mut accesses: rustc_hash::FxHashMap<Value, Vec<(usize, Inst, i32)>> = Default::default();
    let mut region = 0;
    let mut previous = None;
    for (b, i) in f.layout_insts() {
        if previous != Some(b) || f.inst(i).is_call() {
            region += 1;
            previous = Some(b);
        }
        let Some((a, o)) = access(f.inst(i)) else { continue };
        let a = f.resolve(a);
        if absolute_base(f, a).is_none()
            || matches!(*f.inst(i), InstData::Store { value, .. } if f.resolve(value) == a)
        {
            continue;
        }
        accesses.entry(a).or_default().push((region, i, o));
    }

    // One representative per 4 KiB region, per basic block. The page is
    // only a profitability heuristic; we still check each signed addition.
    let mut representatives: rustc_hash::FxHashMap<u64, (Value, i64, usize)> = Default::default();
    let mut last_block = None;
    let mut region = 0;
    let mut plans = Vec::new();
    for (pos, (b, i)) in f.layout_insts().enumerate() {
        if last_block != Some(b) || f.inst(i).is_call() {
            representatives.clear();
            region += 1;
            last_block = Some(b);
        }
        let InstData::Binary { op: BinaryOp::Iadd, .. } = *f.inst(i) else { continue };
        let a = f.first_result(i);
        let Some((base, c)) = absolute_base(f, a) else { continue };
        let Some(readers) = accesses.get(&a) else { continue };
        if readers.len() != uses[a.index()] as usize || readers.iter().any(|&(r, _, _)| r != region) {
            continue;
        }
        let key = (c as u64) >> 12;
        let representative = representatives.get(&key).copied();
        if let Some((r, rc, at)) = representative
            && pos - at <= 64
            && r != base
            && let Some(delta) = c.checked_sub(rc).and_then(|d| i32::try_from(d).ok())
            && readers.iter().all(|&(_, _, o)| o.checked_add(delta).is_some())
        {
            plans.push((i, base, r, a, delta));
        } else {
            representatives.insert(key, (base, c, pos));
        }
    }
    if plans.is_empty() {
        return None;
    }
    let mut g = f.clone();
    for (i, base, representative, a, delta) in plans {
        g.map_args(i, |v| if f.resolve(v) == base { representative } else { v });
        for &(_, user, _) in &accesses[&a] {
            match &mut g.insts[user.index()] {
                InstData::Load { offset, .. } | InstData::Store { offset, .. } => *offset += delta,
                _ => unreachable!(),
            }
        }
    }
    Some(g)
}

/// A full-width constant already held for addresses in multiple blocks.
struct SharedBase {
    value: Value,
    constant: i64,
    def: Inst,
    adds: Vec<Inst>,
}

type Location = (Block, usize);

/// Wide constants can be merged across short, call-free paths when both are
/// already live across blocks. Unlike the local pass, remove a constant only
/// if *all* its uses go through address-only adds. The retained constant may
/// have other uses: its bit pattern and original uses are unchanged.
fn rebase_shared_absolute(f: &Function) -> Option<Function> {
    use forge_ir::analysis::{Cfg, DomTree};
    use rustc_hash::FxHashMap;
    // Keep the more expensive CFG analysis confined to short functions; do
    // not lengthen live ranges through large inlined bodies or loops.
    if !(2..=32).contains(&f.layout.len()) {
        return None;
    }
    let mut wide = 0;
    for (pos, (_, i)) in f.layout_insts().enumerate() {
        if pos >= 160 {
            return None;
        }
        if let InstData::Iconst { ty: Type::I64, imm } = *f.inst(i)
            && i32::try_from(imm).is_err()
            && (imm as u64) > u64::from(u32::MAX)
        {
            wide += 1;
        }
    }
    if wide < 2 {
        return None;
    }
    let mut pages: FxHashMap<u64, Vec<SharedBase>> = Default::default();
    let mut loc = vec![(Block::INVALID, 0); f.insts.len()];
    for &b in &f.layout {
        for (pos, &i) in f.block_insts(b).iter().enumerate() {
            loc[i.index()] = (b, pos);
            if !matches!(f.inst(i), InstData::Binary { op: BinaryOp::Iadd, .. }) {
                continue;
            }
            let Some((value, constant)) = absolute_base(f, f.first_result(i)) else { continue };
            let def = f.value_inst(value).expect("an iconst");
            let bases = pages.entry((constant as u64) >> 12).or_default();
            if let Some(base) = bases.iter_mut().find(|base| base.value == value) {
                base.adds.push(i);
            } else {
                bases.push(SharedBase { value, constant, def, adds: vec![i] });
            }
        }
    }
    // An existing cross-block use means the base is not merely a one-use
    // rematerialized constant. Both bases must already have this property.
    let shared = |base: &SharedBase| base.adds.len() >= 2 && base.adds.iter().any(|i| loc[i.index()].0 != loc[base.def.index()].0);
    pages.retain(|_, bases| {
        bases.retain(shared);
        (2..=16).contains(&bases.len())
    });
    if pages.is_empty() {
        return None;
    }
    let uses = f.use_counts();
    let mut readers: FxHashMap<Value, Vec<(Inst, i32)>> = Default::default();
    for (_, i) in f.layout_insts() {
        // Atomic loads have no explicit displacement in IR. Keep the atomic
        // op and encode its small delta with an address add, folded by amode.
        let addr = match *f.inst(i) {
            InstData::AtomicLoad { addr, .. } => Some((addr, 0)),
            _ => access(f.inst(i)),
        };
        let Some((a, o)) = addr else { continue };
        let a = f.resolve(a);
        if absolute_base(f, a).is_some() && !matches!(*f.inst(i), InstData::Store { value, .. } if f.resolve(value) == a) {
            readers.entry(a).or_default().push((i, o));
        }
    }
    let cfg = Cfg::compute(f);
    let dom = DomTree::compute(f, &cfg);
    let mut plans = Vec::new();
    for bases in pages.values() {
        // Pick a single representative for the page, on dominance and the
        // number of constants actually eliminated, not the number of reads.
        let mut best = Vec::new();
        for rep in bases {
            let mut candidates = Vec::new();
            let from = loc[rep.def.index()];
            for base in bases {
                if base.value == rep.value || base.adds.len() != uses[base.value.index()] as usize {
                    continue;
                }
                // Only merge compact field displacements across blocks. A
                // disp32 replacing a zero displacement can cost four bytes
                // per access, quickly erasing the movabs saving.
                let Some(delta) = base.constant.checked_sub(rep.constant).and_then(|d| i8::try_from(d).ok()).map(i32::from) else { continue };
                let base_def = loc[base.def.index()];
                // A use of the retained constant after the old base's
                // definition makes their original live ranges overlap: we do
                // not bridge otherwise disjoint ranges merely to save bytes.
                if !rep.adds.iter().any(|&i| forward_reaches(&cfg, &dom, base_def, loc[i.index()])) {
                    continue;
                }
                if !base.adds.iter().all(|&i| {
                    let a = f.first_result(i);
                    let Some(users) = readers.get(&a) else { return false };
                    users.len() == uses[a.index()] as usize
                        && call_free_region(f, &cfg, &dom, from, loc[i.index()])
                        && users.iter().all(|&(u, o)| {
                            o.checked_add(delta).is_some_and(|off| i8::try_from(o).is_err() || i8::try_from(off).is_ok())
                                && call_free_region(f, &cfg, &dom, from, loc[u.index()])
                                && (!matches!(f.inst(u), InstData::AtomicLoad { .. }) || (users.len() == 1 && loc[i.index()].0 == loc[u.index()].0))
                        })
                }) {
                    continue;
                }
                candidates.push((base, rep.value, delta));
            }
            if candidates.len() > best.len() {
                best = candidates;
            }
        }
        plans.extend(best);
    }
    if plans.is_empty() {
        return None;
    }
    let mut g = f.clone();
    for (base, representative, delta) in plans {
        for &i in &base.adds {
            let a = f.first_result(i);
            g.map_args(i, |v| if f.resolve(v) == base.value { representative } else { v });
            for &(u, _) in &readers[&a] {
                match &mut g.insts[u.index()] {
                    InstData::Load { offset, .. } | InstData::Store { offset, .. } => *offset += delta,
                    InstData::AtomicLoad { .. } => {
                        if delta == 0 {
                            continue;
                        }
                        // Atomic loads use amode(addr, 0). Leave the address
                        // expression immediately before that operation so
                        // the offset can fold without changing atomic order
                        // or widening the actual memory access.
                        let k = g.make_inst(InstData::Iconst { ty: Type::I64, imm: i64::from(delta) }, &[Type::I64]);
                        let add = g.make_inst(InstData::Binary { op: BinaryOp::Iadd, args: [a, g.first_result(k)] }, &[Type::I64]);
                        g.copy_loc(u, add);
                        let sum = g.first_result(add);
                        let InstData::AtomicLoad { addr, .. } = g.inst_mut(u) else { unreachable!() };
                        *addr = sum;
                        let b = loc[u.index()].0;
                        let insts = &mut g.blocks[b.index()].insts;
                        let at = insts.iter().position(|&i| i == u).expect("laid-out user");
                        insts.splice(at..at, [k, add]);
                    }
                    _ => unreachable!(),
                }
            }
        }
    }
    Some(g)
}

/// Is there a forward (non-backedge) path between the locations? One such
/// path to an existing use suffices for the representative to be live here.
fn forward_reaches(cfg: &forge_ir::analysis::Cfg, dom: &forge_ir::analysis::DomTree, from: Location, to: Location) -> bool {
    if !dom.is_reachable(from.0) || !dom.is_reachable(to.0) {
        return false;
    }
    if from.0 == to.0 {
        return from.1 <= to.1;
    }
    let mut seen = rustc_hash::FxHashSet::default();
    let mut work = vec![from.0];
    while let Some(b) = work.pop() {
        if b == to.0 {
            return true;
        }
        if seen.insert(b) {
            work.extend(cfg.succs(b).iter().copied().filter(|s| dom.rpo_index[s.index()] > dom.rpo_index[b.index()]));
        }
    }
    false
}

/// The new constant must dominate every rewritten add and memory use and no
/// path to it may cross a call, a backedge, or an implicit call-like operation.
/// Only paths actually reaching the use are considered (e.g. a separate
/// slow-path call is immaterial).
fn call_free_region(f: &Function, cfg: &forge_ir::analysis::Cfg, dom: &forge_ir::analysis::DomTree, from: Location, to: Location) -> bool {
    if !dom.is_reachable(to.0) || !dom.dominates(from.0, to.0) {
        return false;
    }
    let barrier = |insts: &[Inst]| {
        insts.iter().any(|&i| {
            let d = f.inst(i);
            d.is_call() || matches!(d, InstData::Invoke { .. } | InstData::TlsAddr { .. } | InstData::MemOp { .. })
        })
    };
    if from.0 == to.0 {
        return from.1 < to.1 && !barrier(&f.block_insts(from.0)[from.1 + 1..to.1]);
    }
    if barrier(&f.block_insts(to.0)[..to.1]) || barrier(&f.block_insts(from.0)[from.1 + 1..]) {
        return false;
    }
    let mut seen = rustc_hash::FxHashSet::default();
    let mut work = vec![to.0];
    while let Some(b) = work.pop() {
        if !seen.insert(b) {
            continue;
        }
        if b != to.0 && barrier(f.block_insts(b)) {
            return false;
        }
        for &p in cfg.preds(b) {
            if !dom.is_reachable(p) || p == from.0 {
                continue;
            }
            if dom.rpo_index[p.index()] >= dom.rpo_index[b.index()] {
                return false;
            }
            work.push(p);
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inst::{AMode, MInst, Sz};
    use crate::lower::{Lower, LowerCtx};

    const TABLES: &str = "func @f(i64, i64) -> i64 export {\nblock0(v0: i64, v1: i64):\n  v2 = iconst.i64 512\n  v3 = iadd v0, v2\n  v4 = nonnull.i64 v3\n  v5 = iadd v1, v4\n  v6 = load.i16 v5\n  v7 = load.i16 v4+2\n  v8 = sext.i64 v6\n  v9 = sext.i64 v7\n  v10 = iadd v8, v9\n  return v10\n}\n";
    const ABSOLUTE: &str = "func @f(i64, i64) -> i64 export {\nblock0(v0: i64, v1: i64):\n  v2 = iconst.i64 70373039144960\n  v3 = iadd v0, v2\n  v4 = load.i64 v3\n  v5 = iconst.i64 70373039144968\n  v6 = iadd v5, v1\n  v7 = load.i64 v6+16\n  store v4, v6+8\n  v8 = iadd v4, v7\n  return v8\n}\n";
    const SHARED_FIELDS: &str = "func @shared_fields(i64, i64) -> i32 export {\nblock0(v0: i64, v1: i64):\n  v2 = iconst.i64 70373039144960\n  v3 = iconst.i64 70373039144964\n  v4 = iadd v0, v3\n  v5 = load.i32 v4\n  brif v5, block2, block1\nblock1:\n  v6 = iadd v2, v0\n  v7 = load.i32 v6\n  brif v7, block2, block6\nblock2:\n  v8 = iconst.i64 70373039144968\n  v9 = iadd v8, v0\n  v10 = atomic_load.i32 acquire v9\n  brif v10, block3, block6\nblock3:\n  v11 = iadd v2, v1\n  v12 = iadd v11, v0\n  v13 = load.i32 v12\n  brif v13, block4, block6\nblock4:\n  v14 = iadd v3, v1\n  v15 = load.i32 v14\n  brif v15, block5, block6\nblock5:\n  v16 = iadd v8, v1\n  v17 = load.i32 v16\n  return v17\nblock6:\n  v18 = iconst.i32 0\n  return v18\n}\n";

    fn rebased(src: &str) -> Option<String> {
        let m = forge_ir::parse::parse_module(src).unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        let g = rebase(f)?;
        forge_ir::verify::verify_function(&g, Some(&m.decls)).unwrap();
        Some(forge_ir::print::function_to_string(&g, Some(&m.decls)))
    }

    fn lower_rebased(src: &str) -> LowerCtx {
        let m = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        let g = rebase(f).unwrap();
        forge_ir::verify::verify_function(&g, Some(&m.decls)).unwrap();
        let mut c = LowerCtx::default();
        Lower { f: &g, decls: &m.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        c
    }

    #[test]
    fn table_and_absolute_rebasing() {
        let t = rebased(TABLES).unwrap();
        for want in ["v5 = iadd v1, v0", "v6 = load.i16 v5+512", "v7 = load.i16 v0+514"] { assert!(t.contains(want), "{t}"); }
        for bad in [
            TABLES.replace("  return v10\n", "  store v4, v1\n  return v10\n"),
            TABLES.replace("  v10 = iadd v8, v9\n", "  v11 = iadd v8, v9\n  v10 = iadd v11, v5\n"),
            ABSOLUTE.replace("  return v8", "  v9 = iadd v8, v6\n  return v9"),
            ABSOLUTE.replace("load.i64 v6+16", "load.i64 v6+2147483647"),
            ABSOLUTE.replace("70373039144968", "70373039149056"),
            format!("decl @barrier() import\n{}", ABSOLUTE.replace("  v5 = iconst", "  call @barrier()\n  v5 = iconst")),
            ABSOLUTE.replace("  v5 = iconst", "  jump block1\nblock1:\n  v5 = iconst"),
            format!("decl @barrier() import\n{}", ABSOLUTE.replace("  v7 = load", "  call @barrier()\n  v7 = load")),
        ] {
            assert_eq!(rebased(&bad), None);
        }
        let t = rebased(ABSOLUTE).unwrap();
        for want in ["v6 = iadd v2, v1", "v7 = load.i64 v6+24", "store v4, v6+16"] { assert!(t.contains(want), "{t}"); }
        let neg = ABSOLUTE.replace("70373039144960", "-70373039144960").replace("70373039144968", "-70373039144952");
        assert!(rebased(&neg).unwrap().contains("v7 = load.i64 v6+24"));

        let c = lower_rebased(&ABSOLUTE.replace("  v3 = iadd v0, v2", "  sh = iconst.i64 3\n  scaled = ishl v0, sh\n  v3 = iadd scaled, v2"));
        assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::MovImm { sz: Sz::Q, value, .. } if *value > u32::MAX as u64)).count(), 1);
        assert!(c.insts.iter().any(|i| matches!(i, MInst::Load { mem: AMode::Index { shift: 3, disp: 0, .. }, .. })));
        assert!(c.insts.iter().any(|i| matches!(i, MInst::Load { mem: AMode::Index { disp: 24, .. }, .. })));
        assert!(c.insts.iter().any(|i| matches!(i, MInst::Store { mem: AMode::Index { disp: 16, .. }, .. })));
    }

    #[test]
    fn shared_fields_rebasing_and_guards() {
        let t = rebased(SHARED_FIELDS).unwrap();
        for want in ["v4 = iadd v0, v2", "v5 = load.i32 v4+4", "v14 = iadd v2, v1", "v15 = load.i32 v14+4",
            "v16 = iadd v2, v1", "v17 = load.i32 v16+8", "v10 = atomic_load.i32 acquire", "iconst.i64 8"] {
            assert!(t.contains(want), "{t}");
        }
        let c = lower_rebased(&SHARED_FIELDS
            .replace("  v4 = iadd v0, v3", "  sh = iconst.i64 3\n  scaled = ishl v0, sh\n  v4 = iadd scaled, v3")
            .replace("v6 = iadd v2, v0", "v6 = iadd v2, scaled")
            .replace("v9 = iadd v8, v0", "v9 = iadd v8, scaled"));
        assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::MovImm { sz: Sz::Q, value, .. } if *value > u32::MAX as u64)).count(), 1);
        assert!(c.insts.iter().any(|i| matches!(i, MInst::Load { mem: AMode::Index { shift: 3, disp: 8, .. }, .. })));

        assert_eq!(rebased(&format!("decl @barrier() import\n{}", SHARED_FIELDS.replace("  v4 = iadd", "  call @barrier()\n  v4 = iadd"))), None);
        let non_addr = rebased(&SHARED_FIELDS.replace("  v15 = load.i32 v14", "  store v3, v0\n  v15 = load.i32 v14")).unwrap();
        for want in ["v4 = iadd v0, v3", "store v3, v0", "v15 = load.i32 v14\n"] { assert!(non_addr.contains(want), "{non_addr}"); }
        let ovf = rebased(&SHARED_FIELDS.replace("v15 = load.i32 v14", "v15 = load.i32 v14+2147483647")).unwrap();
        for want in ["v14 = iadd v3, v1", "v15 = load.i32 v14+2147483647"] { assert!(ovf.contains(want), "{ovf}"); }
    }
}
