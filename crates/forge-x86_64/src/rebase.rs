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
    rebase_absolute(offsets.as_ref().unwrap_or(func)).or(offsets)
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

#[cfg(test)]
mod tests {
    use super::*;

    const TABLES: &str = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 512
  v3 = iadd v0, v2
  v4 = nonnull.i64 v3
  v5 = iadd v1, v4
  v6 = load.i16 v5
  v7 = load.i16 v4+2
  v8 = sext.i64 v6
  v9 = sext.i64 v7
  v10 = iadd v8, v9
  return v10
}
"#;

    fn rebased(src: &str) -> Option<String> {
        let m = forge_ir::parse::parse_module(src).unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        let g = rebase(f)?;
        forge_ir::verify::verify_function(&g, Some(&m.decls)).unwrap();
        Some(forge_ir::print::function_to_string(&g, Some(&m.decls)))
    }

    /// Both reads go through `p` with the offset in the access: `t` has no
    /// use left.
    #[test]
    fn table_reads_take_the_offset_in_their_displacement() {
        let t = rebased(TABLES).expect("rebased");
        assert!(t.contains("v5 = iadd v1, v0"), "{t}");
        assert!(t.contains("v6 = load.i16 v5+512"), "{t}");
        assert!(t.contains("v7 = load.i16 v0+514"), "{t}");
    }

    /// `t` is needed as a value anyway (stored, or added to something that
    /// is not only an address): nothing changes.
    #[test]
    fn a_base_with_other_uses_stays() {
        let stored = TABLES.replace("  return v10\n", "  store v4, v1\n  return v10\n");
        assert_eq!(rebased(&stored), None);
        let returned = TABLES.replace("  v10 = iadd v8, v9\n", "  v11 = iadd v8, v9\n  v10 = iadd v11, v5\n");
        assert_eq!(rebased(&returned), None);
    }
    const ABSOLUTE: &str = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 70373039144960
  v3 = iadd v0, v2
  v4 = load.i64 v3
  v5 = iconst.i64 70373039144968
  v6 = iadd v5, v1
  v7 = load.i64 v6+16
  store v4, v6+8
  v8 = iadd v4, v7
  return v8
}
"#;

    #[test]
    fn adjacent_absolute_bases_share_existing_constant() {
        let t = rebased(ABSOLUTE).expect("rebased");
        assert!(t.contains("v6 = iadd v2, v1"), "{t}");
        assert!(t.contains("v7 = load.i64 v6+24"), "{t}");
        assert!(t.contains("store v4, v6+16"), "{t}");
    }

    #[test]
    fn adjacent_absolute_bases_lower_to_one_shared_movabs() {
        use crate::inst::{AMode, MInst, Sz};
        use crate::lower::{Lower, LowerCtx};
        let src = ABSOLUTE.replace("  v3 = iadd v0, v2", "  sh = iconst.i64 3\n  scaled = ishl v0, sh\n  v3 = iadd scaled, v2");
        let m = forge_ir::parse::parse_module(&src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        let g = rebase(f).unwrap();
        let mut c = LowerCtx::default();
        Lower { f: &g, decls: &m.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::MovImm { sz: Sz::Q, value, .. } if *value > u32::MAX as u64)).count(), 1, "{:?}", c.insts);
        assert!(c.insts.iter().any(|i| matches!(i, MInst::Load { mem: AMode::Index { shift: 3, disp: 0, .. }, .. })), "{:?}", c.insts);
        assert!(c.insts.iter().any(|i| matches!(i, MInst::Load { mem: AMode::Index { disp: 24, .. }, .. })), "{:?}", c.insts);
        assert!(c.insts.iter().any(|i| matches!(i, MInst::Store { mem: AMode::Index { disp: 16, .. }, .. })), "{:?}", c.insts);
    }

    #[test]
    fn absolute_base_with_non_address_use_is_unchanged() {
        let s = ABSOLUTE.replace("  return v8", "  v9 = iadd v8, v6\n  return v9");
        assert_eq!(rebased(&s), None);
    }

    #[test]
    fn absolute_displacement_overflow_is_unchanged() {
        let s = ABSOLUTE.replace("load.i64 v6+16", "load.i64 v6+2147483647");
        assert_eq!(rebased(&s), None);
    }

    #[test]
    fn adjacent_absolute_bases_share_negative_constants() {
        let src = ABSOLUTE.replace("70373039144960", "-70373039144960")
            .replace("70373039144968", "-70373039144952");
        let t = rebased(&src).expect("rebased");
        assert!(t.contains("v7 = load.i64 v6+24"), "{t}");
    }

    #[test]
    fn absolute_bases_do_not_extend_register_liveness_across_calls_or_blocks() {
        let call = format!("decl @barrier() import\n{}", ABSOLUTE.replace("  v5 = iconst", "  call @barrier()\n  v5 = iconst"));
        assert_eq!(rebased(&call), None);
        let jump = ABSOLUTE.replace("  v5 = iconst", "  jump block1\nblock1:\n  v5 = iconst");
        assert_eq!(rebased(&jump), None);
        let across = format!("decl @barrier() import\n{}", ABSOLUTE.replace("  v7 = load", "  call @barrier()\n  v7 = load"));
        assert_eq!(rebased(&across), None);
    }

    #[test]
    fn absolute_bases_in_different_pages_are_unchanged() {
        let s = ABSOLUTE.replace("70373039144968", "70373039149056");
        assert_eq!(rebased(&s), None);
    }

}
