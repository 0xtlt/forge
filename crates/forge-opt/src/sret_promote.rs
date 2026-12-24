//! Return small `sret` results in registers on `wasm32` (multi-value).
//!
//! For non-address-taken local functions whose `sret` pointer is only accessed
//! at constant offsets (grouped into at most [`MAX_FIELDS`] scalar fields
//! covering [`MAX_BYTES`]), the callee is rewritten to write a private stack
//! slot and return the fields directly (`forge-wasm` returns them on the
//! operand stack via `abi::multivalue_returns`). Each call stores the returned
//! fields back to the original destination; subsequent SROA eliminates both
//! slots. Unwritten variant bytes are undef in Rust, so returning whatever the
//! private slot holds there is sound.
use forge_ir::analysis::{Cfg, DomTree};
use forge_ir::*;
use smallvec::SmallVec;

/// Most fields a promoted result may have.
pub const MAX_FIELDS: usize = 4;
/// Most bytes the fields may cover.
pub const MAX_BYTES: u32 = 16;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Field {
    off: i32,
    ty: Type,
    flags: MemFlags,
}

struct Plan {
    fields: SmallVec<[Field; MAX_FIELDS]>,
    /// Bytes from offset 0 to the end of the last field.
    extent: u32,
    align: u32,
}

fn scalar(ty: Type) -> bool {
    matches!(ty, Type::I8 | Type::I16 | Type::I32 | Type::I64 | Type::F32 | Type::F64)
}

/// An access through the `sret` pointer: offset, type, flags, is a store,
/// instruction.
type Access = (u32, Type, MemFlags, bool, Inst);
/// Overlapping accesses: first byte, end, the accesses.
type Group = (u32, u32, SmallVec<[Access; 4]>);

/// Plans scalar fields for `sret` param `p` when every use is a constant-offset
/// non-volatile load/store and every load is dominated by stores covering its
/// bytes. Overlapping accesses merge into one field of their common type or the
/// exact integer width covering their byte span (1, 2, 4, or 8 bytes; never
/// rounded up across holes).
fn plan_callee(f: &Function, p: Value) -> Result<Plan, &'static str> {
    let mut accesses: SmallVec<[Access; 16]> = SmallVec::new();
    let mut dom: Option<(DomTree, Vec<(Block, u32)>)> = None;
    for (_, i) in f.layout_insts() {
        let mut uses_p = false;
        f.for_each_arg(i, |v| uses_p |= f.resolve(v) == p);
        if !uses_p {
            continue;
        }
        let (offset, ty, flags, store) = match *f.inst(i) {
            InstData::Store { flags, value, addr, offset } => {
                if f.resolve(value) == p || f.resolve(addr) != p {
                    return Err("stored");
                }
                (offset, f.value_type(value), flags, true)
            }
            InstData::Load { ty, flags, addr, offset } => {
                debug_assert_eq!(f.resolve(addr), p);
                (offset, ty, flags, false)
            }
            InstData::Call { .. } => return Err("passed to a call"),
            InstData::MemOp { .. } => return Err("memory operation"),
            _ => return Err("other use"),
        };
        if flags.contains(MemFlags::VOLATILE) {
            return Err("volatile");
        }
        if !scalar(ty) || !(0..=64).contains(&offset) {
            return Err("vector or far field");
        }
        accesses.push((offset as u32, ty, flags, store, i));
    }
    accesses.sort_by_key(|a| (a.0, std::cmp::Reverse(a.1.bytes())));
    // Group overlapping accesses.
    let mut groups: SmallVec<[Group; MAX_FIELDS]> = SmallVec::new();
    for &a in &accesses {
        let end = a.0 + a.1.bytes();
        match groups.last_mut() {
            Some(g) if a.0 < g.1 => {
                g.1 = g.1.max(end);
                g.2.push(a);
            }
            _ => {
                if groups.len() == MAX_FIELDS {
                    return Err("too many fields");
                }
                groups.push((a.0, end, SmallVec::from_slice(&[a])));
            }
        }
    }
    let mut fields: SmallVec<[Field; MAX_FIELDS]> = SmallVec::new();
    for k in 0..groups.len() {
        let (start, end, ref acc) = groups[k];
        if !acc.iter().any(|a| a.3) {
            // Only loads: bytes the callee never writes.
            return Err("load of no field");
        }
        let first = acc[0].1;
        let uniform = acc.iter().all(|a| a.0 == start && a.1.bytes() == end - start);
        let ty = if uniform && acc.iter().all(|a| a.1 == first) {
            first
        } else {
            // Must match exact byte span: rounding up would store unwritten
            // interior hole bytes into the caller's `sret` memory.
            let size = end - start;
            if !size.is_power_of_two() {
                return Err("overlapping fields of no integer width");
            }
            let next = groups.get(k + 1).map_or(u32::MAX, |g| g.0);
            if size > 8 || start + size > next {
                return Err("overlapping fields");
            }
            Type::int(size * 8).ok_or("overlapping fields")?
        };
        // A load may only read bytes a store wrote before it: the private
        // slot starts empty while the caller's `sret` memory may not be.
        if acc.iter().any(|a| !a.3) {
            let (dt, at) = dom.get_or_insert_with(|| {
                let dt = DomTree::compute(f, &Cfg::compute(f));
                let mut at = vec![(Block::INVALID, 0u32); f.insts.len()];
                for &b in &f.layout {
                    for (k, &i) in f.blocks[b.index()].insts.iter().enumerate() {
                        at[i.index()] = (b, k as u32);
                    }
                }
                (dt, at)
            });
            for l in acc.iter().filter(|a| !a.3) {
                let (lb, lp) = at[l.4.index()];
                for byte in l.0..l.0 + l.1.bytes() {
                    let covered = acc.iter().filter(|s| s.3).any(|s| {
                        let (sb, sp) = at[s.4.index()];
                        s.0 <= byte
                            && byte < s.0 + s.1.bytes()
                            && if sb == lb { sp < lp } else { dt.dominates(sb, lb) }
                    });
                    if !covered {
                        return Err("load before store");
                    }
                }
            }
        }
        // What the caller's stores may assume: what every store promised
        // for an access of exactly this field.
        let mut flags = MemFlags(u8::MAX);
        for a in acc.iter().filter(|a| a.3) {
            flags = MemFlags(flags.0 & a.2.0);
            if a.0 != start || a.1.bytes() != ty.bytes() {
                flags = flags.without(MemFlags::ALIGNED).without(MemFlags::ALIGN16);
            }
        }
        let flags = flags.without(MemFlags::READONLY).without(MemFlags::SCOPED).without(MemFlags::BOOL);
        fields.push(Field { off: start as i32, ty, flags });
    }
    let extent = fields.last().map_or(0, |x| x.off as u32 + x.ty.bytes());
    // A field widened past the last byte the callee touches could reach
    // past the result, into whatever the caller keeps after it.
    if groups.last().is_some_and(|g| g.1 < extent) {
        return Err("widened past the end");
    }
    let align = fields.iter().map(|x| x.ty.bytes()).max().unwrap_or(1);
    let covered: u32 = fields.iter().map(|x| x.ty.bytes()).sum();
    if covered > MAX_BYTES {
        return Err("too many bytes");
    }
    Ok(Plan { fields, extent, align })
}

/// Where a call passes the `sret` pointer: a stack slot of the caller big
/// enough for the fields, or the caller's own `sret` parameter.
fn dest_ok(f: &Function, ptr: Value, extent: u32) -> bool {
    let ptr = f.resolve(ptr);
    match f.value_def(ptr) {
        ValueDef::Result(i, _) => match *f.inst(i) {
            InstData::StackAddr { slot, offset } => {
                offset >= 0 && (offset as u64 + extent as u64) <= f.slots[slot.index()].size as u64
            }
            _ => false,
        },
        ValueDef::Param(b, n) => {
            Some(b) == f.entry_block()
                && f.sig.params.get(n as usize).is_some_and(|a| a.purpose == ArgPurpose::StructReturn)
        }
        ValueDef::Alias(_) => false,
    }
}

fn is_stack_addr(f: &Function, ptr: Value) -> Option<(StackSlot, i32)> {
    match *f.value_inst_data(f.resolve(ptr))? {
        InstData::StackAddr { slot, offset } => Some((slot, offset)),
        _ => None,
    }
}

/// Per-slot predicate: only accessed via non-volatile loads/stores or as a
/// promoted call destination (so SROA can eliminate the slot afterwards).
fn scalarizable_slots(f: &Function, plans: &[Option<Plan>]) -> Vec<bool> {
    let mut ok = vec![true; f.slots.len()];
    let mut slot_of: rustc_hash::FxHashMap<Value, StackSlot> = rustc_hash::FxHashMap::default();
    for (_, i) in f.layout_insts() {
        if let InstData::StackAddr { slot, .. } = *f.inst(i) {
            slot_of.insert(f.first_result(i), slot);
        }
    }
    if slot_of.is_empty() {
        return ok;
    }
    let escape = |v: Value, ok: &mut Vec<bool>| {
        if let Some(&s) = slot_of.get(&f.resolve(v)) {
            ok[s.index()] = false;
        }
    };
    for (_, i) in f.layout_insts() {
        match *f.inst(i) {
            InstData::Load { flags, .. } if !flags.contains(MemFlags::VOLATILE) => {}
            InstData::Store { flags, value, .. } if !flags.contains(MemFlags::VOLATILE) => escape(value, &mut ok),
            InstData::Call { callee, args } if plans[callee.index()].is_some() => {
                for &v in &f.list(args)[1..] {
                    escape(v, &mut ok);
                }
            }
            _ => f.for_each_arg(i, |v| escape(v, &mut ok)),
        }
    }
    ok
}

/// Promotes qualifying `sret` functions to multi-value returns; returns touched `FuncId`s.
pub fn run(m: &mut Module) -> Vec<FuncId> {
    if !m.decls.ptr_32 {
        return Vec::new();
    }
    let nf = m.decls.funcs.len();
    let personality = m.decls.personality;
    // Candidates: local, defined, first parameter `sret`, nothing returned.
    let mut plans: Vec<Option<Plan>> = (0..nf).map(|_| None).collect();
    let mut any = false;
    for i in 0..nf {
        let d = &m.decls.funcs[i];
        let Some(f) = m.bodies.get(i).and_then(|b| b.as_ref()) else { continue };
        if d.linkage != Linkage::Local
            || d.wasm_import.is_some()
            || d.sig.variadic_from.is_some()
            || !d.sig.returns.is_empty()
            || d.noreturn
            || personality == Some(FuncId::new(i))
            || d.sig.params.first().is_none_or(|a| a.purpose != ArgPurpose::StructReturn)
            || f.sig != d.sig
        {
            continue;
        }
        let Some(entry) = f.entry_block() else { continue };
        let Some(&p) = f.block_params(entry).first() else { continue };
        // The parameter must not travel to another block.
        let mut passed = false;
        for (_, i) in f.layout_insts() {
            f.for_each_dest(i, |bc| passed |= f.list(bc.args).iter().any(|&v| f.resolve(v) == p));
        }
        if passed {
            continue;
        }
        if let Ok(plan) = plan_callee(f, p) {
            plans[i] = Some(plan);
            any = true;
        }
    }
    if !any {
        return Vec::new();
    }
    // Every reference must be a direct, non-invoking call with a suitable
    // destination: no address taken, in code or in data.
    for d in &m.decls.datas {
        for r in &d.relocs {
            if let Symbol::Func(g) = r.target {
                plans[g.index()] = None;
            }
        }
    }
    for f in m.bodies.iter().flatten() {
        for &b in &f.layout {
            let insts = f.block_insts(b);
            let invoking = insts.last().is_some_and(|&t| matches!(f.inst(t), InstData::Invoke { .. }));
            for (k, &i) in insts.iter().enumerate() {
                match *f.inst(i) {
                    InstData::SymbolAddr { sym: Symbol::Func(g), .. } => plans[g.index()] = None,
                    InstData::Call { callee, args } => {
                        let Some(extent) = plans[callee.index()].as_ref().map(|p| p.extent) else { continue };
                        let args = f.list(args);
                        let bad = (invoking && k + 2 == insts.len())
                            || args.is_empty()
                            || !dest_ok(f, args[0], extent)
                            || args[1..].iter().any(|&v| f.resolve(v) == f.resolve(args[0]));
                        if bad {
                            plans[callee.index()] = None;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    // Profit: a call whose destination slot SROA removes afterwards loses
    // its stores and loads (and the slot); keep callees where at least half
    // of calls gain, until no slot changes its verdict.
    loop {
        let mut good = vec![0u32; nf];
        let mut bad = vec![0u32; nf];
        for f in m.bodies.iter().flatten() {
            let scalar_slots = scalarizable_slots(f, &plans);
            for (_, i) in f.layout_insts() {
                let InstData::Call { callee, args } = *f.inst(i) else { continue };
                if plans[callee.index()].is_none() {
                    continue;
                }
                let dest = f.list(args)[0];
                if is_stack_addr(f, dest).is_some_and(|(slot, _)| scalar_slots[slot.index()]) {
                    good[callee.index()] += 1;
                } else {
                    bad[callee.index()] += 1;
                }
            }
        }
        let mut changed = false;
        for i in 0..nf {
            let keep = good[i] > 0 && bad[i] <= good[i];
            if plans[i].is_some() && !keep {
                plans[i] = None;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut touched = vec![false; nf];
    for (i, plan) in plans.iter().enumerate() {
        let Some(plan) = plan else { continue };
        let f = m.bodies[i].as_mut().unwrap();
        rewrite_callee(f, plan);
        m.decls.funcs[i].sig = f.sig.clone();
        touched[i] = true;
    }
    for (ci, body) in m.bodies.iter_mut().enumerate() {
        let Some(f) = body else { continue };
        if rewrite_calls(f, &plans) {
            touched[ci] = true;
        }
    }
    (0..nf).filter(|&i| touched[i]).map(FuncId::new).collect()
}

fn rewrite_callee(f: &mut Function, plan: &Plan) {
    if f.has_aliases() {
        f.resolve_all_aliases();
    }
    let entry = f.entry_block().unwrap();
    let p = f.block_params(entry)[0];
    let slot = f.create_stack_slot(plan.extent.max(1), plan.align);
    let addr = f.make_inst(InstData::StackAddr { slot, offset: 0 }, &[f.ptr_ty()]);
    f.blocks[entry.index()].insts.insert(0, addr);
    let a = f.first_result(addr);
    let layout = f.layout.clone();
    for &b in &layout {
        for k in 0..f.blocks[b.index()].insts.len() {
            let i = f.blocks[b.index()].insts[k];
            if i == addr {
                continue;
            }
            f.map_args(i, |v| if v == p { a } else { v });
            let ty = match *f.inst(i) {
                InstData::Store { value, .. } => Some(f.value_type(value)),
                InstData::Load { ty, .. } => Some(ty),
                _ => None,
            };
            if let (Some(ty), InstData::Store { flags, offset, .. } | InstData::Load { flags, offset, .. }) = (ty, f.inst_mut(i)) {
                // The slot is aligned for every field: an access at a
                // multiple of its size is aligned.
                let aligned = (*offset as u32).is_multiple_of(ty.bytes());
                let base = flags.without(MemFlags::READONLY).without(MemFlags::SCOPED).without(MemFlags::ALIGNED).without(MemFlags::ALIGN16);
                let base = base.with(MemFlags::NOTRAP).with(MemFlags::STACK);
                *flags = if aligned { base.with(MemFlags::ALIGNED) } else { base };
            }
        }
    }
    let mut keep = vec![true; f.block_params(entry).len()];
    keep[0] = false;
    f.retain_block_params(entry, &keep);
    // Per-parameter facts move down by one.
    f.ro_args.retain(|&(n, _)| n != 0);
    f.ro_args.iter_mut().for_each(|(n, _)| *n -= 1);
    f.noalias_args.retain(|&n| n != 0);
    f.noalias_args.iter_mut().for_each(|n| *n -= 1);
    f.deref_args.retain(|&(n, _)| n != 0);
    f.deref_args.iter_mut().for_each(|(n, _)| *n -= 1);
    // Every return hands back what the fields hold.
    for &b in &layout {
        let Some(t) = f.terminator(b) else { continue };
        if !matches!(f.inst(t), InstData::Return { .. }) {
            continue;
        }
        let mut vals: SmallVec<[Value; MAX_FIELDS]> = SmallVec::new();
        let mut loads: SmallVec<[Inst; MAX_FIELDS]> = SmallVec::new();
        for x in &plan.fields {
            let mut flags = MemFlags::NOTRAP.with(MemFlags::STACK);
            if (x.off as u32).is_multiple_of(x.ty.bytes()) {
                flags = flags.with(MemFlags::ALIGNED);
            }
            let l = f.make_inst(InstData::Load { ty: x.ty, flags, addr: a, offset: x.off }, &[x.ty]);
            f.copy_loc(t, l);
            vals.push(f.first_result(l));
            loads.push(l);
        }
        let args = f.make_list(&vals);
        *f.inst_mut(t) = InstData::Return { args };
        let insts = &mut f.blocks[b.index()].insts;
        let at = insts.len() - 1;
        insts.splice(at..at, loads);
    }
    f.sig.params.remove(0);
    // Narrow fields come back zero-extended, as rustc's own `u8`/`bool`
    // results do: the return extends what is not already (a load, a
    // compare), and the callers' tests of a tag skip their masks.
    f.sig.returns = plan
        .fields
        .iter()
        .map(|x| match x.ty {
            Type::I8 | Type::I16 => AbiParam::ext(x.ty, ArgExt::Zext),
            ty => AbiParam::new(ty),
        })
        .collect();
}

fn rewrite_calls(f: &mut Function, plans: &[Option<Plan>]) -> bool {
    let mut changed = false;
    let layout = f.layout.clone();
    for &b in &layout {
        let mut k = 0;
        while k < f.blocks[b.index()].insts.len() {
            let i = f.blocks[b.index()].insts[k];
            let InstData::Call { callee, args } = *f.inst(i) else {
                k += 1;
                continue;
            };
            let Some(plan) = &plans[callee.index()] else {
                k += 1;
                continue;
            };
            let all: SmallVec<[Value; 8]> = f.list(args).iter().copied().collect();
            let dest = f.resolve(all[0]);
            let new_args = f.make_list(&all[1..]);
            let tys: SmallVec<[Type; MAX_FIELDS]> = plan.fields.iter().map(|x| x.ty).collect();
            let call = f.make_inst(InstData::Call { callee, args: new_args }, &tys);
            f.copy_loc(i, call);
            let on_stack = is_stack_addr(f, dest);
            let mut seq: SmallVec<[Inst; 8]> = SmallVec::new();
            seq.push(call);
            for (n, x) in plan.fields.iter().enumerate() {
                let v = f.result(call, n);
                let mut flags = x.flags.without(MemFlags::STACK);
                if let Some((slot, base)) = on_stack {
                    flags = flags.with(MemFlags::NOTRAP).with(MemFlags::STACK);
                    let align = f.slots[slot.index()].align;
                    let size = x.ty.bytes();
                    let at = (base as i64 + x.off as i64) as u64;
                    flags = flags.without(MemFlags::ALIGN16);
                    flags = if align >= size && at.is_multiple_of(size as u64) { flags.with(MemFlags::ALIGNED) } else { flags.without(MemFlags::ALIGNED) };
                }
                let st = f.make_inst(InstData::Store { flags, value: v, addr: dest, offset: x.off }, &[]);
                f.copy_loc(i, st);
                seq.push(st);
            }
            let n = seq.len();
            f.blocks[b.index()].insts.splice(k..k + 1, seq);
            k += n;
            changed = true;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{body, opt, parse, text};
    use forge_interp::{Val, check_refines, run_outcome};

    /// `Result<(u32, u32), u8>`: tag at 0, error byte at 1, pair at 4/8.
    const PARSE: &str = r#"
ptr32
func @parse(i32 sret, i32) local noinline {
block0(v0: i32, v1: i32):
  v2 = iconst.i32 10
  v3 = icmp ult v1, v2
  brif v3, block1, block2
block1:
  v4 = iconst.i8 1
  store notrap aligned v4, v0
  v5 = trunc.i8 v1
  store notrap v5, v0+1
  return
block2:
  v6 = iconst.i8 0
  store notrap aligned v6, v0
  v7 = iconst.i32 3
  v8 = imul v1, v7
  store notrap aligned v8, v0+4
  v9 = iadd v1, v7
  store notrap aligned v9, v0+8
  return
}
"#;

    const MAIN: &str = r#"
func @main(i32) -> i32 export {
  ss0 = slot 12 align 4
block0(v0: i32):
  v1 = stack_addr ss0
  call @parse(v1, v0)
  v2 = load.i8 notrap stack v1
  brif v2, block1, block2
block1:
  v3 = load.i8 notrap stack v1+1
  v4 = uext.i32 v3
  return v4
block2:
  v5 = load.i32 notrap stack v1+4
  v6 = load.i32 notrap stack v1+8
  v7 = iadd v5, v6
  return v7
}
"#;

    fn check_main(orig: &Module, after: &Module, inputs: &[i32]) {
        let f1 = orig.decls.func_by_name("main").unwrap();
        let f2 = after.decls.func_by_name("main").unwrap();
        for &x in inputs {
            let a = run_outcome(orig, f1, &[Val::i32(x)], 100_000);
            // Non-vacuity check: original must not trap as UB.
            assert!(a.result.is_ok(), "main({x}) traps before promotion: {:?}", a.result);
            let b = run_outcome(after, f2, &[Val::i32(x)], 100_000);
            check_refines(&a, &b).unwrap_or_else(|e| panic!("main({x}): {e}\n{after}"));
        }
    }

    fn promote(src: &str, inputs: &[i32]) -> (Module, Vec<FuncId>) {
        let orig = parse(src);
        let mut m = orig.clone();
        let touched = run(&mut m);
        for &id in &touched {
            let f = m.bodies[id.index()].as_mut().unwrap();
            crate::run_passes(crate::SRET_CLEANUP, f, &crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None });
        }
        forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{m}"));
        check_main(&orig, &m, inputs);
        (m, touched)
    }

    #[test]
    fn overlapping_fields_are_not_widened_over_a_hole() {
        let plan = |b: u32| {
            let src = format!(
                "ptr32\nfunc @f(i32 sret, i32) local noinline {{\nblock0(v0: i32, v1: i32):\n  v2 = trunc.i16 v1\n  store notrap v1, v0+4\n  brif v1, block1, block2\nblock1:\n  store notrap v2, v0\n  return\nblock2:\n  store notrap v2, v0+{b}\n  return\n}}\n"
            );
            let m = parse(&src);
            let f = body(&m, "f");
            plan_callee(f, f.block_params(f.entry_block().unwrap())[0]).map(|p| p.fields.iter().map(|x| (x.off, x.ty)).collect::<Vec<_>>())
        };
        assert!(plan(1).is_err());
        assert_eq!(plan(2).unwrap(), vec![(0, Type::I16), (2, Type::I16), (4, Type::I32)]);
    }

    #[test]
    fn result_pair_and_whole_pipeline_promote() {
        let src = format!("{PARSE}{MAIN}");
        let (m, touched) = promote(&src, &[0, 3, 9, 10, 11, 1000]);
        assert_eq!(touched.len(), 2);
        let callee = text(&m, "parse");
        assert!(callee.starts_with("func @parse(i32) -> i8 zext, i8 zext, i32, i32"), "{callee}");
        assert!(!callee.contains("slot") && !callee.contains("store") && !callee.contains("load"), "{callee}");
        let caller = text(&m, "main");
        assert!(caller.contains("call @parse(v0)"), "{caller}");
        assert!(!caller.contains("slot") && !caller.contains("store") && !caller.contains("load"), "{caller}");
        let pid = m.decls.func_by_name("parse").unwrap();
        assert_eq!(m.decls.funcs[pid.index()].sig, m.body(pid).unwrap().sig);

        let orig = parse(&src);
        let piped = opt(&src, crate::OptLevel::O2);
        check_main(&orig, &piped, &[0, 5, 9, 10, 12, 4000]);
        assert!(text(&piped, "parse").starts_with("func @parse(i32) -> i8 zext, i8 zext, i32, i32"));
        let main_ir = text(&piped, "main");
        assert!(!main_ir.contains("slot") && !main_ir.contains("load"), "{main_ir}");
    }

    #[test]
    fn pass_through_sret_is_stored_through() {
        let src = format!(
            "{PARSE}\
             func @wrap(i32 sret, i32) export {{\nblock0(v0: i32, v1: i32):\n  v2 = iconst.i32 1\n  v3 = iadd v1, v2\n  call @parse(v0, v3)\n  return\n}}\n\
             func @main(i32) -> i32 export {{\n  ss0 = slot 12 align 4\n  ss1 = slot 12 align 4\n\
             block0(v0: i32):\n  v1 = stack_addr ss0\n  call @wrap(v1, v0)\n  v2 = load.i8 notrap stack v1\n\
               v10 = stack_addr ss1\n  call @parse(v10, v0)\n  v11 = load.i32 notrap stack v10+4\n  brif v2, block1, block2\n\
             block1:\n  v3 = load.i8 notrap stack v1+1\n  v4 = uext.i32 v3\n  v12 = iadd v4, v11\n  return v12\n\
             block2:\n  v5 = load.i32 notrap stack v1+4\n  v6 = load.i32 notrap stack v1+8\n  v7 = iadd v5, v6\n  return v7\n}}\n"
        );
        let (m, _) = promote(&src, &[0, 8, 9, 10, 77]);
        let wrap = text(&m, "wrap");
        assert!(wrap.starts_with("func @wrap(i32 sret, i32)") && wrap.contains("call @parse(v") && wrap.contains("store"), "{wrap}");
    }

    #[test]
    fn variants_share_a_field() {
        let src = r#"
ptr32
func @pick(i32 sret, i32) local noinline {
block0(v0: i32, v1: i32):
  v2 = iconst.i32 100
  v3 = icmp ult v1, v2
  brif v3, block1, block2
block1:
  v4 = iconst.i8 1
  store notrap v4, v0
  v5 = trunc.i8 v1
  store notrap v5, v0+1
  v6 = uext.i64 v1
  store notrap aligned v6, v0+8
  return
block2:
  v7 = iconst.i32 512
  store notrap aligned v7, v0
  v8 = utof.f64 v1
  store notrap aligned v8, v0+8
  return
}
func @main(i32) -> i32 export {
  ss0 = slot 16 align 8
block0(v0: i32):
  v1 = stack_addr ss0
  call @pick(v1, v0)
  v2 = load.i8 notrap stack v1
  brif v2, block1, block2
block1:
  v3 = load.i8 notrap stack v1+1
  v4 = uext.i32 v3
  v5 = load.i64 notrap stack v1+8
  v6 = trunc.i32 v5
  v7 = iadd v4, v6
  return v7
block2:
  v8 = load.i16 notrap stack v1
  v9 = uext.i32 v8
  v10 = load.f64 notrap stack v1+8
  v11 = ftou_sat.i32 v10
  v12 = iadd v9, v11
  return v12
}
"#;
        let (m, touched) = promote(src, &[0, 7, 99, 100, 255, 256, 70000]);
        assert_eq!(touched.len(), 2);
        assert!(text(&m, "pick").starts_with("func @pick(i32) -> i32, i64"));
        assert!(!text(&m, "main").contains("slot"));
    }

    #[test]
    fn rejected_cases_and_store_before_load() {
        let slot_escapes = format!("{PARSE}decl @look(i32) import\nfunc @main(i32) -> i32 export {{\n  ss0 = slot 12 align 4\nblock0(v0: i32):\n  v1 = stack_addr ss0\n  call @parse(v1, v0)\n  call @look(v1)\n  v2 = load.i32 notrap stack v1+4\n  return v2\n}}\n");
        let addr_taken = format!("{PARSE}func @main(i32) -> i32 export {{\n  ss0 = slot 12 align 4\nblock0(v0: i32):\n  v1 = stack_addr ss0\n  call @parse(v1, v0)\n  v2 = symbol_addr @parse\n  v3 = load.i32 notrap stack v1+4\n  v4 = iadd v3, v2\n  return v4\n}}\n");
        let heap_dest = format!("{PARSE}func @main(i32) -> i32 export {{\nblock0(v0: i32):\n  call @parse(v0, v0)\n  return v0\n}}\n");
        let sret_escapes = "ptr32\ndecl @sink(i32) import\nfunc @put(i32 sret, i32) local noinline {\nblock0(v0: i32, v1: i32):\n  store notrap aligned v1, v0\n  call @sink(v0)\n  return\n}\nfunc @main(i32) -> i32 export {\n  ss0 = slot 4 align 4\nblock0(v0: i32):\n  v1 = stack_addr ss0\n  call @put(v1, v0)\n  v2 = load.i32 notrap stack v1\n  return v2\n}\n";
        let wide_overlap = "ptr32\nfunc @put(i32 sret, i64) local noinline {\nblock0(v0: i32, v1: i64):\n  store notrap aligned v1, v0\n  store notrap v1, v0+4\n  return\n}\nfunc @main(i32) -> i32 export {\n  ss0 = slot 12 align 8\nblock0(v0: i32):\n  v1 = stack_addr ss0\n  v3 = uext.i64 v0\n  call @put(v1, v3)\n  v2 = load.i32 notrap stack v1\n  return v2\n}\n";
        let too_large = "ptr32\nfunc @put(i32 sret, i64) local noinline {\nblock0(v0: i32, v1: i64):\n  store notrap aligned v1, v0\n  store notrap aligned v1, v0+8\n  store notrap aligned v1, v0+16\n  return\n}\nfunc @main(i32) -> i32 export {\n  ss0 = slot 24 align 8\nblock0(v0: i32):\n  v1 = stack_addr ss0\n  v2 = uext.i64 v0\n  call @put(v1, v2)\n  v3 = load.i32 notrap stack v1\n  return v3\n}\n";
        let ptr64 = "func @put(i64 sret, i32) local noinline {\nblock0(v0: i64, v1: i32):\n  store notrap aligned v1, v0\n  return\n}\nfunc @main(i32) -> i32 export {\n  ss0 = slot 4 align 4\nblock0(v0: i32):\n  v1 = stack_addr ss0\n  call @put(v1, v0)\n  v2 = load.i32 notrap stack v1\n  return v2\n}\n";
        let read_first = "ptr32\nfunc @rw(i32 sret, i32) local noinline {\nblock0(v0: i32, v1: i32):\n  v2 = load.i32 notrap v0\n  v3 = iadd v2, v1\n  store notrap v3, v0\n  return\n}\nfunc @main(i32) -> i32 export {\n  ss0 = slot 4 align 4\nblock0(v0: i32):\n  p = stack_addr ss0\n  init = iconst.i32 100\n  store notrap init, p\n  call @rw(p, v0)\n  r = load.i32 notrap stack p\n  return r\n}\n";

        for (label, src) in [
            ("caller slot escapes", slot_escapes.as_str()),
            ("address taken", addr_taken.as_str()),
            ("non-stack destination", heap_dest.as_str()),
            ("sret escapes in callee", sret_escapes),
            ("overlap > 8 bytes", wide_overlap),
            ("exceeds MAX_BYTES", too_large),
            ("non-wasm32 ptr64", ptr64),
            ("load before store", read_first),
        ] {
            let mut m = parse(src);
            assert!(run(&mut m).is_empty(), "{label} must not promote");
        }

        // Same accesses with a dominating store before the load promote cleanly.
        let write_first = read_first.replace("  v2 = load.i32 notrap v0\n", "  store notrap v1, v0\n  v2 = load.i32 notrap v0\n");
        let mut m = parse(&write_first);
        assert!(!run(&mut m).is_empty(), "field written before load should promote");
        forge_ir::verify::verify_module(&m).unwrap();
    }
}
