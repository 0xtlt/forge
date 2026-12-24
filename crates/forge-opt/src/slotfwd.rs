//! Constant forwarding for stack-slot loads with a single dominating store,
//! plus read-only constant-copy elimination ([`const_copies`]).
//!
//! When every use of a stack slot's address only reads (loads, `memcmp`/`bcmp`,
//! `memcpy` source) or writes at a constant offset, any load whose bytes come
//! from one dominating constant store folds to that constant (and unwritten
//! bytes fold to zero).

use forge_ir::*;

use crate::PassCtx;
use crate::util::*;

struct Access {
    /// Result of the load or value written by the store.
    value: Value,
    block: Block,
    pos: u32,
    size: u16,
    offset: i64,
}

#[derive(Default)]
struct Slot {
    bad: bool,
    stores: smallvec::SmallVec<[Access; 2]>,
    loads: smallvec::SmallVec<[Access; 2]>,
}

fn is_mem_read_call(decls: &ModuleDecls, callee: FuncId) -> bool {
    let d = decls.func(callee);
    d.linkage == Linkage::Import && matches!(d.name.as_str(), "memcmp" | "bcmp")
}

#[derive(Default)]
struct SlotFwdScratch {
    der_index: Vec<u32>,
    der_data: Vec<(u32, Option<i64>)>,
    slots: Vec<Slot>,
    cc_der: Vec<u32>,
}

thread_local! {
    static SLOTFWD_SCRATCH: ScratchPool<SlotFwdScratch> = const {
        ScratchPool::from(SlotFwdScratch {
            der_index: Vec::new(),
            der_data: Vec::new(),
            slots: Vec::new(),
            cc_der: Vec::new(),
        })
    };
}

fn take_slotfwd_scratch() -> ScratchGuard<SlotFwdScratch> {
    ScratchPool::take(&SLOTFWD_SCRATCH, |sc| {
        if sc.slots.capacity() > 512 {
            sc.slots = Vec::new();
        }
        sc.der_index.capacity() <= 1 << 16
            && sc.der_data.capacity() <= 1 << 16
            && sc.cc_der.capacity() <= 1 << 16
            && sc.slots.iter().map(|slot| slot.stores.capacity() + slot.loads.capacity()).sum::<usize>() <= 1 << 12
    })
}

fn slot_accesses(f: &Function, decls: &ModuleDecls, rpo: &[Block], sc: &mut SlotFwdScratch) {
    if crate::util::pipe_operands_resolved(f) {
        slot_accesses_inner::<true>(f, decls, rpo, sc);
    } else {
        slot_accesses_inner::<false>(f, decls, rpo, sc);
    }
}

fn slot_accesses_inner<const RESOLVED: bool>(f: &Function, decls: &ModuleDecls, rpo: &[Block], sc: &mut SlotFwdScratch) {
    #[inline(always)]
    fn res<const R: bool>(f: &Function, v: Value) -> Value {
        if R { v } else { f.resolve(v) }
    }
    sc.der_index.clear();
    sc.der_index.resize(f.values.len(), u32::MAX);
    sc.der_data.clear();
    let nslots = f.slots.len();
    for sl in sc.slots.iter_mut().take(nslots) {
        sl.bad = false;
        sl.stores.clear();
        sl.loads.clear();
    }
    if sc.slots.len() < nslots {
        sc.slots.resize_with(nslots, Slot::default);
    }
    let slots = &mut sc.slots[..nslots];
    // Derived addresses: value -> (slot, offset if constant).
    let mut der = Derived { index: std::mem::take(&mut sc.der_index), data: std::mem::take(&mut sc.der_data) };
    let mut has_der = false;
    for &b in rpo {
        for (k, &i) in f.block_insts(b).iter().enumerate() {
            let access = |value, offset, size| Access { value, block: b, pos: k as u32, offset, size: size as u16 };
            match *f.inst(i) {
                InstData::Iconst { .. }
                | InstData::Fconst { .. }
                | InstData::Vconst { .. }
                | InstData::SymbolAddr { .. }
                | InstData::TlsAddr { .. }
                | InstData::VariadicStart
                | InstData::LandingPad
                | InstData::Fence { .. }
                | InstData::Trap { .. }
                | InstData::Icmp { .. }
                | InstData::Fcmp { .. } => {}
                InstData::StackAddr { slot, offset } => {
                    der.insert(f.first_result(i), (slot.0, Some(offset as i64)));
                    has_der = true;
                }
                _ if !has_der => {}
                InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                    let (x, y) = (res::<RESOLVED>(f, x), res::<RESOLVED>(f, y));
                    let ((slot, base), other) = match (der.get(x), der.get(y)) {
                        (Some(base), None) => (base, y),
                        (None, Some(base)) => (base, x),
                        (Some((s, _)), Some((t, _))) => {
                            slots[s as usize].bad = true;
                            slots[t as usize].bad = true;
                            continue;
                        }
                        (None, None) => continue,
                    };
                    // An offset that does not fit is unknown, not wrapped: the
                    // signed range checks below would then see the wrong bytes.
                    // A constant pointer step is a signed offset of the pointer
                    // type: on 32-bit addresses `iconst.i32 -8` is -8, not 2^32 - 8.
                    let offset = base.and_then(|o| iconst_sext(f, other).and_then(|c| o.checked_add(c)));
                    der.insert(f.first_result(i), (slot, offset));
                }
                InstData::Unary { op: UnaryOp::NonNull, arg, .. } => {
                    if let Some(dv) = der.get(res::<RESOLVED>(f, arg)) {
                        der.insert(f.first_result(i), dv);
                    }
                }
                InstData::Unary { arg, .. } => {
                    if let Some((s, _)) = der.get(res::<RESOLVED>(f, arg)) {
                        slots[s as usize].bad = true;
                    }
                }
                InstData::Binary { args: [x, y], .. } => {
                    if let Some((s, _)) = der.get(res::<RESOLVED>(f, x)) {
                        slots[s as usize].bad = true;
                    }
                    if let Some((s, _)) = der.get(res::<RESOLVED>(f, y)) {
                        slots[s as usize].bad = true;
                    }
                }
                InstData::Select { cond, args: [x, y] } => {
                    for v in [cond, x, y] {
                        if let Some((s, _)) = der.get(res::<RESOLVED>(f, v)) {
                            slots[s as usize].bad = true;
                        }
                    }
                }
                InstData::Load { addr, ty, flags, offset } if !flags.contains(MemFlags::VOLATILE) => {
                    if let Some((s, Some(base))) = der.get(res::<RESOLVED>(f, addr)) {
                        let sl = &mut slots[s as usize];
                        if !sl.bad {
                            match base.checked_add(i64::from(offset)) {
                                Some(off) => sl.loads.push(access(f.first_result(i), off, ty.bytes())),
                                // The access offset does not fit: nothing is
                                // known of the bytes it touches.
                                None => sl.bad = true,
                            }
                        }
                    }
                }
                InstData::Store { value, addr, flags, offset } if !flags.contains(MemFlags::VOLATILE) => {
                    // Storing a slot address escapes it, including when it is stored into itself.
                    if let Some((s, _)) = der.get(res::<RESOLVED>(f, value)) {
                        slots[s as usize].bad = true;
                    }
                    if let Some((s, base)) = der.get(res::<RESOLVED>(f, addr)) {
                        let sl = &mut slots[s as usize];
                        if !sl.bad {
                            match base.and_then(|base| base.checked_add(i64::from(offset))) {
                                Some(off) => sl.stores.push(access(value, off, f.value_type(value).bytes())),
                                None => sl.bad = true,
                            }
                        }
                    }
                }
                InstData::Call { callee, .. } if is_mem_read_call(decls, callee) => {}
                InstData::MemOp { kind: MemOpKind::Copy | MemOpKind::Move, args: [dst, _, _] } => {
                    if let Some((s, _)) = der.get(res::<RESOLVED>(f, dst)) {
                        slots[s as usize].bad = true;
                    }
                }
                InstData::AtomicLoad { addr: arg, .. } | InstData::Splat { arg, .. } => {
                    if let Some((s, _)) = der.get(res::<RESOLVED>(f, arg)) {
                        slots[s as usize].bad = true;
                    }
                }
                InstData::Overflow { args: [a, b2], .. }
                | InstData::AtomicStore { value: a, addr: b2, .. } => {
                    if let Some((s, _)) = der.get(res::<RESOLVED>(f, a)) {
                        slots[s as usize].bad = true;
                    }
                    if let Some((s, _)) = der.get(res::<RESOLVED>(f, b2)) {
                        slots[s as usize].bad = true;
                    }
                }
                InstData::Return { args } => {
                    for &v in f.list(args) {
                        if let Some((s, _)) = der.get(res::<RESOLVED>(f, v)) {
                            slots[s as usize].bad = true;
                        }
                    }
                }
                InstData::Jump { dest } => {
                    for &v in f.list(dest.args) {
                        if let Some((s, _)) = der.get(res::<RESOLVED>(f, v)) {
                            slots[s as usize].bad = true;
                        }
                    }
                }
                InstData::Brif { cond, then_dest, else_dest } => {
                    if let Some((s, _)) = der.get(res::<RESOLVED>(f, cond)) {
                        slots[s as usize].bad = true;
                    }
                    for &v in f.list(then_dest.args) {
                        if let Some((s, _)) = der.get(res::<RESOLVED>(f, v)) {
                            slots[s as usize].bad = true;
                        }
                    }
                    for &v in f.list(else_dest.args) {
                        if let Some((s, _)) = der.get(res::<RESOLVED>(f, v)) {
                            slots[s as usize].bad = true;
                        }
                    }
                }
                _ => f.for_each_arg(i, |v| {
                    if let Some((s, _)) = der.get(res::<RESOLVED>(f, v)) {
                        slots[s as usize].bad = true;
                    }
                }),
            }
        }
    }
    sc.der_index = der.index;
    sc.der_data = der.data;
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if f.slots.is_empty() {
        return false;
    }
    let mut sc = take_slotfwd_scratch();
    {
        let ana = crate::util::analyses_rpo(f);
        slot_accesses(f, cx.decls, ana.rpo(), &mut sc);
    }
    let mut dom: Option<std::rc::Rc<crate::util::Analyses>> = None;
    let mut changed = false;
    let mut alias_bloom = 0u64;
    let mut entry_zero_i64: Option<(Inst, Value)> = None;
    let defer_wide = crate::util::defer_wide_slots();
    for (si, sl) in sc.slots[..f.slots.len()].iter().enumerate() {
        if sl.bad || sl.loads.is_empty() || (defer_wide && f.slots[si].size >= 32) {
            continue;
        }
        for load in &sl.loads {
            // Offsets are i64 and sizes at most 64 bytes: the ranges are
            // compared exactly in i128 so that an offset near i64::MAX
            // neither overflows nor wraps.
            let lsize = i128::from(load.size);
            let lstart = i128::from(load.offset);
            let lend = lstart + lsize;
            let mut writers = sl.stores.iter().filter(|s| i128::from(s.offset) < lend && lstart < i128::from(s.offset) + i128::from(s.size));
            let ty = f.value_type(load.value);
            let replacement = match writers.next() {
                Some(store) => {
                    if load.size > 16 {
                        continue;
                    }
                    let sstart = i128::from(store.offset);
                    if sstart > lstart || lend > sstart + i128::from(store.size) || writers.next().is_some() {
                        continue;
                    }
                    let Some((_, bits)) = const_of(f, store.value) else { continue };
                    let dominates = if store.block == load.block {
                        store.pos < load.pos
                    } else {
                        dom.get_or_insert_with(|| crate::util::analyses_dom(f)).dt().dominates(store.block, load.block)
                    };
                    if !dominates {
                        continue;
                    }
                    // Covered by the range check above: 0 <= shift and
                    // shift + 8 * size <= 128.
                    let shift = (lstart - sstart) * 8;
                    let v = (bits >> shift) & (u128::MAX >> (128 - lsize * 8));
                    const_data(ty, v)
                }
                // Unwritten bytes, including padding, can be replaced with zero.
                None if ty == Type::V128 => Some(vconst_data(0)),
                None if ty == Type::V256 || ty == Type::V512 => {
                    let (_, z64) = *entry_zero_i64.get_or_insert_with(|| make1(f, InstData::Iconst { ty: Type::I64, imm: 0 }, Type::I64));
                    let shape = if ty == Type::V256 { VecShape::I64x4 } else { VecShape::I64x8 };
                    Some(InstData::Splat { shape, arg: z64 })
                }
                None => const_data(ty, 0),
            };
            let Some(data) = replacement else { continue };
            let (ci, cv) = make1(f, data, ty);
            f.blocks[load.block.index()].insts[load.pos as usize] = ci;
            f.replace_uses(load.value, cv);
            alias_bloom |= 1u64 << (load.value.0 & 63);
            changed = true;
        }
    }
    if let Some((zi, _)) = entry_zero_i64
        && let Some(entry) = f.entry_block()
    {
        f.blocks[entry.index()].insts.insert(0, zi);
    }
    if changed {
        resolve_aliases_bloom(f, alias_bloom);
    }
    changed
}

/// Derived addresses, `value -> (slot, offset if constant)`, as a dense
/// index for operand lookups with offsets stored only for derived values.
struct Derived {
    index: Vec<u32>,
    data: Vec<(u32, Option<i64>)>,
}

impl Derived {
    #[inline]
    fn get(&self, v: Value) -> Option<(u32, Option<i64>)> {
        let k = self.index[v.index()];
        (k != u32::MAX).then(|| self.data[k as usize])
    }

    fn insert(&mut self, v: Value, d: (u32, Option<i64>)) {
        self.index[v.index()] = self.data.len() as u32;
        self.data.push(d);
    }
}

/// Can `i` start a [`const_copies`] rewrite: a copy from a data symbol,
/// or a store of a value loaded from one?
pub(crate) fn is_const_copy_candidate(f: &Function, i: Inst) -> bool {
    let from_data = |a: Value| matches!(f.value_inst_data(f.resolve(a)), Some(InstData::SymbolAddr { sym: Symbol::Data(_), .. }));
    match *f.inst(i) {
        InstData::MemOp { kind: MemOpKind::Copy, args: [_, src, _] } => from_data(src),
        InstData::Store { value, .. } => {
            matches!(f.value_inst_data(f.resolve(value)), Some(&InstData::Load { addr, .. }) if from_data(addr))
        }
        _ => false,
    }
}

/// Recognizes a non-volatile integer load from defined read-only data stored
/// into slot `s`; returns `(data, data_offset - slot_offset)` when the whole
/// slot fits inside `data` from that base (so every slot read stays in bounds).
fn ro_piece(f: &Function, cx: &PassCtx, s: u32, flags: MemFlags, value: Value, addr: Value, offset: i32) -> Option<(DataId, i32)> {
    if flags.contains(MemFlags::VOLATILE) {
        return None;
    }
    let &InstData::StackAddr { offset: base, .. } = f.value_inst_data(addr)? else { return None };
    let &InstData::Load { ty, flags: lflags, addr: la, offset: lo } = f.value_inst_data(f.resolve(value))? else { return None };
    if !ty.is_int() || lflags.contains(MemFlags::VOLATILE) {
        return None;
    }
    let &InstData::SymbolAddr { sym: Symbol::Data(g), offset: go } = f.value_inst_data(f.resolve(la))? else { return None };
    let dd = cx.decls.datas.get(g.index())?;
    if dd.kind != DataKind::ReadOnly || matches!(dd.linkage, Linkage::Import | Linkage::Weak) {
        return None;
    }
    let size = i64::from(f.slots[s as usize].size);
    let at_slot = i64::from(base) + i64::from(offset);
    let at_data = i64::from(go) + i64::from(lo);
    let at = at_data - at_slot;
    let fits = at_slot >= 0 && at_slot + i64::from(ty.bytes()) <= size && at >= 0 && at + size <= dd.bytes.len() as i64;
    (fits && at <= i64::from(i32::MAX)).then_some((g, at as i32))
}

/// What is known of a slot in [`const_copies`].
#[derive(Copy, Clone)]
enum Filled {
    /// Never written so far.
    No,
    /// Written only by copies of the read-only bytes at `data + offset`.
    By(DataId, i32),
    Bad,
}

/// Replaces read-only stack-slot copies with direct reads of the source data.
///
/// When a slot's only uses are non-volatile loads, copies *from* it, and either
/// whole-slot `memcpy`s or in-place integer load+store pieces from the same
/// defined read-only data object at a consistent base offset, its `stack_addr`s
/// are rewritten to `symbol_addr` and the copies are removed. Reads not
/// dominated by a copy (or of unwritten bytes) observe uninitialized memory, so
/// reading the source data directly is sound.
pub fn const_copies(f: &mut Function, cx: &PassCtx) -> bool {
    if f.slots.is_empty() || !f.layout_insts().any(|(_, i)| is_const_copy_candidate(f, i)) {
        return false;
    }
    let ana = crate::util::analyses_rpo(f);
    let rpo = ana.rpo();
    let mut sc = take_slotfwd_scratch();
    sc.cc_der.clear();
    sc.cc_der.resize(f.values.len(), u32::MAX);
    let der = &mut sc.cc_der;
    let mut state = vec![Filled::No; f.slots.len()];
    let mut addrs: Vec<(Inst, u32)> = Vec::new();
    let mut loads: Vec<(Inst, u32)> = Vec::new();
    let mut copies: Vec<(Inst, Block, u32)> = Vec::new();
    for &b in rpo {
        for &i in f.block_insts(b) {
            let d = *f.inst(i);
            match d {
                InstData::Iconst { .. }
                | InstData::Fconst { .. }
                | InstData::Vconst { .. }
                | InstData::SymbolAddr { .. }
                | InstData::TlsAddr { .. }
                | InstData::VariadicStart
                | InstData::LandingPad
                | InstData::Fence { .. }
                | InstData::Trap { .. } => continue,
                InstData::StackAddr { slot, .. } => {
                    der[f.first_result(i).index()] = slot.0;
                    addrs.push((i, slot.0));
                    continue;
                }
                InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                    let (s, t) = (der[f.resolve(x).index()], der[f.resolve(y).index()]);
                    match (s != u32::MAX, t != u32::MAX) {
                        (true, false) => der[f.first_result(i).index()] = s,
                        (false, true) => der[f.first_result(i).index()] = t,
                        (true, true) => {
                            state[s as usize] = Filled::Bad;
                            state[t as usize] = Filled::Bad;
                        }
                        _ => {}
                    }
                    continue;
                }
                InstData::Unary { op: UnaryOp::NonNull, arg, .. } => {
                    let s = der[f.resolve(arg).index()];
                    if s != u32::MAX {
                        der[f.first_result(i).index()] = s;
                    }
                    continue;
                }
                _ => {}
            }
            f.for_each_arg(i, |arg| {
                let v = f.resolve(arg);
                let s = der[v.index()];
                if s == u32::MAX {
                    return;
                }
                let ok = match d {
                    InstData::Load { flags, .. } if !flags.contains(MemFlags::VOLATILE) => {
                        loads.push((i, s));
                        true
                    }
                    InstData::MemOp { kind: MemOpKind::Copy, args } => {
                        let [dst, src, len] = args.map(|a| f.resolve(a));
                        if dst == v {
                            // A qualifying copy has three distinct operands: a stack
                            // address, a data symbol and an integer constant.
                            let whole = matches!(f.value_inst_data(v), Some(InstData::StackAddr { offset: 0, .. }))
                                && iconst_of(f, len).is_some_and(|(_, k)| k == f.slots[s as usize].size as u128);
                            let from = match f.value_inst_data(src) {
                                Some(&InstData::SymbolAddr { sym: Symbol::Data(g), offset }) if offset >= 0 => cx.decls.datas.get(g.index()).and_then(|dd| {
                                    let fits = offset as u64 + f.slots[s as usize].size as u64 <= dd.bytes.len() as u64;
                                    (dd.kind == DataKind::ReadOnly && !matches!(dd.linkage, Linkage::Import | Linkage::Weak) && fits).then_some((g, offset))
                                }),
                                _ => None,
                            };
                            match (whole, from, state[s as usize]) {
                                (true, Some(from), Filled::No) => {
                                    state[s as usize] = Filled::By(from.0, from.1);
                                    copies.push((i, b, s));
                                    true
                                }
                                (true, Some(from), Filled::By(g, offset)) if from == (g, offset) => {
                                    copies.push((i, b, s));
                                    true
                                }
                                _ => false,
                            }
                        } else {
                            src == v && len != v
                        }
                    }
                    InstData::Store { flags, value, addr, offset } if f.resolve(addr) == v && f.resolve(value) != v => {
                        match ro_piece(f, cx, s, flags, value, v, offset) {
                            Some(from) => match state[s as usize] {
                                Filled::No => {
                                    state[s as usize] = Filled::By(from.0, from.1);
                                    copies.push((i, b, s));
                                    true
                                }
                                Filled::By(g, at) if from == (g, at) => {
                                    copies.push((i, b, s));
                                    true
                                }
                                _ => false,
                            },
                            None => false,
                        }
                    }
                    _ => false,
                };
                if !ok {
                    state[s as usize] = Filled::Bad;
                }
            });
        }
    }
    drop(sc);
    for &(i, s) in &addrs {
        if let (Filled::By(_, at), &InstData::StackAddr { offset, .. }) = (state[s as usize], f.inst(i))
            && at.checked_add(offset).is_none()
        {
            state[s as usize] = Filled::Bad;
        }
    }
    let mut changed = false;
    for (i, s) in addrs {
        let Filled::By(g, at) = state[s as usize] else { continue };
        let InstData::StackAddr { offset, .. } = *f.inst(i) else { continue };
        f.insts[i.index()] = InstData::SymbolAddr { sym: Symbol::Data(g), offset: at + offset };
        changed = true;
    }
    if !changed {
        return false;
    }
    for (i, s) in loads {
        let Filled::By(g, at) = state[s as usize] else { continue };
        if let InstData::Load { flags, .. } = &mut f.insts[i.index()] {
            flags.0 &= !MemFlags::STACK.0;
            let align = f.slots[s as usize].align;
            if cx.decls.datas[g.index()].align < align || !u64::from(at as u32).is_multiple_of(u64::from(align)) {
                flags.0 &= !(MemFlags::ALIGNED.0 | MemFlags::ALIGN16.0);
            }
        }
    }
    for (i, b, s) in copies {
        if matches!(state[s as usize], Filled::By(..)) {
            f.blocks[b.index()].insts.retain(|&x| x != i);
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{body, interp_check_i64, parse};

    fn apply(src: &str, pass: fn(&mut Function, &PassCtx) -> bool) -> (Module, bool) {
        let mut m = parse(src);
        let decls = m.decls.clone();
        let cx = PassCtx { decls: &decls, level: crate::OptLevel::O2, attrs: None };
        let changed = pass(m.bodies[0].as_mut().unwrap(), &cx);
        forge_ir::verify::verify_module(&m).unwrap();
        (m, changed)
    }

    #[test]
    fn unique_dominating_store_and_idempotence() {
        let (mut m, changed) = apply(
            r#"
func @f() -> i64 export {
  ss0 = slot 16 align 8
block0:
  v0 = stack_addr ss0
  v1 = iconst.i64 7
  store v1, v0
  jump block1
block1:
  v2 = load.i8 v0
  v3 = load.i8 v0+4
  v4 = load.i8 v0+8
  v5 = iconst.i8 9
  store v5, v0+4
  store v5, v0+8
  v6 = iadd v2, v3
  v7 = iadd v6, v4
  v8 = uext.i64 v7
  return v8
}
"#,
            run,
        );
        assert!(changed);
        let f = body(&m, "f");
        let remaining: Vec<_> = f.layout_insts().filter_map(|(_, i)| match *f.inst(i) { InstData::Load { offset, .. } => Some(offset), _ => None }).collect();
        // Offset 4 has two writers; offset 8 is written after the load.
        assert_eq!(remaining, [4, 8]);
        let decls = m.decls.clone();
        assert!(!run(m.bodies[0].as_mut().unwrap(), &PassCtx { decls: &decls, level: crate::OptLevel::O2, attrs: None }));
    }

    #[test]
    fn escape_and_overflow_offsets_are_not_forwarded() {
        for (label, src) in [
            ("self-escape", "func @f() -> i64 export {\n  ss0 = slot 16 align 8\nblock0:\n  v0 = stack_addr ss0\n  v1 = iconst.i64 42\n  store v1, v0\n  store v0, v0+8\n  v2 = load.i64 v0\n  return v2\n}\n"),
            ("derived overflow", "func @f() -> i64 export {\n  ss0 = slot 8 align 8\nblock0:\n  p = stack_addr ss0+8\n  max = iconst.i64 9223372036854775807\n  q = iadd p, max\n  return q\n}\n"),
            ("load overflow", "func @f() -> i64 export {\n  ss0 = slot 8 align 8\nblock0:\n  p = stack_addr ss0\n  max7 = iconst.i64 9223372036854775800\n  q = iadd p, max7\n  v = load.i64 notrap q+8\n  return v\n}\n"),
            ("store overflow", "func @f(i64) export {\n  ss0 = slot 8 align 8\nblock0(x: i64):\n  p = stack_addr ss0\n  max7 = iconst.i64 9223372036854775800\n  q = iadd p, max7\n  store x, q+8\n  return\n}\n"),
        ] {
            assert!(!apply(src, run).1, "{label}");
        }
    }

    #[test]
    fn i64_max_and_ptr32_negative_offsets_forward() {
        let (m, changed) = apply(
            "func @f() -> i64 export {\n  ss0 = slot 8 align 8\nblock0:\n  p = stack_addr ss0\n  max = iconst.i64 9223372036854775807\n  q = iadd p, max\n  c = iconst.i64 7\n  store c, q\n  v = load.i64 notrap q\n  return v\n}\n",
            run,
        );
        assert!(changed && !body(&m, "f").layout_insts().any(|(_, i)| matches!(body(&m, "f").inst(i), InstData::Load { .. })));

        // `q = p - 8`, then `load q+16` reads `p+8`, where 42 was stored.
        let (m32, changed) = apply(
            "ptr32\nfunc @f() -> i32 export {\n  ss0 = slot 16 align 4\nblock0:\n  p = stack_addr ss0\n  c = iconst.i32 42\n  store c, p+8\n  k = iconst.i32 -8\n  q = iadd p, k\n  v = load.i32 notrap q+16\n  return v\n}\n",
            run,
        );
        let f = body(&m32, "f");
        assert!(changed && !f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Load { .. })));
        let InstData::Return { args } = *f.inst(f.terminator(f.entry_block().unwrap()).unwrap()) else { unreachable!() };
        assert_eq!(f.iconst_value(f.list(args)[0]), Some(42));
    }

    #[test]
    fn const_copy_alignment_and_piecewise_rules() {
        let load_flags = |f: &Function, want: Type| {
            f.layout_insts().find_map(|(_, i)| match *f.inst(i) { InstData::Load { ty, flags, .. } if ty == want => Some(flags), _ => None }).unwrap()
        };
        for (offset, expect_aligned) in [(1, false), (8, true)] {
            let src = format!(
                "data @ro local rodata align 8 = \"0123456789abcdef\"\nfunc @f() -> i64 export {{\n  ss0 = slot 8 align 8\nblock0:\n  dst = stack_addr ss0\n  src = symbol_addr @ro+{offset}\n  n = iconst.i64 8\n  memcpy dst, src, n\n  v = load.i64 notrap aligned stack dst\n  return v\n}}\n"
            );
            let (m, changed) = apply(&src, const_copies);
            assert!(changed);
            let flags = load_flags(body(&m, "f"), Type::I64);
            assert!(!flags.contains(MemFlags::STACK) && flags.contains(MemFlags::ALIGNED) == expect_aligned);
        }

        const PIECEWISE: &str = r#"
data @ro local rodata align 8 = "0123456789abcdef"
func @f(i64) -> i16 export {
  ss0 = slot 16 align 2
block0(i: i64):
  g = symbol_addr @ro
  t0 = load.i64 notrap g
  s0 = stack_addr ss0
  store notrap stack t0, s0
  t1 = load.i64 notrap g+8
  s1 = stack_addr ss0
  store notrap stack t1, s1+8
  s2 = stack_addr ss0
  p = iadd s2, i
  v = load.i16 notrap aligned p
  return v
}
"#;
        let (m, changed) = apply(PIECEWISE, const_copies);
        let f = body(&m, "f");
        assert!(changed && !f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Store { .. } | InstData::StackAddr { .. })));
        let flags = load_flags(f, Type::I16);
        assert!(!flags.contains(MemFlags::STACK) && flags.contains(MemFlags::ALIGNED));
        interp_check_i64(&parse(PIECEWISE), &m, "f", &[&[0], &[2], &[7], &[14]]);

        for src in [
            PIECEWISE.replace("t1 = load.i64 notrap g+8", "t1 = load.i64 notrap g"),
            PIECEWISE.replace("local rodata", "local data"),
            PIECEWISE.replace("  s2 = stack_addr ss0\n", "  s2 = stack_addr ss0\n  store notrap stack i, s2\n"),
            PIECEWISE.replace("\"0123456789abcdef\"", "\"0123456789abcde\""),
            PIECEWISE.replace("t1 = load.i64 notrap g+8", "t1 = load.f64 notrap g+8"),
        ] {
            assert!(!apply(&src, const_copies).1);
        }
    }
}
