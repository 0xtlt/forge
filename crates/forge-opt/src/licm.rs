//! Loop-invariant code motion (`licm`).
//!
//! Gives every natural loop with outside predecessors a preheader (except
//! unwind-entered loops, whose landing pad must remain the direct target), then
//! hoists loop-invariant instructions from innermost loops outward:
//! * pure ops (constants stay put and are copied only when needed);
//! * non-trapping div/rem by a nonzero constant (excluding signed `-1`);
//! * `readonly notrap` non-volatile loads guaranteed on entry, `scoped`, or in-bounds;
//! * non-aliased non-faulting loads (already read before the loop, in-bounds
//!   [`Function::deref_args`]/[`Function::ro_args`], or one private stack-slot header load);
//! * on x86-64, one pressure-neutral pointer-sized group-probe header load in a
//!   read-only, call-free outermost loop.

use forge_ir::analysis::{Cfg, LoopInfo};
use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::pgo::PGO_COUNT_UNKNOWN;
use crate::util::*;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    let regrouped = cx.level >= crate::OptLevel::O2 && crate::reassoc::loop_operands(f, cx.decls.x86_64);
    licm(f, cx) | regrouped
}

fn hoistable(f: &Function, d: &InstData) -> bool {
    match *d {
        InstData::Iconst { .. } | InstData::Fconst { .. } => false,
        InstData::Binary { op, args: [_, b] } if op.can_trap() => match iconst_of(f, b) {
            Some((ty, k)) => k != 0 && (!matches!(op, BinaryOp::Sdiv | BinaryOp::Srem) || sext(ty, k) != -1),
            None => false,
        },
        InstData::Load { flags, .. } => {
            flags.contains(MemFlags::READONLY) && flags.contains(MemFlags::NOTRAP) && !flags.contains(MemFlags::VOLATILE)
        }
        // TlsAddr is pure for CSE, not LICM: hoisting pays runtime cost on cold paths.
        InstData::TlsAddr { .. } => false,
        _ => d.is_pure(),
    }
}

/// Cheap integer scalar ops (no div, mul, or memory access).
fn cheap_scalar_calc(d: &InstData) -> bool {
    matches!(d,
        InstData::Icmp { .. }
        | InstData::Binary {
            op: BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor | BinaryOp::Iadd | BinaryOp::Isub
                | BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr,
            ..
        }
        | InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext | UnaryOp::Trunc, .. }
    )
}

/// True when PGO shows `b` runs on at least half of header `h`'s iterations;
/// without block counts, falls back to the conservative structural rule.
fn profile_hot_arm(f: &Function, h: Block, b: Block) -> bool {
    match (f.pgo_block_counts.get(h.index()), f.pgo_block_counts.get(b.index())) {
        (Some(&header), Some(&arm)) if header != 0 && header != PGO_COUNT_UNKNOWN && arm != PGO_COUNT_UNKNOWN => {
            arm >= header.div_ceil(2)
        }
        _ => false,
    }
}

/// Follows address arithmetic and `NonNull` to identify a vector group using `metadata`.
fn probe_address_uses(f: &Function, addr: Value, metadata: Value, depth: u8) -> bool {
    let addr = f.resolve(addr);
    if addr == metadata {
        return true;
    }
    if depth == 0 {
        return false;
    }
    match f.value_inst_data(addr) {
        Some(InstData::Unary { op: UnaryOp::NonNull, arg, .. }) => probe_address_uses(f, *arg, metadata, depth - 1),
        Some(InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, args }) => {
            args.iter().any(|&v| probe_address_uses(f, v, metadata, depth - 1))
        }
        _ => false,
    }
}

/// True if `d` transfers control normally without trapping, unwinding, diverging, or syncing.
fn transfer_safe_inst(f: &Function, cx: &PassCtx, d: &InstData) -> bool {
    match *d {
        InstData::Binary { op, args: [_, b] } if op.can_trap() => {
            iconst_of(f, b).is_some_and(|(ty, k)| k != 0 && (!matches!(op, BinaryOp::Sdiv | BinaryOp::Srem) || sext(ty, k) != -1))
        }
        InstData::Load { flags, .. } | InstData::Store { flags, .. } => {
            flags.contains(MemFlags::NOTRAP) && !flags.contains(MemFlags::VOLATILE)
        }
        InstData::Call { callee, .. } => {
            is_pure_backend_intrinsic(cx.decls.func(callee)) || is_pure_math_libcall(cx.decls, callee)
        }
        InstData::Lifetime { .. } => true,
        // See `hoistable`: keep TLS resolution on the path that uses it.
        InstData::TlsAddr { .. } => false,
        _ => d.is_pure(),
    }
}

/// Marks blocks in `blocks` (RPO from header `blocks[0]`) guaranteed to execute
/// on the first trip before any exit, backedge/inner cycle, trap, call, or sync.
fn compute_must_exec(
    f: &Function,
    cx: &PassCtx,
    blocks: &[Block],
    block_pos: &mut [usize],
    must_exec: &mut BitSet,
) {
    must_exec.clear();
    let m = blocks.len();
    if m == 0 {
        return;
    }
    for (idx, &b) in blocks.iter().enumerate() {
        block_pos[b.index()] = idx;
    }
    let mut reach = SmallVec::<[bool; 16]>::from_elem(false, m);
    reach[0] = true;
    let mut max_jump = 0usize;
    for (idx, &b) in blocks.iter().enumerate() {
        if !reach[idx] {
            continue;
        }
        if max_jump <= idx {
            must_exec.insert(b.index());
        }
        let insts = f.block_insts(b);
        let Some((&term, body)) = insts.split_last() else {
            break;
        };
        let safe_term = matches!(*f.inst(term), InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. });
        if !safe_term || !body.iter().all(|&i| transfer_safe_inst(f, cx, f.inst(i))) {
            // Execution may stop inside `b`, so no later block is guaranteed.
            break;
        }
        f.for_each_dest(term, |bc| {
            let sp = block_pos[bc.block.index()];
            if sp < m && sp > idx {
                reach[sp] = true;
                max_jump = max_jump.max(sp);
            } else {
                max_jump = m;
            }
        });
        if max_jump >= m {
            break;
        }
    }
    for &b in blocks {
        block_pos[b.index()] = usize::MAX;
    }
}

/// Inserts a preheader for each loop with outside predecessors, except
/// unwind-entered loops (landing pad must remain the direct target).
fn make_preheaders(f: &mut Function, cfg: &Cfg, li: &LoopInfo) -> bool {
    let mut created = false;
    let mut in_loop = BitSet::new(f.blocks.len());
    let mut new_before: FxHashMap<Block, Block> = FxHashMap::default();
    for l in &li.loops {
        in_loop.clear();
        for &b in &l.blocks {
            in_loop.insert(b.index());
        }
        let h = l.header;
        let outside: SmallVec<[Block; 4]> = cfg.preds(h).iter().copied().filter(|p| !in_loop.contains(p.index())).collect();
        // Unwind edges must target their landing pad directly: codegen records
        // that block as the pad address, and the pad reads the unwinder state.
        // A landing pad is entered only via its invoke, so skip these loops.
        if outside
            .iter()
            .any(|&p| f.terminator(p).is_some_and(|t| matches!(f.inst(t), InstData::Invoke { unwind, .. } if unwind.block == h)))
        {
            continue;
        }
        if outside.len() == 1 {
            let p = outside[0];
            if let Some(t) = f.terminator(p)
                && matches!(f.inst(t), InstData::Jump { .. })
            {
                continue;
            }
        }
        if outside.is_empty() {
            continue;
        }
        let ph = f.create_block();
        let tys: SmallVec<[Type; 4]> = f.block_params(h).iter().map(|&p| f.value_type(p)).collect();
        let params: SmallVec<[Value; 4]> = tys.iter().map(|&t| f.append_block_param(ph, t)).collect();
        for &p in &outside {
            let t = f.terminator(p).unwrap();
            for e in 0..num_edges(f, t) {
                if edge(f, t, e).block == h {
                    edge_mut(f, t, e).block = ph;
                }
            }
        }
        let dest = f.block_call(h, &params);
        let j = f.make_inst(InstData::Jump { dest }, &[]);
        f.append_inst(ph, j);
        new_before.insert(h, ph);
        created = true;
    }
    if created {
        let mut layout = Vec::with_capacity(f.layout.len() + new_before.len());
        for &b in &f.layout {
            if let Some(&ph) = new_before.get(&b) {
                layout.push(ph);
            }
            layout.push(b);
        }
        f.layout = layout;
        crate::util::pipe_fast_mark_cfg_dirty();
    }
    created
}

pub fn licm(f: &mut Function, cx: &PassCtx) -> bool {
    if !may_have_loops(f) {
        return false;
    }
    let removed = remove_unreachable_blocks(f);
    let mut ana = crate::util::analyses_loops(f);
    if ana.li().loops.is_empty() {
        return removed;
    }
    let mut changed = removed;
    if make_preheaders(f, &ana.cfg, ana.li()) {
        changed = true;
        ana = crate::util::analyses_loops(f);
    }
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    let mut iblock = inst_blocks(f);
    // Entry params with their dereferenceable bytes.
    let deref: SmallVec<[(Value, i64); 4]> = match f.entry_block() {
        Some(e) => {
            let params = f.block_params(e);
            f.deref_args.iter().chain(&f.ro_args).filter_map(|&(i, n)| params.get(i as usize).map(|&p| (p, n as i64))).collect()
        }
        None => SmallVec::new(),
    };
    // Lazily computed only when a loop actually has a hoistable pure math call.
    let mut has_fp_env: Option<bool> = None;
    let mut alias: Option<crate::alias::AliasInfo> = None;
    let mut in_loop = BitSet::new(f.blocks.len());
    let mut must_exec = BitSet::new(f.blocks.len());
    let mut block_pos = vec![usize::MAX; f.blocks.len()];
    // Innermost loops first (headers of inner loops come later in RPO).
    for l in li.loops.iter().rev() {
        let outermost = l.parent.is_none();
        in_loop.clear();
        for &b in &l.blocks {
            in_loop.insert(b.index());
        }
        let h = l.header;
        let outside: SmallVec<[Block; 2]> = cfg.preds(h).iter().copied().filter(|p| !in_loop.contains(p.index())).collect();
        if outside.len() != 1 {
            continue;
        }
        let ph = outside[0];
        // A preheader only jumps to `h`; unwind-entered loops have none so we
        // never hoist onto an unwinding path.
        if !matches!(f.terminator(ph).map(|t| *f.inst(t)), Some(InstData::Jump { dest }) if dest.block == h) {
            continue;
        }
        let invariant = |f: &Function, iblock: &[Block], v: Value| -> bool {
            match f.value_def(v) {
                ValueDef::Param(b, _) => !in_loop.contains(b.index()),
                ValueDef::Result(i, _) => {
                    let b = iblock.get(i.index()).copied().unwrap_or(Block::INVALID);
                    !b.is_valid() || !in_loop.contains(b.index())
                }
                ValueDef::Alias(_) => unreachable!(),
            }
        };
        // Memory the loop may write (for hoisting plain loads).
        let mut writes: SmallVec<[(crate::alias::Loc, Block, Inst); 8]> = SmallVec::new();
        let mut opaque = false;
        let mut sync = false;
        let mut has_call = false;
        let mut has_non_math_call = false;
        // Pressure-neutral header-load hoisting also treats relaxed atomics,
        // volatile reads, and TLS lookups as observable barriers.
        let mut header_load_barrier = false;
        // Clobbering calls; checked per load so `noalias` targets not passed
        // to a callee remain hoistable.
        let mut calls: SmallVec<[Inst; 8]> = SmallVec::new();
        for &b in &l.blocks {
            for &i in f.block_insts(b) {
                let d = *f.inst(i);
                header_load_barrier |= matches!(d, InstData::AtomicLoad { .. } | InstData::TlsAddr { .. })
                    || matches!(d, InstData::Load { flags, .. } if flags.contains(MemFlags::VOLATILE));
                match d {
                    InstData::Store { addr, offset, value, .. } => {
                        if !opaque && writes.len() <= 64 {
                            writes.push((crate::alias::loc(f, addr, offset as i64, f.value_type(value).bytes() as u64), b, i));
                        }
                    }
                    InstData::MemOp { args: [d, _, n], .. } => {
                        if !opaque && writes.len() <= 64 {
                            let len = iconst_of(f, n).map_or(u64::MAX, |(_, k)| k as u64);
                            writes.push((crate::alias::loc(f, d, 0, len), b, i));
                        }
                    }
                    // A lifetime marker clobbers its slot, and only it.
                    InstData::Lifetime { slot, .. } => {
                        if !opaque && writes.len() <= 64 {
                            let size = u64::from(f.slots[slot.index()].size);
                            writes.push((crate::alias::Loc { base: crate::alias::Base::Slot(slot), off: 0, size }, b, i));
                        }
                    }
                    ref d @ (InstData::Call { .. } | InstData::CallIndirect { .. }) => {
                        has_call = true;
                        match *d {
                            InstData::Call { callee, .. }
                                if is_pure_math_libcall(cx.decls, callee)
                                    || is_pure_backend_intrinsic(cx.decls.func(callee)) => {}
                            _ => has_non_math_call = true,
                        }
                        if crate::fnattr::inst_clobbers(cx, d) {
                            calls.push(i);
                        }
                    }
                    // Acquire loads / fences may publish other threads' writes.
                    ref d if d.is_sync_barrier() => {
                        sync = true;
                        opaque = true;
                    }
                    ref d if d.writes_memory() => opaque = true,
                    _ => {}
                }
            }
        }
        let mut blocks: SmallVec<[Block; 16]> = l.blocks.iter().copied().filter(|b| dt.is_reachable(*b)).collect();
        blocks.sort_unstable_by_key(|b| dt.rpo_index[b.index()]);
        compute_must_exec(f, cx, &blocks, &mut block_pos, &mut must_exec);
        // A `readonly notrap` load may rely on a prior guard (e.g. a vtable
        // behind `Option<&dyn T>`) or a call that can unwind/diverge; hoist
        // only when guaranteed on the first trip before any exit, backedge,
        // trap, call, or sync barrier, or when `scoped` / in-bounds data/slot.
        let anywhere = |f: &Function, i: Inst, guaranteed: bool| -> bool {
            let InstData::Load { ty, flags, addr, offset } = *f.inst(i) else { return true };
            if flags.contains(MemFlags::SCOPED) || (!sync && guaranteed) {
                return true;
            }
            let (base, off) = crate::alias::decompose(f, addr, offset as i64);
            let size = i64::from(ty.bytes());
            match base {
                crate::alias::Base::Slot(s) => {
                    let slot = &f.slots[s.index()];
                    let aligned = (!flags.contains(MemFlags::ALIGNED) || (slot.align >= ty.bytes() && off % size == 0)) && (!flags.contains(MemFlags::ALIGN16) || (slot.align >= 16 && off % 16 == 0));
                    aligned && off >= 0 && off <= i64::from(slot.size) - size
                }
                crate::alias::Base::Sym(Symbol::Data(id)) => {
                    let d = cx.decls.data(id);
                    let aligned = (!flags.contains(MemFlags::ALIGNED) || (d.align >= ty.bytes() && off % size == 0)) && (!flags.contains(MemFlags::ALIGN16) || (d.align >= 16 && off % 16 == 0));
                    // Exclude imports and weak data (may be overridden by a smaller definition).
                    !matches!(d.linkage, Linkage::Import | Linkage::WeakImport | Linkage::Weak)
                        && aligned
                        && off >= 0
                        && off <= d.bytes.len() as i64 - size
                }
                _ => false,
            }
        };
        // Wide dispatch runs one arm per trip; hoisting every arm's field loads
        // hurts single-iteration hits and register pressure.
        let mut dispatch_arms = Vec::new();
        for &block in &l.blocks {
            if let Some(term) = f.terminator(block)
                && let InstData::Switch { table, .. } = *f.inst(term)
                && f.switches[table.index()].cases.len() >= 3
            {
                let mut successors = f.successors(block);
                successors.sort_unstable();
                successors.dedup();
                if successors.len() >= 4 {
                    dispatch_arms.extend(successors.into_iter().filter(|s| in_loop.contains(s.index()) && cfg.preds(*s).len() == 1));
                }
            }
        }
        // In large conditional call loops on x86-64/AArch64, hoisting many
        // cheap scalars makes them compete for callee-saved registers; keep
        // them in their arms unless PGO shows the arm is hot.
        let pressure_sensitive = (cx.decls.x86_64 || (cx.decls.aarch64 && !f.ptr_32))
            && cx.level == crate::OptLevel::O3
            && f.opt_size == OptSize::None
            && has_call
            && blocks.len() >= 32;
        let latches: SmallVec<[Block; 4]> = cfg.preds(h).iter().copied().filter(|p| in_loop.contains(p.index())).collect();
        let mut hoisted: Vec<Inst> = Vec::new();
        let mut const_copies: FxHashMap<Value, Value> = FxHashMap::default();
        let mut hoisted_set = BitSet::new(f.insts.len());
        // Keep at most one additional stack value live around a loop and
        // avoid adding liveness across a call.
        let mut stack_hoisted = false;
        let mut header_load_hoisted = false;
        for &b in &blocks {
            // A header exit can skip the body entirely, but a block dominating
            // every latch runs on every completed trip. This only affects cost.
            let every_trip = pressure_sensitive && !latches.is_empty() && latches.iter().all(|&t| dt.dominates(b, t));
            let n = f.blocks[b.index()].insts.len();
            let mut prefix_safe = must_exec.contains(b.index());
            for k in 0..n.saturating_sub(1) {
                let i = f.blocks[b.index()].insts[k];
                let d = *f.inst(i);
                let guaranteed = prefix_safe;
                prefix_safe &= transfer_safe_inst(f, cx, &d);
                let is_load = matches!(d, InstData::Load { .. });
                let mut header_load = false;
                if is_load && dispatch_arms.iter().any(|&arm| dt.dominates(arm, b)) && !guaranteed {
                    continue;
                }
                if pressure_sensitive && !guaranteed && !every_trip && cheap_scalar_calc(&d) && !profile_hot_arm(f, h, b) {
                    continue;
                }
                let stack_proof = if hoistable(f, &d) && anywhere(f, i, guaranteed) {
                    false
                } else if let InstData::Call { callee, .. } = d
                    && guaranteed
                    && !sync
                    && !has_non_math_call
                    && is_pure_math_libcall(cx.decls, callee)
                    && !(k + 2 == n && matches!(f.inst(f.blocks[b.index()].insts[k + 1]), InstData::Invoke { .. }))
                    && !*has_fp_env.get_or_insert_with(|| {
                        f.layout_insts().any(|(_, ii)| {
                            matches!(*f.inst(ii), InstData::Call { callee: c, .. } if is_fp_env_or_errno_call(cx.decls, c))
                        })
                    })
                {
                    false
                } else if let InstData::Load { ty, flags, addr, offset } = d {
                    if flags.contains(MemFlags::VOLATILE) || opaque || writes.len() > 64 || calls.len() > 16 {
                        continue;
                    }
                    if !invariant(f, &iblock, addr) && const_of(f, addr).is_none() {
                        continue;
                    }
                    let l = crate::alias::loc(f, addr, offset as i64, ty.bytes() as u64);
                    // Reject loads that obviously overlap a same-base write or fail the
                    // speculation / slot-alignment checks before computing full AliasInfo.
                    if writes.iter().any(|&(w, _, _)| w.base == l.base && w.base != crate::alias::Base::Unknown && w.overlaps(&l, f.ptr_32)) {
                        continue;
                    }
                    let in_arg = matches!(l.base, crate::alias::Base::Val(v) if !ty.is_vector()
                        && deref.iter().any(|&(p, n)| p == v && l.off >= 0 && l.off <= n - ty.bytes() as i64));
                    let in_slot_notrap = matches!(l.base, crate::alias::Base::Slot(s) if !ty.is_vector()
                        && flags.contains(MemFlags::NOTRAP)
                        && !has_call
                        && {
                            let slot = &f.slots[s.index()];
                            let size = i64::from(ty.bytes());
                            let aligned = (!flags.contains(MemFlags::ALIGNED)
                                || (slot.align >= ty.bytes() && l.off % size == 0))
                                && (!flags.contains(MemFlags::ALIGN16) || (slot.align >= 16 && l.off % 16 == 0));
                            size <= 8 && aligned && l.off >= 0 && l.off <= i64::from(slot.size) - size
                        });
                    let need_stack_proof = if in_arg || in_slot_notrap || crate::ifconv::loaded_before_in(f, cfg, dt, i, ph) {
                        false
                    } else if cx.decls.x86_64
                        && cx.level == crate::OptLevel::O3
                        && f.opt_size == OptSize::None
                        && outermost
                        && b == h
                        && guaranteed
                        && !header_load_hoisted
                        && !has_call
                        && !sync
                        && !header_load_barrier
                        && writes.is_empty()
                        && ty == Type::I64
                        && flags.contains(MemFlags::NOTRAP)
                        && {
                            // Target vector group probes: lifting a metadata
                            // dereference off the vector-load critical path
                            // avoids serializing each group; plain scalar loops
                            // can instead regress from register/layout churn.
                            let result = f.first_result(i);
                            f.block_insts(h).iter().skip(k + 1).any(|&j| {
                                matches!(*f.inst(j), InstData::Load { ty, addr, .. } if ty.is_vector()
                                    && probe_address_uses(f, addr, result, 3))
                            })
                        }
                        && {
                            // Guaranteed on first trip in a write/call/sync-free
                            // loop, so repeated loads read one value. Require
                            // `addr` to have no uses outside blocks dominating
                            // `ph` so the result reuses `addr`'s live register.
                            let addr = f.resolve(addr);
                            matches!(f.value_def(addr), ValueDef::Result(..))
                                && f.layout_insts().all(|(ub, ui)| {
                                    if ui == i || dt.dominates(ub, ph) {
                                        return true;
                                    }
                                    let mut uses_addr = false;
                                    f.for_each_arg(ui, |v| uses_addr |= f.resolve(v) == addr);
                                    !uses_addr
                                })
                        }
                    {
                        header_load = true;
                        false
                    } else {
                        if b != h || stack_hoisted || !calls.is_empty() {
                            continue;
                        }
                        let crate::alias::Base::Slot(s) = l.base else { continue };
                        let slot = &f.slots[s.index()];
                        let size = i64::from(ty.bytes());
                        let aligned = (!flags.contains(MemFlags::ALIGNED)
                            || (slot.align >= ty.bytes() && l.off % size == 0))
                            && (!flags.contains(MemFlags::ALIGN16) || (slot.align >= 16 && l.off % 16 == 0));
                        if size > 8 || !aligned || l.off < 0 || l.off > i64::from(slot.size) - size {
                            continue;
                        }
                        true
                    };
                    if !writes.is_empty() || !calls.is_empty() {
                        let a = alias.get_or_insert_with(|| crate::alias::AliasInfo::compute_with_lower_bounds_rpo(f, &dt.rpo, cx));
                        if writes.iter().any(|&(w, wb, wi)| a.may_alias_at(wb, wi, &w, &l)) || calls.iter().any(|&c| a.call_may_write(f, cx, c, &l)) {
                            continue;
                        }
                        if need_stack_proof && !a.is_private(l.base) {
                            continue;
                        }
                    } else if need_stack_proof {
                        let a = alias.get_or_insert_with(|| crate::alias::AliasInfo::compute_with_lower_bounds_rpo(f, &dt.rpo, cx));
                        if !a.is_private(l.base) {
                            continue;
                        }
                    }
                    need_stack_proof
                } else {
                    continue;
                };
                let mut ok = true;
                let mut consts: SmallVec<[Value; 2]> = SmallVec::new();
                f.for_each_arg(i, |v| {
                    if invariant(f, &iblock, v) {
                        return;
                    }
                    if const_of(f, v).is_some() {
                        consts.push(v);
                    } else {
                        ok = false;
                    }
                });
                if !ok {
                    continue;
                }
                // Copy in-loop constants into the preheader.
                for c in consts {
                    if const_copies.contains_key(&c) {
                        continue;
                    }
                    let cd = *f.value_inst_data(c).unwrap();
                    let ty = f.value_type(c);
                    let (ci, cv) = make1(f, cd, ty);
                    if iblock.len() <= ci.index() {
                        iblock.resize(ci.index() + 1, Block::INVALID);
                    }
                    iblock[ci.index()] = ph;
                    hoisted.push(ci);
                    const_copies.insert(c, cv);
                }
                if !const_copies.is_empty() {
                    if f.inst(i).is_call() {
                        crate::thread::clone_lists(f, i);
                    }
                    f.map_args(i, |v| const_copies.get(&v).copied().unwrap_or(v));
                }
                // A load moved ahead of a loop's exits or traps loses any
                // promise about the validity of a Rust bool at that point.
                if is_load && (stack_proof || !guaranteed) {
                    crate::util::drop_speculation_unsafe_flags(f, &[i]);
                }
                iblock[i.index()] = ph;
                hoisted_set.insert(i.index());
                hoisted.push(i);
                stack_hoisted |= stack_proof;
                header_load_hoisted |= header_load;
            }
        }
        if hoisted.is_empty() {
            continue;
        }
        changed = true;
        for &b in &blocks {
            f.blocks[b.index()].insts.retain(|i| !hoisted_set.contains(i.index()));
        }
        let insts = &mut f.blocks[ph.index()].insts;
        let term = insts.pop().unwrap();
        insts.extend(hoisted);
        insts.push(term);
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::OptLevel;
    use crate::test_util::{body, interp_check_i64, parse, text};
    use forge_ir::verify::verify_module;

    fn run_licm(src: &str, level: OptLevel, cfg: impl FnOnce(&mut Module)) -> (Module, Module, bool) {
        let mut orig = parse(src);
        cfg(&mut orig);
        let mut m = orig.clone();
        let decls = m.decls.clone();
        let cx = PassCtx { decls: &decls, level, attrs: None };
        let f = m.bodies.iter_mut().flatten().next().unwrap();
        let changed = licm(f, &cx);
        verify_module(&m).unwrap_or_else(|e| panic!("licm invalid: {e}\n{m}"));
        (orig, m, changed)
    }

    fn entry_load_offsets(f: &Function) -> Vec<i32> {
        f.block_insts(f.entry_block().unwrap())
            .iter()
            .filter_map(|&i| match *f.inst(i) {
                InstData::Load { offset, .. } => Some(offset),
                _ => None,
            })
            .collect()
    }

    fn dispatch_loop(chain: u32, calls: bool) -> String {
        let latch = 3 + 4 * chain;
        let exit = latch + 1;
        let mut src = format!(
            "decl @use(i64, i64) import\nfunc @f(i64, i64, i64) -> i64 export {{\n\
             block0(flags: i64, key: i64, end: i64):\n  zero = iconst.i64 0\n  jump block1(zero)\n\
             block1(i: i64):\n  done = icmp eq i, end\n  brif done, block{exit}, block2\n\
             block2:\n  three = iconst.i64 3\n  kind = band i, three\n  switch kind, block3 [1: block{}, 2: block{}, 3: block{}]\n",
            3 + chain,
            3 + 2 * chain,
            3 + 3 * chain
        );
        for arm in 0..4 {
            let start = 3 + arm * chain;
            src.push_str(&format!(
                "block{start}:\n  mask{arm} = iconst.i64 {}\n  bit{arm} = band flags, mask{arm}\n  expensive{arm} = imul key, mask{arm}\n",
                1 << (arm + 4)
            ));
            if calls {
                src.push_str(&format!("  call @use(bit{arm}, expensive{arm})\n"));
            }
            for step in 1..chain {
                let next = start + step;
                src.push_str(&format!("  jump block{next}\nblock{next}:\n"));
            }
            src.push_str(&format!("  jump block{latch}\n"));
        }
        src.push_str(&format!("block{latch}:\n  one = iconst.i64 1\n  next = iadd i, one\n  jump block1(next)\nblock{exit}:\n  return i\n}}\n"));
        src
    }

    #[test]
    fn pressure_sensitive_loops_and_profile_thresholds() {
        // Unknown PGO counts must never mark an arm hot.
        let mut pf = Function::default();
        let (h, b) = (pf.append_block(), pf.append_block());
        for (hdr, arm) in [
            (100, PGO_COUNT_UNKNOWN),
            (PGO_COUNT_UNKNOWN, crate::pgo::PGO_COUNT_MAX),
            (PGO_COUNT_UNKNOWN, PGO_COUNT_UNKNOWN),
        ] {
            pf.pgo_block_counts = vec![hdr, arm];
            assert!(!profile_hot_arm(&pf, h, b), "hdr={hdr}, arm={arm}");
        }

        // Large while loop with two latches: shared `bxor` hoists, per-latch `band`/`bor` stay.
        let mut while_ir = String::from(
            "decl @use(i64, i64) import\nfunc @f(i64, i64, i64) -> i64 export {\n\
             block0(flags: i64, seed: i64, n: i64):\n  zero = iconst.i64 0\n  one = iconst.i64 1\n  jump block1(zero)\n\
             block1(i: i64):\n  more = icmp ult i, n\n  brif more, block2, block33\n\
             block2:\n  key = bxor flags, seed\n  next = iadd i, one\n  first = icmp ult i, seed\n  brif first, block3, block32\n",
        );
        for blk in 3..31 {
            while_ir.push_str(&format!("block{blk}:\n  jump block{}\n", blk + 1));
        }
        while_ir.push_str(
            "block31:\n  a = band flags, seed\n  call @use(key, a)\n  jump block1(next)\n\
             block32:\n  b = bor flags, seed\n  call @use(key, b)\n  jump block1(next)\n\
             block33:\n  return i\n}\n",
        );
        for x86 in [true, false] {
            let (_, m, _) = run_licm(&while_ir, OptLevel::O3, |m| {
                m.decls.x86_64 = x86;
                m.decls.aarch64 = !x86;
            });
            let f = body(&m, "f");
            let has = |blk: usize, op| {
                f.block_insts(f.layout[blk]).iter().any(|&i| matches!(f.inst(i), InstData::Binary { op: o, .. } if *o == op))
            };
            assert!(has(0, BinaryOp::Bxor) && has(31, BinaryOp::Band) && has(32, BinaryOp::Bor), "{f}");
        }

        let entry_binop = |f: &Function, op| {
            f.block_insts(f.entry_block().unwrap())
                .iter()
                .filter(|&&i| matches!(f.inst(i), InstData::Binary { op: o, .. } if *o == op))
                .count()
        };

        // AArch64 pressure-sensitive dispatch: profile & block-count thresholds + refinement.
        for (chain, calls, hdr, arm, hoist) in [
            (7, true, 0, 0, true),
            (8, false, 0, 0, true),
            (8, true, 0, 0, false),
            (8, true, 101, 50, false),
            (8, true, 101, 51, true),
            (8, true, 100, 50, true),
        ] {
            let (orig, m, _) = run_licm(&dispatch_loop(chain, calls), OptLevel::O3, |m| {
                m.decls.x86_64 = false;
                m.decls.aarch64 = true;
                let f = m.bodies.iter_mut().flatten().next().unwrap();
                f.pgo_block_counts.resize(f.blocks.len(), arm);
                f.pgo_block_counts[f.layout[1].index()] = hdr;
            });
            let f = body(&m, "f");
            assert_eq!((entry_binop(f, BinaryOp::Band), entry_binop(f, BinaryOp::Imul)), (if hoist { 4 } else { 0 }, 4), "{f}");
            interp_check_i64(&orig, &m, "f", &[&[0x50, -7, 0], &[0x50, -7, 1], &[0x50, -7, 4], &[0x50, -7, 17]]);
        }

        // x86-64 pressure-sensitive dispatch: level, opt_size, target, profile, and size gates.
        for (chain, calls, x86, level, opt_size, hot_profile, hoist) in [
            (9, true, true, OptLevel::O3, OptSize::None, false, false),
            (9, true, true, OptLevel::O3, OptSize::None, true, true),
            (9, true, true, OptLevel::O2, OptSize::None, false, true),
            (9, true, true, OptLevel::O3, OptSize::Size, false, true),
            (9, true, false, OptLevel::O3, OptSize::None, false, true),
            (3, true, true, OptLevel::O3, OptSize::None, false, true),
            (9, false, true, OptLevel::O3, OptSize::None, false, true),
        ] {
            let (_, m, changed) = run_licm(&dispatch_loop(chain, calls), level, |m| {
                m.decls.x86_64 = x86;
                let f = m.bodies.iter_mut().flatten().next().unwrap();
                f.opt_size = opt_size;
                if hot_profile {
                    f.pgo_block_counts.resize(f.blocks.len(), 1000);
                }
            });
            assert!(changed);
            let f = body(&m, "f");
            assert_eq!((entry_binop(f, BinaryOp::Band), entry_binop(f, BinaryOp::Imul)), (if hoist { 4 } else { 0 }, 4), "{f}");
        }
    }

    #[test]
    fn invariant_probe_metadata_load_replaces_its_base_only_on_entering_the_loop() {
        for (flags, prefix, body_inst, end, conditional, group, expected) in [
            ("notrap aligned", "", "", "return final_val", false, true, true),
            ("notrap aligned", "", "", "return final_val", false, false, false),
            ("notrap aligned volatile", "", "", "return final_val", false, true, false),
            ("aligned", "", "", "return final_val", false, true, false),
            ("notrap aligned", "fault = load.i64 obj+16", "", "return final_val", false, true, false),
            ("notrap aligned", "", "store result, obj+16", "return final_val", false, true, false),
            ("notrap aligned", "", "call @touch(i)", "return final_val", false, true, false),
            ("notrap aligned", "", "fence acquire", "return final_val", false, true, false),
            ("notrap aligned", "", "q = atomic_load.i64 relaxed obj", "return final_val", false, true, false),
            ("notrap aligned", "", "q = load.i64 volatile notrap obj+16", "return final_val", false, true, false),
            ("notrap aligned", "", "", "return base", false, true, false),
            ("notrap aligned", "", "", "return final_val", true, true, false),
        ] {
            let group_load = if group { "group = load.v128 notrap ptr" } else { "" };
            let probe = format!("  {prefix}\n  ptr = load.i64 {flags} base\n  {group_load}\n  val = load.i64 notrap ptr\n  jump block3(val)\n");
            let header = if conditional {
                format!("block2(i: i64):\n  brif i, block6, block3(zero)\nblock6:\n{probe}")
            } else {
                format!("block2(i: i64):\n{probe}")
            };
            let src = format!(
                "decl @touch(i64) import\nfunc @f(i64, i64) -> i64 export {{\n\
                 block0(obj: i64, n: i64):\n  base = load.i64 notrap obj\n  zero = iconst.i64 0\n  brif n, block1, block5\n\
                 block1:\n  len = load.i64 notrap aligned base+8\n  jump block2(zero)\n\
                 {header}\
                 block3(result: i64):\n  {body_inst}\n  one = iconst.i64 1\n  next = iadd i, one\n  done = icmp uge next, len\n  brif done, block4(result), block2(next)\n\
                 block4(final_val: i64):\n  {end}\n\
                 block5:\n  return zero\n}}\n"
            );
            let (orig, m, _) = run_licm(&src, OptLevel::O3, |m| m.decls.x86_64 = true);
            let f0 = body(&orig, "f");
            let entry = f0.entry_block().unwrap();
            let load = f0
                .layout_insts()
                .find_map(|(_, i)| {
                    if let InstData::Load { offset: 0, addr, .. } = *f0.inst(i)
                        && f0.value_inst(addr).is_some_and(|d| matches!(f0.inst(d), InstData::Load { .. }))
                        && f0.block_insts(entry).iter().any(|&d| f0.value_inst(addr) == Some(d))
                    {
                        Some(i)
                    } else {
                        None
                    }
                })
                .unwrap();
            let f1 = body(&m, "f");
            assert_eq!(f1.block_insts(f1.layout[1]).contains(&load), expected, "{src}\n{f1}");
            assert!(!f1.block_insts(f1.entry_block().unwrap()).contains(&load), "zero-trip path must not read base: {f1}");
        }
    }

    #[test]
    fn plain_stack_load_hoisting_checks_clobbers_bounds_and_pressure() {
        for (offset, store_offset, flags, escape, in_loop_call, expected) in [
            (8, 12, "", "", "", vec![8]),
            (8, 10, "", "", "", vec![16]),
            (8, 12, "volatile", "", "", vec![16]),
            (9, 4, "aligned", "", "", vec![16]),
            (22, 12, "", "", "", vec![16]),
            (8, 12, "", "call @escape(v2)", "", vec![]),
            (8, 12, "", "", "call @work()", vec![]),
        ] {
            let src = format!(
                "decl @escape(i64) import\ndecl @work() import\nfunc @f(i64, i32) -> i32, i32 export {{\n  ss0 = slot 24 align 8\n\
                 block0(v0: i64, v1: i32):\n  v2 = stack_addr ss0\n  store v1, v2+8\n  store v1, v2+16\n  v3 = iconst.i64 0\n  jump block1(v3)\n\
                 block1(v4: i64):\n  v5 = load.i32 {flags} v2+{offset}\n  v6 = load.i32 v2+16\n  v7 = icmp eq v4, v0\n  brif v7, block3, block2\n\
                 block2:\n  {in_loop_call}\n  store v5, v2+{store_offset}\n  v8 = iconst.i64 1\n  v9 = iadd v4, v8\n  jump block1(v9)\n\
                 block3:\n  {escape}\n  return v5, v6\n}}\n"
            );
            let (_, m, _) = run_licm(&src, OptLevel::O3, |_| {});
            assert_eq!(entry_load_offsets(body(&m, "f")), expected, "{src}");
        }
    }

    /// Speculating a conditional `bool` load into the preheader must drop `bool`.
    #[test]
    fn hoisted_conditional_bool_load_drops_its_range() {
        let src = "func @f(i64, i64) -> i64 export {\n  ro_args 0 3\n  deref_args 0 3\n\
            block0(v0: i64, v1: i64):\n  v2 = iconst.i64 0\n  z8 = iconst.i8 0\n  jump block1(v2)\n\
            block1(v3: i64):\n  v4 = icmp eq v3, v1\n  brif v4, block4(z8), block2\n\
            block2:\n  v5 = load.i8 notrap readonly scoped v0\n  v6 = iconst.i8 7\n  v7 = icmp eq v5, v6\n  v8 = iconst.i64 1\n  v9 = iadd v3, v8\n  brif v7, block3, block1(v9)\n\
            block3:\n  v10 = load.i8 notrap readonly scoped bool v0+2\n  v11 = iconst.i8 0\n  v12 = icmp ne v10, v11\n  brif v12, block4(v10), block1(v9)\n\
            block4(r: i8):\n  v13 = uext.i64 r\n  return v13\n}\n";
        let (_, m, changed) = run_licm(src, OptLevel::O2, |_| {});
        assert!(changed);
        let ir = text(&m, "f");
        let preheader = ir.split("block1(").next().unwrap();
        assert!(preheader.contains("v0+2") && !preheader.contains("bool"), "{ir}");
    }

    /// Both plain (`deref_args`) and `readonly notrap` loads must stay below
    /// acquire/seqcst atomic loads and fences, while relaxed atomics do not block.
    #[test]
    fn loads_respect_sync_barriers() {
        for (attr, load_flags, barrier, hoisted) in [
            ("  deref_args 0 8\n", "", "v2 = atomic_load.i8 acquire v1", false),
            ("  deref_args 0 8\n", "", "v2 = atomic_load.i8 seqcst v1", false),
            ("  deref_args 0 8\n", "", "fence acquire", false),
            ("  deref_args 0 8\n", "", "fence seqcst", false),
            ("  deref_args 0 8\n", "", "v2 = atomic_load.i8 relaxed v1", true),
            ("  deref_args 0 8\n", "", "", true),
            ("", "notrap readonly ", "v2 = atomic_load.i8 acquire v1", false),
            ("", "notrap readonly ", "fence acquire", false),
            ("", "notrap readonly ", "", true),
        ] {
            let src = format!(
                "func @f(i64, i64) -> i64 export {{\n{attr}\
                 block0(v0: i64, v1: i64):\n  jump block1\n\
                 block1:\n  {barrier}\n  v3 = load.i64 {load_flags}v0\n  v4 = iconst.i64 0\n  v5 = icmp ne v3, v4\n  brif v5, block2, block1\n\
                 block2:\n  return v3\n}}\n"
            );
            let (_, m, _) = run_licm(&src, OptLevel::O3, |_| {});
            assert_eq!(!entry_load_offsets(body(&m, "f")).is_empty(), hoisted, "{}", text(&m, "f"));
        }
    }

    /// Disjoint stack slots hoist past dynamic stores to another slot, and a
    /// private stack slot hoists across an interprocedurally read-only call.
    #[test]
    fn stack_slot_aliasing_and_readonly_call() {
        let lto_src = "decl @init_world(i64) import\ndecl @pick_weight(i64) import\ndecl @finish_world(i64) import\n\
            func @f(i64) -> i64 export {\n  ss0 = slot 256 align 8\n  ss1 = slot 16 align 2\n\
            block0(n: i64):\n  world = stack_addr ss0\n  weights = stack_addr ss1\n  call @init_world(world)\n  z = iconst.i64 0\n  jump block1(z, z)\n\
            block1(j: i64, acc: i64):\n  c = icmp ult j, n\n  brif c, block2, block3\n\
            block2:\n  ptr = load.i64 notrap stack world+152\n  len = load.i64 notrap stack world+160\n  k1 = iconst.i64 1\n  off = ishl j, k1\n  waddr = iadd weights, off\n  wval = trunc.i16 len\n  store wval, waddr\n  s = iadd ptr, len\n  nacc = iadd acc, s\n  jn = iadd j, k1\n  jump block1(jn, nacc)\n\
            block3:\n  call @pick_weight(weights)\n  call @finish_world(world)\n  return acc\n}\n";
        let (_, m, changed) = run_licm(lto_src, OptLevel::O3, |_| {});
        assert!(changed);
        assert_eq!(entry_load_offsets(body(&m, "f")), vec![152, 160], "{}", text(&m, "f"));

        let ro_call_src = "data @g local data align 8 zero 8\n\
            func @reader(i64) -> i64 local {\nblock0(v0: i64):\n  p = symbol_addr @g\n  x = load.i64 p\n  return x\n}\n\
            func @f(i64) -> i64 export {\n  ss0 = slot 16 align 8\n\
            block0(v0: i64):\n  sa = stack_addr ss0\n  v = iconst.i64 7\n  store v, sa\n  z = iconst.i64 0\n  jump block1(z, z)\n\
            block1(i: i64, acc: i64):\n  w = load.i64 sa\n  c = icmp ult i, v0\n  brif c, block2, block3\n\
            block2:\n  r = call @reader(v0)\n  s = iadd w, r\n  acc2 = iadd acc, s\n  one = iconst.i64 1\n  ni = iadd i, one\n  jump block1(ni, acc2)\n\
            block3:\n  return acc\n}\n";
        let mut m2 = parse(ro_call_src);
        let table = crate::fnattr::solve_module(&m2.bodies, &m2.decls).unwrap();
        let id = m2.decls.func_by_name("f").unwrap();
        let decls = m2.decls.clone();
        let cx = PassCtx {
            decls: &decls,
            level: OptLevel::O3,
            attrs: Some(crate::fnattr::AttrView { table: &table, hidden: None }),
        };
        assert!(licm(m2.bodies[id.index()].as_mut().unwrap(), &cx));
        verify_module(&m2).unwrap();
        assert_eq!(entry_load_offsets(body(&m2, "f")).len(), 1, "{}", text(&m2, "f"));
    }

    #[test]
    fn readonly_notrap_loads_require_guaranteed_execution_or_proven_bounds() {
        let rodata = |decl: &str, load_expr: &str| {
            format!(
                "{decl}\nfunc @f(i64) -> i64 export {{\n\
                 block0(v0: i64):\n  p = symbol_addr @tbl\n  jump block1\n\
                 block1:\n  brif v0, block2, block3\n\
                 block2:\n  v1 = {load_expr}\n  brif v1, block1, block3\n\
                 block3:\n  z = iconst.i64 0\n  return z\n}}\n"
            )
        };
        let cases: Vec<(&str, String, bool)> = vec![
            (
                "infinite_loop_guarded_vtable_after_call",
                "decl @maybe_stop() import\ndecl @sink(i64) import\nfunc @f(i64, i64) export {\n\
                 block0(v0: i64, v1: i64):\n  jump block1\n\
                 block1:\n  call @maybe_stop()\n  brif v0, block2, block1\n\
                 block2:\n  v2 = load.i64 notrap aligned readonly v1+24\n  call @sink(v2)\n  jump block1\n}\n"
                    .into(),
                false,
            ),
            (
                "infinite_loop_conditional_without_call",
                "func @f(i64, i64) export {\nblock0(v0: i64, v1: i64):\n  jump block1\n\
                 block1:\n  brif v0, block2, block1\n\
                 block2:\n  v2 = load.i64 notrap readonly v1\n  brif v2, block1, block1\n}\n"
                    .into(),
                false,
            ),
            (
                "exiting_loop_load_after_call_in_header",
                "decl @maybe_stop() import\nfunc @f(i64, i64) -> i64 export {\nblock0(v0: i64, v1: i64):\n  jump block1\n\
                 block1:\n  call @maybe_stop()\n  v2 = load.i64 notrap readonly v1\n  brif v0, block2, block1\n\
                 block2:\n  return v2\n}\n"
                    .into(),
                false,
            ),
            (
                "load_after_inner_loop_that_may_diverge",
                "func @f(i64, i64) -> i64 export {\nblock0(v0: i64, v1: i64):\n  jump block1\n\
                 block1:\n  jump block2\nblock2:\n  brif v0, block2, block3\n\
                 block3:\n  v2 = load.i64 notrap readonly v1\n  brif v2, block4, block1\nblock4:\n  return v2\n}\n"
                    .into(),
                false,
            ),
            (
                "conditional_oob_rodata",
                rodata(r#"data @tbl local rodata align 8 = "\01\00\00\00\00\00\00\00""#, "load.i64 notrap readonly p+8"),
                false,
            ),
            (
                "header_load_before_call_hoists",
                "decl @maybe_stop() import\nfunc @f(i64, i64) -> i64 export {\nblock0(v0: i64, v1: i64):\n  jump block1\n\
                 block1:\n  v2 = load.i64 notrap readonly v1\n  call @maybe_stop()\n  brif v0, block2, block1\n\
                 block2:\n  return v2\n}\n"
                    .into(),
                true,
            ),
            (
                "pure_diamond_merge_load_hoists",
                "func @f(i64, i64) -> i64 export {\nblock0(v0: i64, v1: i64):\n  jump block1\n\
                 block1:\n  brif v0, block2, block3\nblock2:\n  k1 = iconst.i64 1\n  jump block4(k1)\n\
                 block3:\n  k2 = iconst.i64 2\n  jump block4(k2)\n\
                 block4(v2: i64):\n  v3 = load.i64 notrap readonly v1\n  v4 = iadd v2, v3\n  brif v4, block5, block1\n\
                 block5:\n  return v4\n}\n"
                    .into(),
                true,
            ),
            (
                "conditional_weak_rodata",
                rodata(r#"data @tbl weak rodata align 8 = "\2a\00\00\00\00\00\00\00""#, "load.i64 notrap aligned readonly p"),
                false,
            ),
            (
                "conditional_in_bounds_rodata",
                rodata(r#"data @tbl local rodata align 8 = "\2a\00\00\00\00\00\00\00""#, "load.i64 notrap aligned readonly p"),
                true,
            ),
        ];
        for (name, src, expect_hoisted) in cases {
            let (_, m, _) = run_licm(&src, OptLevel::O3, |_| {});
            assert_eq!(!entry_load_offsets(body(&m, "f")).is_empty(), expect_hoisted, "{name}:\n{}", text(&m, "f"));
        }
    }

    #[test]
    fn an_unwind_edge_keeps_its_landing_pad() {
        let src = "decl @g() import\nfunc @f(i64) -> i64 export {\n  ss0 = slot 8 align 8\n\
            block0(v0: i64):\n  sp = stack_addr ss0\n  store notrap v0, sp\n  call @g()\n  invoke block4, unwind block1\n\
            block1:\n  pad = landingpad\n  v = load.i64 notrap readonly sp\n  brif v, block2, block3\n\
            block2:\n  jump block1\nblock3:\n  return v\nblock4:\n  return v0\n}\n";
        let (_, m, _) = run_licm(src, OptLevel::O3, |_| {});
        let f = body(&m, "f");
        let unwind = f
            .layout_insts()
            .find_map(|(_, i)| match *f.inst(i) {
                InstData::Invoke { unwind, .. } => Some(unwind.block),
                _ => None,
            })
            .unwrap();
        assert!(f.block_insts(unwind).iter().any(|&i| matches!(f.inst(i), InstData::LandingPad)), "{}", text(&m, "f"));
        assert!(f.block_insts(unwind).iter().any(|&i| matches!(f.inst(i), InstData::Load { .. })), "{}", text(&m, "f"));
    }

    #[test]
    fn pure_math_libcall_hoists_only_when_guaranteed_and_clean() {
        let loop_ir = |extra_decl: &str, entry_extra: &str, loop_extra: &str| {
            format!(
                "decl @tanf(f32) -> f32 import nounwind\n{extra_decl}\
                 func @f(f32, i64) -> f32 export {{\n\
                 block0(x: f32, n: i64):\n  {entry_extra}z = iconst.i64 0\n  acc0 = fconst.f32 0x0\n  jump block1(z, acc0)\n\
                 block1(i: i64, acc: f32):\n  g = call @tanf(x)\n  {loop_extra}acc1 = fadd acc, g\n  \
                   one = iconst.i64 1\n  i1 = iadd i, one\n  c = icmp ult i1, n\n  brif c, block1(i1, acc1), block2(acc1)\n\
                 block2(res: f32):\n  return res\n}}\n"
            )
        };
        let cond_ir = "decl @tanf(f32) -> f32 import nounwind\nfunc @f(f32, i64, i8) -> f32 export {\n\
            block0(x: f32, n: i64, cond: i8):\n  z = iconst.i64 0\n  acc0 = fconst.f32 0x0\n  jump block1(z, acc0)\n\
            block1(i: i64, acc: f32):\n  brif cond, block2, block3(acc)\n\
            block2:\n  g = call @tanf(x)\n  acc1 = fadd acc, g\n  jump block3(acc1)\n\
            block3(acc2: f32):\n  one = iconst.i64 1\n  i1 = iadd i, one\n  c = icmp ult i1, n\n  brif c, block1(i1, acc2), block4(acc2)\n\
            block4(res: f32):\n  return res\n}\n"
            .to_string();
        for (name, src, expect_hoisted) in [
            ("guaranteed", loop_ir("", "", ""), true),
            ("conditional", cond_ir, false),
            ("external_call", loop_ir("decl @bar() import nounwind\n", "", "call @bar()\n  "), false),
            ("fesetround", loop_ir("decl @fesetround(i32) -> i32 import nounwind\n", "m = iconst.i32 0\n  _r = call @fesetround(m)\n  ", ""), false),
        ] {
            let (_, m, _) = run_licm(&src, OptLevel::O3, |_| {});
            let f = body(&m, "f");
            let in_entry = f
                .block_insts(f.entry_block().unwrap())
                .iter()
                .any(|&i| matches!(*f.inst(i), InstData::Call { callee, .. } if m.decls.func(callee).name == "tanf"));
            assert_eq!(in_entry, expect_hoisted, "{name}:\n{}", text(&m, "f"));
        }
    }
}
