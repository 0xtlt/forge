//! Heap allocations that never leave the function: removed, or moved to
//! the stack.
//!
//! ```text
//! p = call __rust_alloc(40, 8)          s = stack_addr ss      (40 bytes)
//! brif p, ok, oom                       (folds: s is not null)
//! store x, p+8                     =>   store x, s+8
//! y = load p+8                          y = load s+8           (sroa: y = x)
//! call __rust_dealloc(p, 40, 8)         (removed)
//! ```
//! syn's speculative parsing builds an `Error` (a `Vec` of one message and
//! the message `String`) for every failed attempt and drops it at once;
//! `Rc`s and `Box`es of temporaries are the same. Rust lets a compiler
//! remove a matched allocation and deallocation, so when the pointer (through
//! `nonnull`, constant offsets and block parameters that only ever hold it)
//!
//! * is only loaded from, stored to, used by `memcpy`/`memmove`/`memset`,
//!   read by `memcmp`/`bcmp`, tested against null, handed to parameters a
//!   callee does not capture ([`crate::fnattr`]: it is then neither kept nor
//!   freed nor reallocated there), and passed to `__rust_dealloc`,
//!
//! the allocation is private to this activation of the function:
//!
//! * never read: the allocation, its writes and its deallocations are
//!   removed, whatever the size (a `String` built for an error message that
//!   is dropped unread). Here a block parameter may also hold a constant
//!   (the dangling pointer of the empty string): nothing is written or
//!   freed through that one in a program without undefined behavior;
//! * constant size of at most [`MAX_ONE`] bytes: it becomes a stack slot
//!   (at most [`MAX_TOTAL`] bytes per function, so frames of recursive
//!   parsers stay small). One slot is enough even in a loop: without a
//!   block parameter merging it with something else, a use always names the
//!   latest allocation, and the earlier ones are unreachable.
//!
//! Allocations that meet in a block parameter (the two `Error`s of a
//! constructor with two paths, dropped by one piece of code) are handled as
//! a group: removed together when none is read; given one slot when they
//! have the same size and no member is allocated while a pointer of the
//! group is still live.
//!
//! An allocation that is not freed on some path is promoted as well: the
//! pointer does not outlive the call, so the leak is not observable.
//! `__rust_realloc` is an unknown use: growable buffers are the matter of
//! [`crate::growbuf`].
//!
//! [`run_bounded`] does the same for an allocation whose size is only known
//! when the program runs (`vec![x; n]`), with both places to choose from:
//!
//! ```text
//!                                       brif size <= 1024, here, there
//! p = call __rust_alloc(size, 8)        here:  jump on(stack_addr ss)
//! brif p, on(p), oom               =>   there: p = call __rust_alloc(size, 8)
//!                                              brif p, on(p), oom
//! call __rust_dealloc(p, size, 8)       brif p == stack_addr ss, done, free
//! ```
//! The heap is used as before by a larger request, with its test for a
//! failed allocation. Only a pointer that is not the slot's is freed, on
//! every path: the test is on the pointer, so it holds in the cleanup after
//! a panic as well.

use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::{OptLevel, PassCtx};
use crate::fnattr::AttrView;
use crate::heapfwd::callee_is;
use crate::heapweb::{AllocKind, Uses, Web, alloc_call, freed_by, web_base};
use crate::util::*;

/// Largest allocation moved to the stack.
pub const MAX_ONE: u32 = 512;
/// Bytes of allocations moved to the stack per function.
pub const MAX_TOTAL: u32 = 4096;
/// Size of the slot for an allocation of a size not known here: what is
/// larger goes to the heap.
pub const BOUNDED_SLOT: u32 = 1024;
/// Such slots per function.
const BOUNDED_SLOTS: u32 = 2;
/// Allocations that may meet in one.
const BOUNDED_GROUP: usize = 4;
/// Their alignment, and the largest one a request may have.
const BOUNDED_ALIGN: u32 = 16;
/// Largest function that gets one.
const BOUNDED_FUNCTION: usize = 8000;

#[derive(Default)]
pub(crate) struct Users {
    head: Vec<usize>,
    entries: Vec<(Block, Inst, usize)>,
}

impl Users {
    pub(crate) fn get(&self, v: Value) -> impl Iterator<Item = (Block, Inst)> + '_ {
        let mut next = self.head[v.index()];
        std::iter::from_fn(move || {
            let &(b, i, tail) = self.entries.get(next)?;
            next = tail;
            Some((b, i))
        })
    }
}

#[derive(Default)]
struct Heap2StackScratch {
    users: Users,
    incoming: crate::util::IncomingEdges,
}

thread_local! {
    static H2S_SCRATCH: std::cell::RefCell<Heap2StackScratch> = std::cell::RefCell::new(Heap2StackScratch::default());
}

pub(crate) fn build_users(f: &Function, users: &mut Users) {
    users.head.clear();
    users.head.resize(f.values.len(), usize::MAX);
    users.entries.clear();
    let ptr_ty = f.ptr_ty();
    macro_rules! record {
        ($b:expr, $i:expr, $v:expr) => {{
            let raw = $v;
            if f.values[raw.index()].ty == ptr_ty {
                let rv = f.resolve(raw);
                let head = &mut users.head[rv.index()];
                if !matches!(users.entries.get(*head), Some(&(ub, ui, _)) if (ub, ui) == ($b, $i)) {
                    users.entries.push(($b, $i, *head));
                    *head = users.entries.len() - 1;
                }
            }
        }};
    }
    // Prepend in reverse layout order so each chain retains forward use order.
    for &b in f.layout.iter().rev() {
        for &i in f.block_insts(b).iter().rev() {
            match *f.inst(i) {
                InstData::Iconst { .. }
                | InstData::Fconst { .. }
                | InstData::Vconst { .. }
                | InstData::StackAddr { .. }
                | InstData::SymbolAddr { .. }
                | InstData::TlsAddr { .. }
                | InstData::Trap { .. }
                | InstData::LandingPad
                | InstData::Fence { .. }
                | InstData::VariadicStart
                | InstData::ReturnAddress => {}
                InstData::Unary { arg, .. }
                | InstData::Load { addr: arg, .. }
                | InstData::AtomicLoad { addr: arg, .. }
                | InstData::Splat { arg, .. } => record!(b, i, arg),
                InstData::Binary { args: [a, b2], .. }
                | InstData::Icmp { args: [a, b2], .. }
                | InstData::Fcmp { args: [a, b2], .. }
                | InstData::Overflow { args: [a, b2], .. }
                | InstData::Store { value: a, addr: b2, .. }
                | InstData::AtomicStore { value: a, addr: b2, .. } => {
                    record!(b, i, a);
                    record!(b, i, b2);
                }
                InstData::Select { cond, args: [a, b2] } => {
                    record!(b, i, cond);
                    record!(b, i, a);
                    record!(b, i, b2);
                }
                InstData::Call { args, .. } | InstData::Return { args } => {
                    for &v in f.list(args) {
                        record!(b, i, v);
                    }
                }
                _ => f.for_each_arg(i, |v| record!(b, i, v)),
            }
        }
    }
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    let mut changed = false;
    // A promoted buffer exposes what was stored in it (the message of the
    // error): clean up and look again.
    for _ in 0..3 {
        if !run_once(f, cx) {
            break;
        }
        changed = true;
        crate::run_passes(&["sroa", "instcombine", "cse", "dse", "dce", "cfg_simplify"], f, cx);
    }
    changed
}

pub(crate) fn run_once(f: &mut Function, cx: &PassCtx) -> bool {
    let mut allocs = SmallVec::<[(Block, Inst); 4]>::new();
    let mut has_dealloc = false;
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            let InstData::Call { callee, args } = *f.inst(i) else { continue };
            if args.len == 2 && f.num_results(i) == 1 && callee_is(cx.decls, callee, "__rust_alloc") {
                allocs.push((b, i));
            } else if !has_dealloc && args.len == 3 && f.num_results(i) == 0 && callee_is(cx.decls, callee, "__rust_dealloc") {
                has_dealloc = true;
            }
        }
    }
    if allocs.is_empty() || !has_dealloc {
        return false;
    }
    let mut sc = H2S_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    let mut built = false;
    let mut has_incoming = false;
    let mut changed = false;
    for (ab, ai) in allocs {
        // A previous rewrite may have promoted this allocation in a group.
        if changed && !f.block_insts(ab).contains(&ai) {
            continue;
        }
        if !built {
            build_users(f, &mut sc.users);
            built = true;
            has_incoming = false;
        }
        if try_one(f, cx, &sc.users, &mut sc.incoming, &mut has_incoming, ab, ai) {
            changed = true;
            built = false;
        }
    }
    if sc.users.entries.capacity() > 1 << 16 {
        sc.users.entries = Vec::new();
    }
    if sc.users.head.capacity() <= 1 << 16 && sc.users.entries.capacity() <= 1 << 16 && sc.incoming.capacity() <= 1 << 16 {
        let _ = H2S_SCRATCH.try_with(|s| *s.borrow_mut() = sc);
    }
    changed
}

fn try_one(f: &mut Function, cx: &PassCtx, us: &Users, incoming: &mut crate::util::IncomingEdges, has_incoming: &mut bool, ab: Block, ai: Inst) -> bool {
    let decls = cx.decls;
    let InstData::Call { args, .. } = *f.inst(ai) else { return false };
    let aargs: SmallVec<[Value; 2]> = f.list(args).iter().map(|&v| f.resolve(v)).collect();
    if aargs.len() != 2 || f.num_results(ai) != 1 {
        return false;
    }
    let p = f.first_result(ai);
    // The allocations handled together: (block, call, size, align).
    let mut group: Vec<(Block, Inst, Option<u128>, Option<u128>)> =
        vec![(ab, ai, iconst_of(f, aargs[0]).map(|(_, s)| s), iconst_of(f, aargs[1]).map(|(_, a)| a))];
    let mut params: Vec<(Value, Block)> = Vec::new();
    // Some param also holds a constant (the dangling pointer of an empty
    // `String`): fine for an allocation that is removed, not for a slot.
    let mut const_merge = false;
    // The pointer set, with the offset of each member from `p`: nonnull
    // views, constant offsets, and block params every incoming value of
    // which is one member (or the param itself).
    let mut set: FxHashMap<Value, i64> = Default::default();
    set.insert(p, 0);
    let mut work: Vec<Value> = vec![p];
    let mut cand: Vec<(Value, Block, usize)> = Vec::new();
    loop {
        while let Some(v) = work.pop() {
            let off = set[&v];
            for (_, i) in us.get(v) {
                match *f.inst(i) {
                    InstData::Unary { op: UnaryOp::NonNull, .. } => {
                        let r = f.first_result(i);
                        if set.insert(r, off).is_none() {
                            work.push(r);
                        }
                    }
                    InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                        let (x, y) = (f.resolve(x), f.resolve(y));
                        let k = if x == v { y } else { x };
                        let Some(k) = f.iconst_value(k) else { return false };
                        let Some(o) = off.checked_add(k) else { return false };
                        let r = f.first_result(i);
                        if set.insert(r, o).is_none() {
                            work.push(r);
                        }
                    }
                    ref d if d.is_terminator() => {
                        for e in 0..num_edges(f, i) {
                            let bc = edge(f, i, e);
                            for (k, &a) in f.list(bc.args).iter().enumerate() {
                                if f.resolve(a) == v {
                                    let pv = f.block_params(bc.block)[k];
                                    if !set.contains_key(&pv) && !cand.iter().any(|c| c.0 == pv) {
                                        cand.push((pv, bc.block, k));
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut grew = false;
        if !cand.is_empty() && !*has_incoming {
            incoming_edges_with_args_into(f, incoming);
            *has_incoming = true;
        }
        cand.retain(|&(pv, b, k)| {
            let mut off: Option<i64> = None;
            let mut with_const = false;
            let ok = incoming[b.index()].iter().all(|&(t, e)| {
                let a = f.resolve(f.list(edge(f, t, e as usize).args)[k]);
                if a == pv {
                    return true;
                }
                match set.get(&a) {
                    Some(&o) if off.is_none_or(|x| x == o) => {
                        off = Some(o);
                        true
                    }
                    Some(_) => false,
                    None => {
                        let k = iconst_of(f, a).is_some();
                        with_const |= k;
                        k
                    }
                }
            });
            match (ok, off) {
                (true, Some(o)) if i32::try_from(o).is_ok() => {
                    const_merge |= with_const;
                    set.insert(pv, o);
                    params.push((pv, b));
                    work.push(pv);
                    grew = true;
                    false
                }
                _ => true,
            }
        });
        if !grew {
            // A param also fed by another allocation: that one joins.
            for &(pv, b, k) in &cand {
                for &(t, e) in &incoming[b.index()] {
                    let mut a = f.resolve(f.list(edge(f, t, e as usize).args)[k]);
                    if a == pv || set.contains_key(&a) {
                        continue;
                    }
                    let root = loop {
                        match f.value_inst_data(a) {
                            Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) => a = f.resolve(arg),
                            Some(&InstData::Call { callee, args }) if callee_is(decls, callee, "__rust_alloc") && f.list(args).len() == 2 => break Some(a),
                            _ => break None,
                        }
                    };
                    let Some(root) = root else { return false };
                    if set.contains_key(&root) {
                        // Reached through a view of it that is not in the set yet.
                        continue;
                    }
                    let ri = f.value_inst(root).unwrap();
                    let Some(rb) = f.layout.iter().copied().find(|&x| f.block_insts(x).contains(&ri)) else { return false };
                    let InstData::Call { args, .. } = *f.inst(ri) else { unreachable!() };
                    let (sz, al) = (f.list(args)[0], f.list(args)[1]);
                    if group.len() >= 4 || f.num_results(ri) != 1 {
                        return false;
                    }
                    group.push((rb, ri, iconst_of(f, sz).map(|(_, s)| s), iconst_of(f, al).map(|(_, a)| a)));
                    set.insert(root, 0);
                    work.push(root);
                    grew = true;
                }
            }
        }
        if !grew {
            break;
        }
    }
    // The common size and alignment, if there is one.
    let size = group[0].2.filter(|_| group.iter().all(|g| g.2 == group[0].2));
    let align = group[0].3.filter(|_| group.iter().all(|g| g.3 == group[0].3));
    if !cand.is_empty() {
        // Merged with another pointer somewhere.
        return false;
    }
    // Classify every use.
    let in_set = |f: &Function, v: Value| set.contains_key(&f.resolve(v));
    let off_of = |f: &Function, v: Value| set.get(&f.resolve(v)).copied();
    let in_bounds = |o: i64, n: u64| size.is_none_or(|s| o >= 0 && (o as u128) + (n as u128) <= s);
    let mut read = false;
    let mut writes: Vec<(Block, Inst)> = Vec::new();
    let mut deallocs: Vec<(Block, Inst)> = Vec::new();
    let mut seen: Vec<(Block, Inst)> = Vec::new();
    for v in set.keys() {
        for u in us.get(*v) {
            if !seen.contains(&u) {
                seen.push(u);
            }
        }
    }
    // (Hash order above: sort for determinism of the removal order.)
    seen.sort_unstable_by_key(|&(b, i)| (b.index(), i.index()));
    for &(b, i) in &seen {
        if group.iter().any(|g| g.1 == i) {
            return false;
        }
        match *f.inst(i) {
            InstData::Unary { op: UnaryOp::NonNull, .. } | InstData::Binary { op: BinaryOp::Iadd, .. } => {}
            InstData::Load { flags, ty, addr, offset, .. } => {
                // A volatile access is observable however private the
                // allocation is: promoting it would drop or reorder it.
                if flags.contains(MemFlags::VOLATILE) {
                    return false;
                }
                // A derived offset can be near i64::MAX: a sum that does not
                // fit is outside every allocation, but must not wrap.
                let Some(o) = off_of(f, addr).and_then(|o| o.checked_add(offset as i64)) else {
                    return false;
                };
                if !in_bounds(o, ty.bytes() as u64) {
                    return false;
                }
                read = true;
            }
            InstData::Store { flags, value, addr, offset } => {
                // Same for a volatile store, even one that is never read:
                // the never-read case below removes the writes.
                if flags.contains(MemFlags::VOLATILE) || in_set(f, value) {
                    return false;
                }
                let Some(o) = off_of(f, addr).and_then(|o| o.checked_add(offset as i64)) else {
                    return false;
                };
                if !in_bounds(o, f.value_type(value).bytes() as u64) {
                    return false;
                }
                writes.push((b, i));
            }
            InstData::MemOp { kind, args: [dst, src, n] } => {
                if in_set(f, n) || (kind == MemOpKind::Set && in_set(f, src)) {
                    return false;
                }
                let len = iconst_of(f, n).map(|(_, n)| n as u64);
                for a in [dst, src] {
                    if let Some(o) = off_of(f, a)
                        && !in_bounds(o, len.unwrap_or(0))
                    {
                        return false;
                    }
                }
                if kind != MemOpKind::Set && in_set(f, src) {
                    read = true;
                }
                if in_set(f, dst) {
                    writes.push((b, i));
                }
            }
            InstData::Icmp { cc: IntCC::Eq | IntCC::Ne, args: [x, y] } => {
                // Only against null (folds once the pointer is known).
                let other = if in_set(f, x) { y } else { x };
                if in_set(f, other) || iconst_of(f, other).is_none_or(|(_, k)| k != 0) {
                    return false;
                }
            }
            InstData::Call { callee, args } => {
                let a: SmallVec<[Value; 4]> = f.list(args).iter().copied().collect();
                if callee_is(decls, callee, "__rust_dealloc") {
                    if a.len() != 3 || off_of(f, a[0]) != Some(0) || a[1..].iter().any(|&v| in_set(f, v)) {
                        return false;
                    }
                    deallocs.push((b, i));
                } else if is_mem_compare(decls, callee) {
                    if a.len() != 3 || in_set(f, a[2]) {
                        return false;
                    }
                    read = true;
                } else {
                    let Some(s) = crate::fnattr::summary_of(cx, callee) else { return false };
                    for (k, &v) in a.iter().enumerate() {
                        if in_set(f, v) && (!s.arg_nocapture(k) || (s.arg_null_tested(k) && off_of(f, v) != Some(0))) {
                            return false;
                        }
                    }
                    read = true;
                }
            }
            InstData::Brif { cond, .. } => {
                // A null test; the edges may pass the pointer on to params
                // of the set (everything else was left in `cand`).
                let _ = cond;
            }
            // (An `invoke` only passes the pointer on, like a jump: its
            // call is a use of its own.)
            InstData::Jump { .. } | InstData::Invoke { .. } => {}
            _ => return false,
        }
    }
    let ty = f.value_type(p);
    let slot = if !read {
        // Never read: drop the writes too; what is left of the pointers
        // are null tests, and they are not null.
        for &(b, i) in &writes {
            f.blocks[b.index()].insts.retain(|&x| x != i);
        }
        None
    } else {
        if const_merge {
            return false;
        }
        let (Some(size), Some(align)) = (size, align) else { return false };
        if size == 0 || size > MAX_ONE as u128 || align > 16 || !align.is_power_of_two() {
            return false;
        }
        let size = size as u32;
        if f.heap_promoted + size > MAX_TOTAL {
            return false;
        }
        if group.len() > 1 && !group_is_exclusive(f, us, &set, &params, &group) {
            return false;
        }
        f.heap_promoted += size;
        Some(f.create_stack_slot(size, (align as u32).max(8)))
    };
    for &(gb, gi, _, galign) in &group {
        let at = f.block_insts(gb).iter().position(|&x| x == gi).unwrap();
        let shim = (at > 0)
            .then(|| f.block_insts(gb)[at - 1])
            .filter(|&x| matches!(*f.inst(x), InstData::Call { callee, args } if f.list(args).is_empty() && callee_is(decls, callee, "__rust_no_alloc_shim_is_unstable_v2")));
        let (ni, nv) = match slot {
            Some(slot) => make1(f, InstData::StackAddr { slot, offset: 0 }, ty),
            None => {
                let Some(c) = make_const(f, ty, galign.filter(|&a| a != 0).unwrap_or(1)) else { return false };
                c
            }
        };
        f.blocks[gb.index()].insts[at] = ni;
        f.blocks[gb.index()].insts.retain(|&x| Some(x) != shim);
        let gp = f.first_result(gi);
        f.replace_uses(gp, nv);
    }
    if let Some(slot) = slot {
        // The params are the slot too (at their offset).
        for &(pv, pb) in &params {
            let (ni, nv) = make1(f, InstData::StackAddr { slot, offset: set[&pv] as i32 }, ty);
            f.blocks[pb.index()].insts.insert(0, ni);
            f.replace_uses(pv, nv);
        }
        // ... and no longer params: an aliased value must not stay in the
        // param list of its block (invalid IR), and the edges would keep
        // passing the address on (an escape, for `sroa`).
        let mut done: SmallVec<[Block; 2]> = SmallVec::new();
        for &(_, pb) in &params {
            if done.contains(&pb) {
                continue;
            }
            done.push(pb);
            let keep: SmallVec<[bool; 8]> = f.block_params(pb).iter().map(|v| !params.iter().any(|p| p.0 == *v)).collect();
            let inc: SmallVec<[(Inst, u32); 4]> = incoming[pb.index()].iter().copied().collect();
            remove_block_params(f, pb, &keep, &inc);
        }
    }
    for (b, i) in deallocs {
        f.blocks[b.index()].insts.retain(|&x| x != i);
    }
    resolve_aliases(f);
    true
}

/// No allocation of the group runs while a pointer of the group may still
/// be used: one slot can then hold whichever of them was made last.
fn group_is_exclusive(f: &Function, us: &Users, set: &FxHashMap<Value, i64>, params: &[(Value, Block)], group: &[(Block, Inst, Option<u128>, Option<u128>)]) -> bool {
    let allocs: SmallVec<[Inst; 4]> = group.iter().map(|g| g.1).collect();
    made_while_dead(f, set.keys().copied(), |v| us.get(v), params, &allocs)
}

/// None of `allocs` runs while one of `members`, the pointers into what they
/// made before (`params`: those that are block parameters), may still be
/// used.
fn made_while_dead<'a, I: Iterator<Item = (Block, Inst)> + 'a>(
    f: &Function,
    members: impl Iterator<Item = Value>,
    uses: impl Fn(Value) -> I,
    params: &[(Value, Block)],
    allocs: &[Inst],
) -> bool {
    let ana = crate::util::analyses(f);
    let cfg = &ana.cfg;
    let mut pos: FxHashMap<Inst, (Block, usize)> = Default::default();
    for &b in &f.layout {
        for (k, &i) in f.block_insts(b).iter().enumerate() {
            pos.insert(i, (b, k));
        }
    }
    let allocs: SmallVec<[(Block, usize); 4]> = allocs.iter().map(|i| pos[i]).collect();
    for v in members {
        // Definition point: after instruction `dk` of `db` (params: before
        // everything, encoded as position 0 with `param` set).
        let (db, dk, param) = match f.value_inst(v) {
            Some(i) => match pos.get(&i) {
                Some(&(b, k)) => (b, k, false),
                None => return false,
            },
            None => match params.iter().find(|p| p.0 == v) {
                Some(&(_, b)) => (b, 0, true),
                None => return false,
            },
        };
        let after_def = |k: usize| param || k > dk;
        let mut live_in = vec![false; f.blocks.len()];
        let mut live_out_def = false;
        let mut last_use_in_def = None::<usize>;
        let mut work: Vec<Block> = Vec::new();
        for (ub, ui) in uses(v) {
            let Some(&(_, uk)) = pos.get(&ui) else { return false };
            if ub == db && after_def(uk) {
                last_use_in_def = Some(last_use_in_def.map_or(uk, |x: usize| x.max(uk)));
            } else if !live_in[ub.index()] {
                live_in[ub.index()] = true;
                work.push(ub);
            }
        }
        while let Some(b) = work.pop() {
            for &p in cfg.preds(b) {
                if p == db {
                    live_out_def = true;
                } else if !live_in[p.index()] {
                    live_in[p.index()] = true;
                    work.push(p);
                }
            }
        }
        if live_in[db.index()] {
            // Live around a loop into its own definition: not strict SSA.
            return false;
        }
        for &(xb, xk) in &allocs {
            if xb != db {
                if live_in[xb.index()] {
                    return false;
                }
            } else if after_def(xk) && (live_out_def || last_use_in_def.is_some_and(|u| u > xk)) {
                return false;
            }
        }
    }
    true
}

/// libc `memcmp`/`bcmp`: read their two pointers, keep neither.
pub(crate) fn is_mem_compare(decls: &ModuleDecls, callee: FuncId) -> bool {
    callee_is(decls, callee, "memcmp") || callee_is(decls, callee, "bcmp")
}

/// What runs on a function that got a slot. (No `instcombine`: it would take
/// back what the last passes made of the loops, such as the old value of a
/// counter computed from the new one to save a copy.)
const BOUNDED_CLEANUP: &[&str] = &["cfg_simplify", "dce", "layout", "compact"];

/// The functions of `m` that may be called while they run: through calls
/// among the bodies at hand, or from code that is not (an indirect call, a
/// function of another object) by one whose address somebody took.
fn reentrant(m: &Module) -> Vec<bool> {
    let nf = m.decls.funcs.len();
    let outside = FuncId::new(nf);
    let mut calls: Vec<Vec<FuncId>> = vec![Vec::new(); nf + 1];
    let mut taken = vec![false; nf];
    let mut itself = vec![false; nf];
    // What has no reason to call back.
    let quiet = |g: FuncId| {
        let d = m.decls.func(g);
        let allocator = ["__rust_alloc", "__rust_alloc_zeroed", "__rust_realloc", "__rust_dealloc", "__rust_no_alloc_shim_is_unstable_v2"];
        d.noreturn
            || allocator.iter().any(|name| callee_is(&m.decls, g, name))
            || is_mem_compare(&m.decls, g)
            || is_backend_intrinsic(d)
            || is_pure_math_libcall(&m.decls, g)
            || matches!(d.name.as_str(), "memcpy" | "memmove" | "memset" | "strlen" | "_Unwind_Resume")
    };
    for (g, f) in m.bodies.iter().enumerate().filter_map(|(g, b)| Some((g, b.as_ref()?))) {
        // The C `main` hands the program's own to the runtime, which calls
        // it once.
        let start = m.decls.funcs[g].name == "main";
        let mut leaves = false;
        for (_, i) in f.layout_insts() {
            match *f.inst(i) {
                InstData::Call { callee, .. } if m.bodies.get(callee.index()).is_some_and(Option::is_some) => {
                    itself[g] |= callee.index() == g;
                    calls[g].push(callee);
                }
                InstData::Call { callee, .. } => leaves |= !quiet(callee),
                InstData::CallIndirect { .. } => leaves = true,
                InstData::SymbolAddr { sym: Symbol::Func(t), .. } if !start => taken[t.index()] = true,
                _ => {}
            }
        }
        if leaves {
            calls[g].push(outside);
        }
        calls[g].sort_unstable();
        calls[g].dedup();
    }
    for r in m.decls.datas.iter().flat_map(|d| &d.relocs) {
        if let Symbol::Func(t) = r.target {
            taken[t.index()] = true;
        }
    }
    calls[nf] = (0..nf).filter(|&g| taken[g]).map(FuncId::new).collect();
    let family = crate::inline::sccs(nf + 1, &calls);
    let mut size = vec![0u32; nf + 1];
    family.iter().for_each(|&c| size[c as usize] += 1);
    (0..nf).map(|g| itself[g] || size[family[g] as usize] > 1).collect()
}

/// [`run_bounded`] on the functions of `m` that cannot be entered again
/// before they return: each level of a recursion would pay for the slot.
/// Runs when the loops are done: what fills the buffer and reads it was
/// optimized for a block of its own, which it still is.
pub(crate) fn run_bounded_module(m: &mut Module, level: OptLevel, attrs: Option<AttrView<'_>>) {
    let wants = |f: &Function| crate::capped(level, f) >= OptLevel::O2 && f.opt_size == OptSize::None && has_bounded(f, &m.decls);
    let cands: Vec<usize> = m.bodies.iter().enumerate().filter(|(_, b)| b.as_ref().is_some_and(wants)).map(|(g, _)| g).collect();
    if cands.is_empty() {
        return;
    }
    let again = reentrant(m);
    let decls = &m.decls;
    for g in cands {
        if again[g] {
            continue;
        }
        let f = m.bodies[g].as_mut().expect("a body");
        let cx = PassCtx { decls, level: crate::capped(level, f), attrs };
        resolve_aliases(f);
        if run_bounded(f, &cx) {
            crate::run_passes(BOUNDED_CLEANUP, f, &cx);
        }
    }
}

/// Moves allocations of a size only known at run time to the stack when they
/// are small enough (see the module's comment).
fn run_bounded(f: &mut Function, cx: &PassCtx) -> bool {
    let mut changed = false;
    let mut tried: SmallVec<[Inst; 8]> = SmallVec::new();
    for _ in 0..BOUNDED_SLOTS {
        if f.heap_promoted + BOUNDED_SLOT > MAX_TOTAL || !bounded_once(f, cx, &mut tried) {
            break;
        }
        changed = true;
    }
    changed
}

/// Cheap test: `f` has an allocation for [`run_bounded`].
fn has_bounded(f: &Function, decls: &ModuleDecls) -> bool {
    f.layout_insts().any(|(b, i)| !f.blocks[b.index()].cold && is_bounded(f, decls, i))
}

fn is_bounded(f: &Function, decls: &ModuleDecls, i: Inst) -> bool {
    alloc_call(f, decls, i).is_some_and(|(kind, size, align)| {
        kind != AllocKind::Realloc
            && iconst_of(f, size).is_none()
            && iconst_of(f, align).is_none_or(|(_, a)| a.is_power_of_two() && a <= BOUNDED_ALIGN as u128)
    })
}

fn bounded_once(f: &mut Function, cx: &PassCtx, tried: &mut SmallVec<[Inst; 8]>) -> bool {
    if f.num_live_insts() > BOUNDED_FUNCTION {
        return false;
    }
    let cands: SmallVec<[Inst; 4]> =
        f.layout_insts().filter(|&(b, i)| !f.blocks[b.index()].cold && is_bounded(f, cx.decls, i) && !tried.contains(&i)).map(|(_, i)| i).collect();
    if cands.is_empty() {
        return false;
    }
    let uses = Uses::new(f);
    let incoming = incoming_edges(f);
    for i in cands {
        if tried.contains(&i) {
            continue;
        }
        tried.push(i);
        let is_root = |i: Inst| alloc_call(f, cx.decls, i).is_some();
        let Some(web) = Web::of(f, &uses, &incoming, f.first_result(i), &is_root) else { continue };
        // (`vec![x; n]` asks for zeroed memory when `x` is zero: two
        // allocations, of which one runs.)
        tried.extend(web.roots.iter().copied());
        if web.roots.len() > BOUNDED_GROUP || !web.roots.iter().all(|&r| is_bounded(f, cx.decls, r)) {
            continue;
        }
        let Some(frees) = private(f, cx, &uses, &web) else { continue };
        // Freed where it matters, and never made again while it is in use.
        if frees.iter().all(|&(b, _)| f.blocks[b.index()].cold)
            || !made_while_dead(f, web.order.iter().copied(), |v| uses.of(v).iter().copied(), &web.params, &web.roots)
        {
            continue;
        }
        let slot = f.create_stack_slot(BOUNDED_SLOT, BOUNDED_ALIGN);
        f.heap_promoted += BOUNDED_SLOT;
        for &r in &web.roots {
            split_alloc(f, cx.decls, r, slot);
        }
        for &(_, i) in &frees {
            free_unless_slot(f, cx.decls, i, slot);
        }
        return true;
    }
    false
}

/// The calls that free the allocations of `web`, if all that happens to them
/// is in sight: loads and stores through their pointers, comparisons of
/// these, and calls that do not keep them.
fn private(f: &Function, cx: &PassCtx, uses: &Uses, web: &Web) -> Option<Vec<(Block, Inst)>> {
    let decls = cx.decls;
    let mut frees: Vec<(Block, Inst)> = Vec::new();
    for &v in &web.order {
        for &(b, i) in uses.of(v) {
            match *f.inst(i) {
                InstData::Unary { op: UnaryOp::NonNull, .. } | InstData::Binary { op: BinaryOp::Iadd, .. } | InstData::Select { .. } | InstData::Icmp { .. } => {}
                // A difference of two offsets from the same base says nothing
                // about where they are.
                InstData::Binary { op: BinaryOp::Isub, args: [x, y] } => {
                    if web.is_distance(i) {
                        if web_base(f, web, x) != web_base(f, web, y) {
                            return None;
                        }
                    } else if web.has(f, y) {
                        return None;
                    }
                }
                InstData::Load { flags, .. } if !flags.contains(MemFlags::VOLATILE) => {}
                InstData::Store { flags, value, .. } if !flags.contains(MemFlags::VOLATILE) && !web.has(f, value) => {}
                InstData::MemOp { kind, args: [_, src, n] } if !web.has(f, n) && (kind != MemOpKind::Set || !web.has(f, src)) => {}
                InstData::Call { callee, args } => {
                    let a = f.list(args);
                    if let Some(p) = freed_by(f, decls, i) {
                        if p != v || a[1..].iter().any(|&x| web.has(f, x)) {
                            return None;
                        }
                        if !frees.contains(&(b, i)) {
                            frees.push((b, i));
                        }
                    } else if is_mem_compare(decls, callee) {
                        if a.len() != 3 || web.has(f, a[2]) {
                            return None;
                        }
                    } else {
                        let s = crate::fnattr::summary_of(cx, callee)?;
                        let keeps = |k: usize, x: Value| {
                            web.has(f, x) && (!s.arg_nocapture(k) || (s.arg_null_tested(k) && !web.roots.iter().any(|&r| f.resolve(x) == f.first_result(r))))
                        };
                        if is_musttail_call(f, decls, i) || a.iter().enumerate().any(|(k, &x)| keeps(k, x)) {
                            return None;
                        }
                    }
                }
                InstData::Brif { .. } | InstData::Jump { .. } | InstData::Invoke { .. } => {}
                InstData::Switch { arg, .. } if !web.has(f, arg) => {}
                _ => return None,
            }
        }
    }
    Some(frees)
}

/// Takes small requests of the allocation `i` from `slot`.
fn split_alloc(f: &mut Function, decls: &ModuleDecls, i: Inst, slot: StackSlot) {
    let (b, at) = place_of(f, i);
    let ptr_ty = f.ptr_ty();
    let (kind, size, align) = alloc_call(f, decls, i).expect("an allocation");
    let p = f.first_result(i);
    let tested = null_test(f, &Uses::new(f), b, at, p);
    let rest: Vec<Inst> = f.blocks[b.index()].insts.split_off(at + 1);
    f.blocks[b.index()].insts.pop();
    let here = new_arm_of(f, b);
    let there = new_arm_of(f, b);
    // Small enough?
    let (li, limit) = make_const(f, ptr_ty, BOUNDED_SLOT as u128).expect("a pointer-sized constant");
    let (ci, mut small) = make1(f, InstData::Icmp { cc: IntCC::Ule, args: [size, limit] }, Type::I8);
    let mut head: SmallVec<[Inst; 6]> = SmallVec::from_slice(&[li, ci]);
    if iconst_of(f, align).is_none() {
        let (li, limit) = make_const(f, ptr_ty, BOUNDED_ALIGN as u128).expect("a pointer-sized constant");
        let (ci, fits) = make1(f, InstData::Icmp { cc: IntCC::Ule, args: [align, limit] }, Type::I8);
        let (ai, both) = make1(f, InstData::Binary { op: BinaryOp::Band, args: [small, fits] }, Type::I8);
        head.extend([li, ci, ai]);
        small = both;
    }
    let (then_dest, else_dest) = (f.block_call(here, &[]), f.block_call(there, &[]));
    head.push(f.make_inst(InstData::Brif { cond: small, then_dest, else_dest }, &[]));
    for &x in &head {
        f.copy_loc(i, x);
    }
    f.blocks[b.index()].insts.extend(head);
    // The slot, with the bytes asked for cleared.
    let (si, s) = make1(f, InstData::StackAddr { slot, offset: 0 }, ptr_ty);
    f.append_inst(here, si);
    if kind == AllocKind::Zeroed {
        let (zi, zero) = make_const(f, Type::I8, 0).expect("a constant");
        let set = f.make_inst(InstData::MemOp { kind: MemOpKind::Set, args: [s, zero, size] }, &[]);
        f.copy_loc(i, set);
        f.append_inst(here, zi);
        f.append_inst(here, set);
    }
    // The heap, as before. The two meet behind the test for a failed
    // allocation when that is what comes next: the slot needs none.
    f.append_inst(there, i);
    let mut placed: SmallVec<[Block; 3]> = SmallVec::from_slice(&[here, there]);
    let (on, mut vals, used) = match tested {
        Some((t, used)) => {
            let to = edge(f, t, 0);
            f.append_inst(there, t);
            let vals: SmallVec<[Value; 4]> = f.list(to.args).iter().map(|&v| f.resolve(v)).collect();
            (to.block, vals, used)
        }
        None => {
            let on = new_block_like(f, b);
            placed.push(on);
            f.blocks[on.index()].insts = rest;
            let dest = f.block_call(on, &[]);
            let jump = f.make_inst(InstData::Jump { dest }, &[]);
            f.append_inst(there, jump);
            (on, SmallVec::new(), true)
        }
    };
    place_after(f, b, &placed);
    for v in &mut vals {
        if *v == p {
            *v = s;
        }
    }
    if used {
        let last = *f.block_insts(there).last().expect("a branch");
        let q = f.append_block_param(on, ptr_ty);
        replace_everywhere(f, p, q, last);
        append_edge_args(f, last, 0, &[p]);
        vals.push(s);
    }
    let dest = f.block_call(on, &vals);
    let jump = f.make_inst(InstData::Jump { dest }, &[]);
    f.append_inst(here, jump);
}

/// The block of the instruction `i` and its place there.
fn place_of(f: &Function, i: Inst) -> (Block, usize) {
    let at = |&b: &Block| f.block_insts(b).iter().position(|&x| x == i).map(|k| (b, k));
    f.layout.iter().find_map(at).expect("the instruction is in the function")
}

/// The branch that tests the allocation `p` at `at` in block `b` right after
/// it, and whether `p` is used anywhere else: only behind that test then,
/// where nothing but it leads.
fn null_test(f: &Function, uses: &Uses, b: Block, at: usize, p: Value) -> Option<(Inst, bool)> {
    let &[t] = &f.block_insts(b)[at + 1..] else { return None };
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) else { return None };
    if f.resolve(cond) != p || then_dest.block == else_dest.block {
        return None;
    }
    if uses.of(p).iter().all(|&(_, u)| u == t) {
        return Some((t, false));
    }
    let ana = analyses_dom(f);
    let behind = ana.cfg.preds(then_dest.block) == [b] && uses.of(p).iter().all(|&(ub, u)| u == t || ana.dt().dominates(then_dest.block, ub));
    behind.then_some((t, true))
}

/// Frees with the call `i` only what is not in `slot`.
fn free_unless_slot(f: &mut Function, decls: &ModuleDecls, i: Inst, slot: StackSlot) {
    let (b, at) = place_of(f, i);
    let p = freed_by(f, decls, i).expect("a call that frees");
    let rest: Vec<Inst> = f.blocks[b.index()].insts.split_off(at + 1);
    f.blocks[b.index()].insts.pop();
    let free = new_arm_of(f, b);
    let on = new_block_like(f, b);
    let (si, s) = make1(f, InstData::StackAddr { slot, offset: 0 }, f.ptr_ty());
    let (ci, heap) = make1(f, InstData::Icmp { cc: IntCC::Ne, args: [p, s] }, Type::I8);
    let (then_dest, else_dest) = (f.block_call(free, &[]), f.block_call(on, &[]));
    let branch = f.make_inst(InstData::Brif { cond: heap, then_dest, else_dest }, &[]);
    for x in [si, ci, branch] {
        f.copy_loc(i, x);
        f.append_inst(b, x);
    }
    let dest = f.block_call(on, &[]);
    let jump = f.make_inst(InstData::Jump { dest }, &[]);
    f.append_inst(free, i);
    f.append_inst(free, jump);
    f.blocks[on.index()].insts = rest;
    place_after(f, b, &[free, on]);
}

fn place_after(f: &mut Function, b: Block, new: &[Block]) {
    let k = f.layout.iter().position(|&x| x == b).expect("the block is laid out");
    f.layout.splice(k + 1..k + 1, new.iter().copied());
    f.emit_order.clear();
}

/// Uses `new` for `old` in every instruction but `except`.
fn replace_everywhere(f: &mut Function, old: Value, new: Value, except: Inst) {
    for b in f.layout.clone() {
        for k in 0..f.blocks[b.index()].insts.len() {
            let i = f.blocks[b.index()].insts[k];
            if i != except {
                f.map_args(i, |v| if v == old { new } else { v });
            }
        }
    }
}

/// A block as cold, and as often run, as `b`.
fn new_block_like(f: &mut Function, b: Block) -> Block {
    let n = f.create_block();
    f.blocks[n.index()].cold = f.blocks[b.index()].cold;
    f.blocks[n.index()].pgo_trust = f.blocks[b.index()].pgo_trust;
    if !f.pgo_block_counts.is_empty() {
        let count = f.pgo_block_counts.get(b.index()).copied().unwrap_or(crate::pgo::PGO_COUNT_UNKNOWN);
        f.pgo_block_counts.resize(f.blocks.len(), crate::pgo::PGO_COUNT_UNKNOWN);
        f.pgo_block_counts[n.index()] = count;
    }
    n
}

/// A side of a branch made in `b`: as cold, but nothing counted how often
/// control takes it. With the whole count of `b` on it, `cfg_simplify` would
/// take that count from the other side when it duplicates the return behind
/// them, and leave 0 on the side that runs. `pgo::repair_block_counts` shares
/// the count of `b` out instead.
fn new_arm_of(f: &mut Function, b: Block) -> Block {
    let n = new_block_like(f, b);
    // A block that never ran has no side that did.
    if let Some(count) = f.pgo_block_counts.get_mut(n.index()).filter(|c| **c != 0) {
        *count = crate::pgo::PGO_COUNT_UNKNOWN;
        f.blocks[n.index()].pgo_trust = PgoTrust::Guess;
    }
    n
}

#[test]
fn new_blocks_keep_the_source_count_and_trust() {
    for trust in [PgoTrust::Exact, PgoTrust::Rounded, PgoTrust::Guess] {
        let mut f = Function::default();
        let b = f.append_block();
        f.pgo_block_counts.push(17);
        f.blocks[b.index()].pgo_trust = trust;
        let copy = new_block_like(&mut f, b);
        assert_eq!((f.pgo_block_counts[copy.index()], f.blocks[copy.index()].pgo_trust), (17, trust));
    }
}

#[test]
fn new_arms_do_not_claim_the_source_count() {
    use crate::pgo::PGO_COUNT_UNKNOWN;
    for (count, arm) in [
        (17, (PGO_COUNT_UNKNOWN, PgoTrust::Guess)),
        (0, (0, PgoTrust::Exact)),
    ] {
        let mut f = Function::default();
        let b = f.append_block();
        f.pgo_block_counts.push(count);
        let n = new_arm_of(&mut f, b);
        assert_eq!(
            (f.pgo_block_counts[n.index()], f.blocks[n.index()].pgo_trust),
            arm
        );
    }
    // Without a profile there is no count to leave open.
    let mut f = Function::default();
    let b = f.append_block();
    let n = new_arm_of(&mut f, b);
    assert!(f.pgo_block_counts.is_empty());
    assert_eq!(f.blocks[n.index()].pgo_trust, PgoTrust::Exact);
}
