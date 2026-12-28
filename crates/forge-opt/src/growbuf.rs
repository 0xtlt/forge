//! Growable buffers that never leave the function: their first bytes are
//! on the stack.
//!
//! ```text
//! let mut queue = VecDeque::new();      cap = 0, ptr = 8
//! loop { queue.push_back(x); .. }       if len == cap { call grow(&queue) }
//! ```
//! A small `Vec` made in a loop grows 4, 8, 16, 32 elements: an allocation
//! and three reallocations for a hundred bytes, once per iteration, and each
//! one costs more than the elements it holds. `heap2stack` leaves such a
//! buffer alone, as its size is not one constant.
//!
//! [`promote`] puts a one-block allocator of [`ROOM`] bytes in front of the
//! real one, private to this activation of the function:
//!
//! ```text
//! alloc(n)            n <= ROOM and the room is free: take the room
//!                     otherwise: __rust_alloc(n)
//! realloc(p, old, n)  p is the room, n <= ROOM: p
//!                     p is the room, n > ROOM: __rust_alloc(n), copy `old`
//!                         bytes, the room is free again
//!                     otherwise: __rust_realloc(p, old, n)
//! dealloc(p)          p is the room: it is free again
//!                     otherwise: __rust_dealloc(p)
//! ```
//! Whether the room is taken is a flag tested when the program runs. So two
//! buffers that are alive together, swapped, or leaked in a loop need no
//! proof: the second one is on the heap. What has to be known is that every
//! pointer that may name the room is freed and reallocated here, and that
//! none outlives the call ([`Web`]): a pointer of the web is only computed
//! on, loaded from, stored to, compared within the web or with null, and
//! handed to parameters the callee does not capture.
//!
//! The header of a `Vec` (capacity, pointer, length) is in memory as long as
//! a growth function takes its address. [`header_sites`] finds the headers
//! nothing else takes the address of; [`crate::inline`] copies the growth
//! functions there, whatever their hints say (they are `#[inline(never)]`
//! and cold), and keeps the copy only when all of its buffers were promoted.

use forge_ir::*;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use crate::PassCtx;
use crate::heap2stack::{MAX_TOTAL, Users, build_users, is_mem_compare};
use crate::heapfwd::callee_is;
use crate::util::*;

/// Bytes of a buffer kept on the stack: a `Vec<u64>` up to 64 elements.
pub const ROOM: u32 = 512;

/// What a call does with the address of a header it is given.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub(crate) enum Takes {
    /// Its body can be copied here, and reallocates.
    Grows,
    /// Its body can be copied here (a drop).
    Copies,
}

/// The calls to copy so that the headers of growable buffers can leave the
/// memory: by slot whose address only callees with a body to copy get, one
/// of which reallocates. Only of buffers made in a block of `hot`: what is
/// saved is a few calls of the allocator per buffer, however large it gets.
/// (A new `Vec` stores a dangling pointer, a constant that is not zero, or
/// the result of an allocation; `clear` stores a zero.)
pub(crate) fn header_sites(
    f: &Function,
    decls: &ModuleDecls,
    takes: &dyn Fn(FuncId) -> Option<Takes>,
    hot: &dyn Fn(Block) -> bool,
) -> Vec<(StackSlot, Vec<Inst>)> {
    let mut slot_of: FxHashMap<Value, StackSlot> = FxHashMap::default();
    let find = |slot_of: &FxHashMap<Value, StackSlot>, v: Value| slot_of.get(&f.resolve(v)).copied();
    // A definition can follow its uses in the layout: until nothing changes.
    loop {
        let before = slot_of.len();
        for (_, i) in f.layout_insts() {
            let slot = match *f.inst(i) {
                InstData::StackAddr { slot, .. } => Some(slot),
                InstData::Unary { op: UnaryOp::NonNull, arg, .. } => find(&slot_of, arg),
                InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => match (find(&slot_of, x), find(&slot_of, y)) {
                    (Some(s), None) if iconst_of(f, y).is_some() => Some(s),
                    (None, Some(s)) if iconst_of(f, x).is_some() => Some(s),
                    _ => None,
                },
                _ => None,
            };
            if let Some(s) = slot {
                slot_of.insert(f.first_result(i), s);
            }
        }
        if slot_of.len() == before {
            break;
        }
    }
    #[derive(Default, Clone)]
    struct Header {
        other: bool,
        grows: bool,
        made: bool,
        calls: Vec<Inst>,
    }
    let mut headers = vec![Header::default(); f.slots.len()];
    for (b, i) in f.layout_insts() {
        let escape = |headers: &mut Vec<Header>, v: Value| {
            if let Some(s) = find(&slot_of, v) {
                headers[s.index()].other = true;
            }
        };
        match *f.inst(i) {
            InstData::StackAddr { .. } | InstData::Lifetime { .. } | InstData::Load { .. } => {}
            InstData::Unary { op: UnaryOp::NonNull, .. } => {}
            InstData::Binary { op: BinaryOp::Iadd, .. } if slot_of.contains_key(&f.first_result(i)) => {}
            InstData::Store { value, addr, .. } => {
                escape(&mut headers, value);
                if let Some(s) = find(&slot_of, addr)
                    && !headers[s.index()].made
                    && new_buffer(f, decls, value)
                    && hot(b)
                {
                    headers[s.index()].made = true;
                }
            }
            InstData::MemOp { kind, args: [_, src, n] } => {
                if kind == MemOpKind::Set {
                    escape(&mut headers, src);
                }
                escape(&mut headers, n);
            }
            InstData::Call { callee, args } => {
                let kind = f.invoking_call(b).is_none_or(|c| c == i).then(|| takes(callee)).flatten();
                for &v in f.list(args) {
                    let Some(s) = find(&slot_of, v) else { continue };
                    let h = &mut headers[s.index()];
                    match kind {
                        Some(k) => {
                            h.grows |= k == Takes::Grows;
                            if h.calls.last() != Some(&i) {
                                h.calls.push(i);
                            }
                        }
                        None => h.other = true,
                    }
                }
            }
            _ => f.for_each_arg(i, |v| escape(&mut headers, v)),
        }
    }
    headers
        .into_iter()
        .enumerate()
        .filter(|(_, h)| !h.other && h.grows && h.made)
        .map(|(s, h)| (StackSlot::new(s), h.calls))
        .collect()
}

/// Whether `v` is the pointer of a buffer that is new: dangling (aligned, so
/// not zero) or just allocated.
fn new_buffer(f: &Function, decls: &ModuleDecls, v: Value) -> bool {
    let mut v = f.resolve(v);
    if f.value_type(v) != f.ptr_ty() {
        return false;
    }
    while let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(v) {
        v = f.resolve(arg);
    }
    match f.value_inst_data(v) {
        Some(&InstData::Iconst { imm, .. }) => imm > 0 && imm <= 16 && (imm as u64).is_power_of_two(),
        Some(&InstData::Call { callee, .. }) => callee_is(decls, callee, "__rust_alloc"),
        _ => false,
    }
}

/// The pointers that may name one block of memory, and the calls that make
/// and free it.
#[derive(Default)]
struct Web {
    allocs: Vec<(Block, Inst)>,
    zeroed: Vec<(Block, Inst)>,
    reallocs: Vec<(Block, Inst)>,
    frees: Vec<(Block, Inst)>,
}

/// Every pointer connected to the reallocation `seed`, and what is done with
/// them; `None` when one of them may come from or go anywhere else.
fn web_of(f: &Function, cx: &PassCtx, us: &Users, incoming: &IncomingEdges, seed: Inst) -> Option<Web> {
    let decls = cx.decls;
    let entry = f.entry_block()?;
    let mut set: FxHashSet<Value> = FxHashSet::default();
    // Values that must be pointers of the web, or constants.
    let mut need: Vec<Value> = vec![f.first_result(seed)];
    // Derived pointers met before what they are derived from.
    let mut later: Vec<Value> = Vec::new();
    let mut next = 0;
    let mut members: Vec<Value> = Vec::new();
    loop {
        while let Some(v) = need.pop() {
            let v = f.resolve(v);
            if set.contains(&v) || iconst_of(f, v).is_some() {
                continue;
            }
            match f.values[v.index()].def {
                ValueDef::Param(b, k) => {
                    if b == entry || incoming[b.index()].is_empty() {
                        return None;
                    }
                    for &(t, e) in &incoming[b.index()] {
                        need.push(*f.list(edge(f, t, e as usize).args).get(k as usize)?);
                    }
                }
                ValueDef::Result(i, _) => match *f.inst(i) {
                    InstData::Unary { op: UnaryOp::NonNull, arg, .. } => need.push(arg),
                    InstData::Select { args, .. } => need.extend(args),
                    InstData::Call { callee, args } if f.num_results(i) == 1 => {
                        if callee_is(decls, callee, "__rust_realloc") {
                            need.push(*f.list(args).first()?);
                        } else if !callee_is(decls, callee, "__rust_alloc")
                            && !callee_is(decls, callee, "__rust_alloc_zeroed")
                        {
                            return None;
                        }
                    }
                    InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. } => {
                        later.push(v);
                        continue;
                    }
                    _ => return None,
                },
                ValueDef::Alias(_) => return None,
            }
            set.insert(v);
            members.push(v);
        }
        // What is computed from the new members.
        if next == members.len() {
            if later.iter().all(|v| set.contains(v)) {
                break;
            }
            return None;
        }
        while next < members.len() {
            let v = members[next];
            next += 1;
            for (_, i) in us.get(v) {
                let derived = match *f.inst(i) {
                    InstData::Unary { op: UnaryOp::NonNull, .. } | InstData::Binary { op: BinaryOp::Iadd, .. } => true,
                    // (The difference of two pointers of the web is a length.)
                    InstData::Binary { op: BinaryOp::Isub, args: [_, y] } => iconst_of(f, y).is_some(),
                    InstData::Select { args, .. } => {
                        need.extend(args);
                        true
                    }
                    InstData::Call { callee, args } if callee_is(decls, callee, "__rust_realloc") => {
                        if f.list(args).len() != 4 || f.num_results(i) != 1 || f.resolve(f.list(args)[0]) != v {
                            return None;
                        }
                        true
                    }
                    ref d if d.is_terminator() => {
                        for e in 0..num_edges(f, i) {
                            let bc = edge(f, i, e);
                            for (k, &a) in f.list(bc.args).iter().enumerate() {
                                if f.resolve(a) == v {
                                    need.push(f.block_params(bc.block)[k]);
                                }
                            }
                        }
                        false
                    }
                    _ => false,
                };
                if derived {
                    let r = f.first_result(i);
                    if set.insert(r) {
                        members.push(r);
                    }
                }
            }
        }
        if members.len() > 4096 {
            return None;
        }
    }
    // Every use, now that the web is known.
    let has = |v: Value| set.contains(&f.resolve(v));
    let small_align = |v: Value| iconst_of(f, v).is_some_and(|(_, a)| a.is_power_of_two() && a <= 16);
    let mut seen: FxHashSet<Inst> = FxHashSet::default();
    let mut web = Web::default();
    for &v in &members {
        if let ValueDef::Result(i, _) = f.values[v.index()].def
            && let InstData::Call { callee, args } = *f.inst(i)
            && !callee_is(decls, callee, "__rust_realloc")
        {
            let a = f.list(args);
            if a.len() != 2 || !small_align(a[1]) {
                return None;
            }
            let b = f.layout.iter().copied().find(|&b| f.block_insts(b).contains(&i))?;
            if callee_is(decls, callee, "__rust_alloc") {
                web.allocs.push((b, i));
            } else {
                web.zeroed.push((b, i));
            }
        }
        for (b, i) in us.get(v) {
            if !seen.insert(i) {
                continue;
            }
            match *f.inst(i) {
                InstData::Unary { op: UnaryOp::NonNull, .. }
                | InstData::Jump { .. }
                | InstData::Brif { .. }
                | InstData::Invoke { .. } => {}
                InstData::Switch { arg, .. } if !has(arg) => {}
                InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } if has(x) != has(y) => {}
                InstData::Binary { op: BinaryOp::Isub, args: [x, y] }
                    if has(x) && (has(y) || iconst_of(f, y).is_some()) => {}
                InstData::Select { cond, .. } if !has(cond) => {}
                InstData::Load { flags, .. } if !flags.contains(MemFlags::VOLATILE) => {}
                InstData::Store { flags, value, .. } if !flags.contains(MemFlags::VOLATILE) && !has(value) => {}
                InstData::MemOp { kind, args: [_, src, n] } if !has(n) && (kind != MemOpKind::Set || !has(src)) => {}
                InstData::Icmp { args: [x, y], .. } => {
                    let null = |v: Value| iconst_of(f, v).is_some_and(|(_, k)| k == 0);
                    if !(has(x) || null(x)) || !(has(y) || null(y)) {
                        return None;
                    }
                }
                InstData::Call { callee, args } => {
                    let a = f.list(args);
                    if callee_is(decls, callee, "__rust_realloc") {
                        if a.len() != 4 || a[1..].iter().any(|&v| has(v)) || !small_align(a[2]) {
                            return None;
                        }
                        web.reallocs.push((b, i));
                    } else if callee_is(decls, callee, "__rust_dealloc") {
                        if a.len() != 3 || a[1..].iter().any(|&v| has(v)) || !small_align(a[2]) {
                            return None;
                        }
                        web.frees.push((b, i));
                    } else if is_mem_compare(decls, callee) {
                        if a.len() != 3 || has(a[2]) {
                            return None;
                        }
                    } else {
                        let s = crate::fnattr::summary_of(cx, callee)?;
                        if a.iter().enumerate().any(|(k, &v)| has(v) && !s.arg_nocapture(k)) {
                            return None;
                        }
                    }
                }
                _ => return None,
            }
        }
    }
    let calls = || web.allocs.iter().chain(&web.zeroed).chain(&web.reallocs).chain(&web.frees);
    // (The allocation functions do not unwind; the rewrite splits blocks
    // after them.)
    if calls().any(|&(b, i)| f.invoking_call(b) == Some(i)) || !web.reallocs.iter().any(|r| r.1 == seed) {
        return None;
    }
    Some(web)
}

/// Appends instructions to a block that is being built.
struct At<'f> {
    f: &'f mut Function,
    b: Block,
    /// The call that is replaced: its location is that of the new code.
    call: Inst,
}

impl At<'_> {
    fn inst(&mut self, d: InstData, tys: &[Type]) -> Inst {
        let i = self.f.make_inst(d, tys);
        self.f.copy_loc(self.call, i);
        self.f.append_inst(self.b, i);
        i
    }
    fn value(&mut self, d: InstData, ty: Type) -> Value {
        let i = self.inst(d, &[ty]);
        self.f.first_result(i)
    }
    fn iconst(&mut self, ty: Type, imm: i64) -> Value {
        self.value(InstData::Iconst { ty, imm }, ty)
    }
    fn addr(&mut self, slot: StackSlot, offset: u32) -> Value {
        let ty = self.f.ptr_ty();
        self.value(InstData::StackAddr { slot, offset: offset as i32 }, ty)
    }
    fn icmp(&mut self, cc: IntCC, x: Value, y: Value) -> Value {
        self.value(InstData::Icmp { cc, args: [x, y] }, Type::I8)
    }
    fn call(&mut self, callee: FuncId, args: &[Value], result: bool) -> Option<Value> {
        let args = self.f.make_list(args);
        let ty = [self.f.ptr_ty()];
        let i = self.inst(InstData::Call { callee, args }, if result { &ty } else { &[] });
        result.then(|| self.f.first_result(i))
    }
    fn jump(&mut self, to: Block, args: &[Value]) {
        let dest = self.f.block_call(to, args);
        self.inst(InstData::Jump { dest }, &[]);
    }
    fn brif(&mut self, cond: Value, yes: (Block, &[Value]), no: (Block, &[Value])) {
        let then_dest = self.f.block_call(yes.0, yes.1);
        let else_dest = self.f.block_call(no.0, no.1);
        self.inst(InstData::Brif { cond, then_dest, else_dest }, &[]);
    }
    /// Marks the room taken or free.
    fn set(&mut self, room: StackSlot, taken: bool) {
        let v = self.iconst(Type::I8, taken as i64);
        let addr = self.addr(room, ROOM);
        self.inst(InstData::Store { flags: MemFlags::default(), value: v, addr, offset: 0 }, &[]);
    }
}

/// Splits `b` before `call`, which goes; its result, if any, becomes a
/// parameter of the block that holds the rest, which is returned.
fn split_at_call(f: &mut Function, b: Block, call: Inst) -> Block {
    let at = f.block_insts(b).iter().position(|&i| i == call).unwrap();
    let cont = new_block(f, b);
    let tail = f.blocks[b.index()].insts.split_off(at + 1);
    f.blocks[b.index()].insts.pop();
    f.blocks[cont.index()].insts = tail;
    if f.num_results(call) == 1 {
        let r = f.first_result(call);
        f.values[r.index()].def = ValueDef::Param(cont, 0);
        f.blocks[cont.index()].params.push(r);
    }
    cont
}

/// A block that runs when (a part of the time) `like` does.
fn new_block(f: &mut Function, like: Block) -> Block {
    let b = f.create_block();
    f.blocks[b.index()].cold = f.blocks[like.index()].cold;
    f.blocks[b.index()].pgo_trust = f.blocks[like.index()].pgo_trust;
    if !f.pgo_block_counts.is_empty() {
        let count = f.pgo_block_counts.get(like.index()).copied().unwrap_or(crate::pgo::PGO_COUNT_UNKNOWN);
        f.pgo_block_counts.resize(b.index(), crate::pgo::PGO_COUNT_UNKNOWN);
        f.pgo_block_counts.push(count);
    }
    b
}

fn place_after(f: &mut Function, b: Block, blocks: &[Block]) {
    let at = f.layout.iter().position(|&x| x == b).unwrap();
    f.layout.splice(at + 1..at + 1, blocks.iter().copied());
}

/// The block that holds `call` now (blocks are split as calls are replaced).
fn block_of(f: &Function, call: Inst) -> Block {
    f.layout.iter().copied().find(|&b| f.block_insts(b).contains(&call)).unwrap()
}

fn rewrite(f: &mut Function, alloc: FuncId, web: &Web) {
    let ptr = f.ptr_ty();
    // The flag follows the buffer in the slot, whose address is not only
    // loaded and stored through: it stays in memory. Only growth and drops
    // read it, and as a value it would take a register of the loop.
    let room = f.create_stack_slot(ROOM + 16, 16);
    f.heap_promoted += ROOM;
    let entry = f.entry_block().unwrap();
    let (zi, zero) = make1(f, InstData::Iconst { ty: Type::I8, imm: 0 }, Type::I8);
    let (ai, addr) = make1(f, InstData::StackAddr { slot: room, offset: ROOM as i32 }, ptr);
    let st = f.make_inst(InstData::Store { flags: MemFlags::default(), value: zero, addr, offset: 0 }, &[]);
    f.blocks[entry.index()].insts.splice(0..0, [zi, ai, st]);

    let parts = |f: &Function, call: Inst| -> (FuncId, SmallVec<[Value; 4]>) {
        let InstData::Call { callee, args } = *f.inst(call) else { unreachable!() };
        (callee, f.list(args).iter().map(|&v| f.resolve(v)).collect())
    };
    for (&(_, call), zeroed) in web.allocs.iter().map(|c| (c, false)).chain(web.zeroed.iter().map(|c| (c, true))) {
        let b = block_of(f, call);
        let (callee, a) = parts(f, call);
        let cont = split_at_call(f, b, call);
        let (here, heap) = (new_block(f, b), new_block(f, b));
        let mut at = At { f, b, call };
        let flag = at.addr(room, ROOM);
        let busy =
            at.value(InstData::Load { ty: Type::I8, flags: MemFlags::default(), addr: flag, offset: 0 }, Type::I8);
        let zero = at.iconst(Type::I8, 0);
        let free = at.icmp(IntCC::Eq, busy, zero);
        let most = at.iconst(ptr, i64::from(ROOM));
        let fits = at.icmp(IntCC::Ule, a[0], most);
        let both = at.value(InstData::Binary { op: BinaryOp::Band, args: [free, fits] }, Type::I8);
        at.brif(both, (here, &[]), (heap, &[]));
        at.b = here;
        at.set(room, true);
        let p = at.addr(room, 0);
        if zeroed {
            let byte = at.iconst(Type::I8, 0);
            at.inst(InstData::MemOp { kind: MemOpKind::Set, args: [p, byte, a[0]] }, &[]);
        }
        at.jump(cont, &[p]);
        at.b = heap;
        let p = at.call(callee, &a, true).unwrap();
        at.jump(cont, &[p]);
        place_after(f, b, &[here, heap, cont]);
    }
    for &(_, call) in &web.reallocs {
        let b = block_of(f, call);
        let (callee, a) = parts(f, call);
        let (p, old, align, new) = (a[0], a[1], a[2], a[3]);
        let cont = split_at_call(f, b, call);
        let (here, spill, copy, heap) = (new_block(f, b), new_block(f, b), new_block(f, b), new_block(f, b));
        let mut at = At { f, b, call };
        let r = at.addr(room, 0);
        let is_room = at.icmp(IntCC::Eq, p, r);
        at.brif(is_room, (here, &[]), (heap, &[]));
        at.b = here;
        let most = at.iconst(ptr, i64::from(ROOM));
        let fits = at.icmp(IntCC::Ule, new, most);
        at.brif(fits, (cont, &[r]), (spill, &[]));
        at.b = spill;
        let q = at.call(alloc, &[new, align], true).unwrap();
        at.brif(q, (copy, &[]), (cont, &[q]));
        at.b = copy;
        at.inst(InstData::MemOp { kind: MemOpKind::Copy, args: [q, r, old] }, &[]);
        at.set(room, false);
        at.jump(cont, &[q]);
        at.b = heap;
        let q = at.call(callee, &a, true).unwrap();
        at.jump(cont, &[q]);
        place_after(f, b, &[here, spill, copy, heap, cont]);
    }
    for &(_, call) in &web.frees {
        let b = block_of(f, call);
        let (callee, a) = parts(f, call);
        let cont = split_at_call(f, b, call);
        let (here, heap) = (new_block(f, b), new_block(f, b));
        let mut at = At { f, b, call };
        let r = at.addr(room, 0);
        let is_room = at.icmp(IntCC::Eq, a[0], r);
        at.brif(is_room, (here, &[]), (heap, &[]));
        at.b = here;
        at.set(room, false);
        at.jump(cont, &[]);
        at.b = heap;
        at.call(callee, &a, false);
        at.jump(cont, &[]);
        place_after(f, b, &[here, heap, cont]);
    }
}

/// Gives every buffer that is reallocated here and never leaves the function
/// its first [`ROOM`] bytes on the stack. Returns how many reallocations
/// were promoted, and how many were not.
pub(crate) fn promote(f: &mut Function, cx: &PassCtx) -> (usize, usize) {
    let reallocs: Vec<Inst> = reallocations(f, cx.decls).collect();
    let Some(alloc) = (0..cx.decls.funcs.len()).map(FuncId::new).find(|&g| callee_is(cx.decls, g, "__rust_alloc"))
    else {
        return (0, reallocs.len());
    };
    let mut promoted: FxHashSet<Inst> = FxHashSet::default();
    let mut left = 0;
    let mut facts: Option<(Users, IncomingEdges)> = None;
    for i in reallocs {
        if promoted.contains(&i) {
            continue;
        }
        let (us, incoming) = facts.get_or_insert_with(|| {
            let mut us = Users::default();
            build_users(f, &mut us);
            (us, incoming_edges(f))
        });
        let web = (f.heap_promoted + ROOM <= MAX_TOTAL).then(|| web_of(f, cx, us, incoming, i)).flatten();
        let Some(web) = web else {
            left += 1;
            continue;
        };
        rewrite(f, alloc, &web);
        promoted.extend(web.reallocs.iter().map(|r| r.1));
        facts = None;
    }
    (promoted.len(), left)
}

pub(crate) fn reallocations<'a>(f: &'a Function, decls: &'a ModuleDecls) -> impl Iterator<Item = Inst> + 'a {
    f.layout_insts()
        .map(|(_, i)| i)
        .filter(|&i| matches!(*f.inst(i), InstData::Call { callee, .. } if callee_is(decls, callee, "__rust_realloc")))
}
