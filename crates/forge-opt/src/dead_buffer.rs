//! Growable heap buffers whose contents nobody reads.
//!
//! ```text
//! let mut v = Vec::new();               let mut len = 0;
//! while at != start {                   while at != start {
//!     at = parent[at];            =>        at = parent[at];
//!     v.push(at);                           len += 1;     (and the overflow check)
//! }                                     }
//! v.reverse();
//! v.len()                               len
//! ```
//! [`crate::heap2stack`] removes an allocation that is never read when its
//! pointer only ever moves by constants. A buffer that grows is written at a
//! running index, is resized in functions of its own (`RawVec::grow_one`,
//! `finish_grow`) and may be shuffled in place. Here the whole [`Web`] of
//! such a buffer is looked at: every allocation and `realloc` that can be
//! behind its pointer, and everything computed from them. The web goes when
//! each pointer in it is only
//!
//! * the address of plain stores and fills, whose effects nobody sees;
//! * the address of plain loads whose values end up nowhere but in the web's
//!   own buffers (a swap, a move of the tail), which nobody sees either;
//! * tested against null, with a null pointer leading to nothing but Rust's
//!   allocation error handler;
//! * compared with, or subtracted from, a pointer into the same block;
//! * resized by `__rust_realloc` or freed by `__rust_dealloc`.
//!
//! Rust lets a compiler leave out an allocation whatever `GlobalAlloc` is
//! behind it. All the rest stays: the loops, the checks of other memory,
//! the panics, and the arithmetic on the length and the capacity with its
//! `capacity overflow`. An error that `try_reserve` hands to the program is
//! a null test that leads somewhere else, so such a buffer stays.
//!
//! The header of a `Vec` is a stack slot whose address the growth functions
//! take. When all the buffer pointer read back from such a slot is used for
//! passes the same test, a copy of the function takes the bodies of these
//! callees, the slot becomes SSA values, and the proof above is made on the
//! result. The copy replaces the function only if a buffer went.

use forge_ir::*;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use crate::alias::{Base, decompose};
use crate::heapfwd::callee_is;
use crate::heapweb::{Uses, Web, alloc_call, freed_by, web_base};
use crate::util::*;
use crate::{OptLevel, PassCtx};

/// Largest function looked at, and the most instructions copied into it.
const MAX_FUNCTION: usize = 4000;
const MAX_COPIED: usize = 1500;
/// Largest callee copied.
const MAX_HELPER: usize = 400;
/// Calls between a growth function and the allocator, at most.
const HELPER_DEPTH: u32 = 3;
/// Blocks followed after a failed allocation.
const MAX_FAIL_BLOCKS: usize = 32;

/// What removing a web takes.
#[derive(Default)]
struct Dead {
    /// Stores, fills, copies and deallocations: gone.
    gone: FxHashSet<Inst>,
    /// Loads: any value does.
    loads: FxHashSet<Inst>,
}

/// Removes the buffers of `f` that nobody reads. Returns how many webs went.
pub(crate) fn elide(f: &mut Function, decls: &ModuleDecls) -> usize {
    let mut removed = 0;
    let mut tried: FxHashSet<Inst> = FxHashSet::default();
    'again: loop {
        let roots: Vec<Inst> = f.layout_insts().map(|(_, i)| i).filter(|&i| alloc_call(f, decls, i).is_some()).collect();
        if roots.iter().all(|i| tried.contains(i)) {
            return removed;
        }
        let uses = Uses::new(f);
        let incoming = incoming_edges(f);
        for i in roots {
            if !tried.insert(i) {
                continue;
            }
            let is_root = |i: Inst| alloc_call(f, decls, i).is_some();
            let Some(web) = Web::of(f, &uses, &incoming, f.first_result(i), &is_root) else { continue };
            tried.extend(web.roots.iter().copied());
            let Some(dead) = unread(f, decls, &uses, &web, &|_, _| false) else { continue };
            remove(f, decls, &web, &dead);
            removed += 1;
            continue 'again;
        }
        return removed;
    }
}

/// Nobody reads the buffers of `web` (see the module's comment). `header`
/// accepts the stores of a pointer into memory that only holds it for the
/// web's own roots.
fn unread(f: &Function, decls: &ModuleDecls, uses: &Uses, web: &Web, header: &dyn Fn(Value, i32) -> bool) -> Option<Dead> {
    let mut dead = Dead::default();
    let mut loaded: Vec<Value> = Vec::new();
    for &v in &web.order {
        for &(_, i) in uses.of(v) {
            match *f.inst(i) {
                InstData::Unary { op: UnaryOp::NonNull, .. } | InstData::Binary { op: BinaryOp::Iadd, .. } => {}
                InstData::Binary { op: BinaryOp::Isub, args: [x, y] } => {
                    if web.is_distance(i) {
                        if web_base(f, web, x) != web_base(f, web, y) {
                            return None;
                        }
                    } else if web.has(f, y) {
                        return None;
                    }
                }
                InstData::Select { cond, .. } if !web.has(f, cond) => {}
                InstData::Load { flags, addr, ty, .. } => {
                    if flags.contains(MemFlags::VOLATILE) || !web.has(f, addr) || (ty.is_vector() && ty != Type::V128) {
                        return None;
                    }
                    if dead.loads.insert(i) {
                        loaded.push(f.first_result(i));
                    }
                }
                InstData::Store { flags, value, addr, offset } => {
                    if flags.contains(MemFlags::VOLATILE) {
                        return None;
                    }
                    if web.has(f, addr) {
                        dead.gone.insert(i);
                    } else if !(web.has(f, value) && header(addr, offset)) {
                        return None;
                    }
                }
                InstData::MemOp { kind, args: [dst, src, n] } => {
                    if !web.has(f, dst) || web.has(f, n) || (kind == MemOpKind::Set && web.has(f, src)) {
                        return None;
                    }
                    dead.gone.insert(i);
                }
                InstData::Icmp { cc, args: [x, y] } => {
                    if web.has(f, x) && web.has(f, y) {
                        // Offsets from one address: the same order wherever
                        // the block is.
                        if cc.is_signed() || web_base(f, web, x) != web_base(f, web, y) {
                            return None;
                        }
                        continue;
                    }
                    let other = if web.has(f, x) { y } else { x };
                    if !matches!(cc, IntCC::Eq | IntCC::Ne) || iconst_of(f, other).is_none_or(|(_, k)| k != 0) {
                        return None;
                    }
                    for &(_, t) in uses.of(f.first_result(i)) {
                        let InstData::Brif { cond, .. } = *f.inst(t) else { return None };
                        let null = usize::from(cc == IntCC::Ne);
                        if f.resolve(cond) != f.first_result(i) || passed_on(f, t, f.first_result(i)) || !only_fails(f, decls, t, null) {
                            return None;
                        }
                    }
                }
                InstData::Call { args, .. } => {
                    let others = f.list(args)[1..].iter().any(|&a| web.has(f, a));
                    if others || f.resolve(f.list(args)[0]) != v {
                        return None;
                    }
                    if freed_by(f, decls, i).is_some() {
                        dead.gone.insert(i);
                    } else if !web.roots.contains(&i) {
                        return None;
                    }
                }
                InstData::Brif { cond, .. } => {
                    if f.resolve(cond) == v && !only_fails(f, decls, i, 1) {
                        return None;
                    }
                }
                InstData::Switch { arg, .. } if f.resolve(arg) == v => return None,
                InstData::Switch { .. } | InstData::Jump { .. } | InstData::Invoke { .. } => {}
                _ => return None,
            }
        }
    }
    // The loaded values must not reach anything but the web's buffers.
    let mut seen: FxHashSet<Value> = loaded.iter().copied().collect();
    while let Some(v) = loaded.pop() {
        for &(_, i) in uses.of(v) {
            match *f.inst(i) {
                InstData::Load { addr, .. } | InstData::Store { addr, .. } if web.has(f, addr) => {}
                InstData::MemOp { args: [dst, ..], .. } if web.has(f, dst) => {}
                ref d if d.is_pure() => {
                    for r in f.inst_results(i) {
                        if seen.insert(r) {
                            loaded.push(r);
                        }
                    }
                }
                ref d if d.is_terminator() => {
                    match *d {
                        InstData::Brif { cond, .. } if f.resolve(cond) == v => return None,
                        InstData::Switch { arg, .. } if f.resolve(arg) == v => return None,
                        InstData::Return { .. } => return None,
                        _ => {}
                    }
                    for e in 0..num_edges(f, i) {
                        let bc = edge(f, i, e);
                        for (k, &a) in f.list(bc.args).iter().enumerate() {
                            let p = f.block_params(bc.block)[k];
                            if f.resolve(a) == v && seen.insert(p) {
                                loaded.push(p);
                            }
                        }
                    }
                }
                _ => return None,
            }
        }
    }
    Some(dead)
}

/// `v` is an argument of an edge of terminator `t`.
fn passed_on(f: &Function, t: Inst, v: Value) -> bool {
    (0..num_edges(f, t)).any(|e| f.list(edge(f, t, e).args).iter().any(|&a| f.resolve(a) == v))
}

/// Rust's handlers of a failed allocation, `alloc::raw_vec::handle_error` and
/// `alloc::alloc::handle_alloc_error`: what calls one could as well have had
/// the memory. (They never return. With unwinding panics the declaration
/// only says that they are cold.)
fn is_alloc_error_handler(d: &FuncDecl) -> bool {
    (d.noreturn || d.cold) && ["5alloc7raw_vec12handle_error", "5alloc5alloc18handle_alloc_error"].iter().any(|name| d.name.contains(name))
}

/// Edge `e` of `t` leads to a call of an allocation error handler on every
/// path, with nothing done on the way. The branches on constants that the
/// edges pass along (the tag of a `Result`) are decided.
fn only_fails(f: &Function, decls: &ModuleDecls, t: Inst, e: usize) -> bool {
    let mut left = MAX_FAIL_BLOCKS;
    let enter = |env: &FxHashMap<Value, u128>, bc: BlockCall| {
        let mut to = env.clone();
        for (&p, &a) in f.block_params(bc.block).iter().zip(f.list(bc.args)) {
            match known(f, env, a, 0) {
                Some(k) => to.insert(p, k),
                None => to.remove(&p),
            };
        }
        (bc.block, to)
    };
    let mut work = vec![enter(&FxHashMap::default(), edge(f, t, e))];
    while let Some((b, env)) = work.pop() {
        if left == 0 {
            return false;
        }
        left -= 1;
        let mut handled = false;
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Call { callee, .. } if is_alloc_error_handler(decls.func(callee)) => {
                    handled = true;
                    break;
                }
                InstData::Jump { dest } => work.push(enter(&env, dest)),
                InstData::Brif { cond, then_dest, else_dest } => match known(f, &env, cond, 0) {
                    Some(0) => work.push(enter(&env, else_dest)),
                    Some(_) => work.push(enter(&env, then_dest)),
                    None => {
                        work.push(enter(&env, then_dest));
                        work.push(enter(&env, else_dest));
                    }
                },
                InstData::Switch { arg, table } => {
                    let sw = &f.switches[table.index()];
                    let ty = f.value_type(arg);
                    match known(f, &env, arg, 0) {
                        Some(k) => {
                            let case = sw.cases.iter().find(|c| mask(ty, c.0 as u128) == k);
                            work.push(enter(&env, case.map_or(sw.default, |c| c.1)));
                        }
                        None => return false,
                    }
                }
                InstData::Load { flags, .. } if !flags.contains(MemFlags::VOLATILE) => {}
                ref d if d.is_pure() => {}
                _ => return false,
            }
        }
        if !handled && f.terminator(b).is_none() {
            return false;
        }
    }
    true
}

/// The value of `v` where the parameters in `env` are known.
fn known(f: &Function, env: &FxHashMap<Value, u128>, v: Value, depth: u32) -> Option<u128> {
    let v = f.resolve(v);
    if let Some(&k) = env.get(&v) {
        return Some(k);
    }
    if depth == 4 {
        return None;
    }
    match *f.value_inst_data(v)? {
        InstData::Iconst { ty, imm } => Some(mask(ty, imm as i128 as u128)),
        InstData::Icmp { cc, args: [x, y] } => {
            let (x1, y1) = (known(f, env, x, depth + 1)?, known(f, env, y, depth + 1)?);
            Some(u128::from(crate::fold::icmp(cc, f.value_type(x), x1, y1)))
        }
        InstData::Binary { op: BinaryOp::Band, args: [x, y] } => Some(known(f, env, x, depth + 1)? & known(f, env, y, depth + 1)?),
        _ => None,
    }
}

fn remove(f: &mut Function, decls: &ModuleDecls, web: &Web, dead: &Dead) {
    let ptr_ty = f.ptr_ty();
    for b in f.layout.clone() {
        if !f.block_insts(b).iter().any(|i| dead.gone.contains(i) || dead.loads.contains(i) || web.roots.contains(i)) {
            continue;
        }
        let old = std::mem::take(&mut f.blocks[b.index()].insts);
        let mut new = Vec::with_capacity(old.len());
        for i in old {
            if dead.gone.contains(&i) {
                continue;
            }
            let (ni, nv) = if web.roots.contains(&i) {
                // The marker that comes with every `__rust_alloc`.
                if let Some(&last) = new.last()
                    && matches!(*f.inst(last), InstData::Call { callee, args } if args.is_empty() && callee_is(decls, callee, "__rust_no_alloc_shim_is_unstable_v2"))
                {
                    new.pop();
                }
                // A non-null aligned sentinel far enough from zero that
                // backward pointer arithmetic (such as reverse loops) cannot
                // wrap below zero, while staying below `usize::MAX - isize::MAX`.
                let align = alloc_call(f, decls, i).and_then(|(_, _, a)| iconst_of(f, a)).map_or(1, |(_, a)| a);
                let dummy = if ptr_ty == Type::I64 {
                    if align.is_power_of_two() && (1 << 32..=1 << 48).contains(&align) { align } else { 1 << 32 }
                } else if align.is_power_of_two() && (1 << 24..=1 << 30).contains(&align) {
                    align
                } else {
                    1 << 24
                };
                make_const(f, ptr_ty, dummy).expect("a pointer constant")
            } else if dead.loads.contains(&i) {
                let ty = f.value_type(f.first_result(i));
                if ty == Type::V128 { make_vconst(f, 0) } else { make_const(f, ty, 0).expect("a scalar constant") }
            } else {
                new.push(i);
                continue;
            };
            f.copy_loc(i, ni);
            let r = f.first_result(i);
            f.replace_uses(r, nv);
            new.push(ni);
        }
        f.blocks[b.index()].insts = new;
    }
    f.resolve_all_aliases();
}

/// The functions that allocate, directly or a few calls down.
pub(crate) struct Allocates {
    yes: Vec<bool>,
}

impl Allocates {
    pub(crate) fn new(m: &Module) -> Allocates {
        let n = m.decls.funcs.len();
        let names = ["__rust_alloc", "__rust_alloc_zeroed", "__rust_realloc"];
        let mut yes: Vec<bool> = (0..n).map(|g| names.iter().any(|name| callee_is(&m.decls, FuncId::new(g), name))).collect();
        // What the functions small enough to be copied call.
        let calls: Vec<(usize, SmallVec<[FuncId; 8]>)> = (m.bodies.iter().enumerate())
            .filter_map(|(g, b)| Some((g, b.as_ref()?)))
            .filter(|(_, b)| b.num_live_insts() <= MAX_HELPER)
            .map(|(g, b)| (g, callees(b).collect()))
            .collect();
        for _ in 0..HELPER_DEPTH {
            let next: Vec<usize> = calls.iter().filter(|(g, c)| !yes[*g] && c.iter().any(|c| yes[c.index()])).map(|c| c.0).collect();
            for &g in &next {
                yes[g] = true;
            }
            if next.is_empty() {
                break;
            }
        }
        Allocates { yes }
    }

    /// Whether `f` calls one of them.
    pub(crate) fn calls_one(&self, f: &Function) -> bool {
        callees(f).any(|g| self.yes.get(g.index()) == Some(&true))
    }
}

fn callees(f: &Function) -> impl Iterator<Item = FuncId> + '_ {
    f.layout_insts().filter_map(|(_, i)| match *f.inst(i) {
        InstData::Call { callee, .. } => Some(callee),
        _ => None,
    })
}

/// The module around the function: its declarations and bodies.
pub(crate) struct Around<'a> {
    pub(crate) decls: &'a ModuleDecls,
    pub(crate) bodies: &'a [Option<Box<Function>>],
    pub(crate) allocates: &'a Allocates,
    pub(crate) level: OptLevel,
}

/// Known `alloc::raw_vec` growth helpers that carry `noinline` in the standard
/// library so cold allocation paths stay out of hot loops.
fn is_growth_helper(d: &FuncDecl) -> bool {
    d.name.contains("5alloc7raw_vec")
        && ["grow_one", "grow_amortized", "grow_exact", "finish_grow", "do_reserve_and_handle", "reserve", "allocate_in"]
            .iter()
            .any(|name| d.name.contains(name))
}

impl Around<'_> {
    /// The body to copy for a call of `g`: one that is the definition every
    /// call reaches, and allocates.
    fn helper(&self, g: FuncId) -> Option<&Function> {
        let d = self.decls.func(g);
        let b = self.bodies.get(g.index())?.as_ref()?;
        let fits = self.allocates.yes.get(g.index()) == Some(&true)
            && (d.inline != InlineHint::Never || is_growth_helper(d))
            && !d.linkage.is_interposable()
            && !d.noreturn
            && b.sig == d.sig
            && b.sig.variadic_from.is_none()
            && !b.reads_frame(self.decls.frame_address())
            && b.num_live_insts() <= MAX_HELPER
            && !b.layout_insts().any(|(_, i)| matches!(*b.inst(i), InstData::Call { callee, .. } if callee == g));
        fits.then_some(b)
    }
}

/// Cheap test: `f` frees a buffer and could be rid of one.
pub(crate) fn may_have(f: &Function, decls: &ModuleDecls) -> bool {
    f.num_live_insts() <= MAX_FUNCTION && f.layout_insts().any(|(_, i)| freed_by(f, decls, i).is_some())
}

/// `f` (function `me`) without the buffers nobody reads, if it has any.
pub(crate) fn without_dead_buffers(f: &Function, me: FuncId, around: &Around<'_>) -> Option<Function> {
    let decls = around.decls;
    let mut g: Option<Function> = None;
    let mut removed = 0;
    let mut copied = 0;
    for _ in 0..8 {
        let cur = g.as_ref().unwrap_or(f);
        if has_unread_allocation(cur, decls) {
            let h = g.get_or_insert_with(|| f.clone());
            removed += elide(h, decls);
            clean(h, around);
            continue;
        }
        let calls = growth_calls(cur, me, around);
        copied += calls.iter().filter_map(|&(_, c)| around.helper(c)).map(Function::num_live_insts).sum::<usize>();
        if calls.is_empty() || copied > MAX_COPIED {
            break;
        }
        let h = g.get_or_insert_with(|| f.clone());
        let body_of = |i: Inst, c: FuncId, _: bool| if calls.contains(&(i, c)) { around.helper(c) } else { None };
        if !crate::inline::inline_picked_calls(h, me, decls, 0, false, false, None, None, &body_of) {
            break;
        }
        clean(h, around);
    }
    if removed == 0 { None } else { g }
}

fn clean(f: &mut Function, around: &Around<'_>) {
    let cx = PassCtx { decls: around.decls, level: crate::capped(around.level, f), attrs: None };
    let (early, _) = crate::pipeline_indices(cx.level);
    crate::run_pass_indices(early.iter().copied(), f, &cx);
}

fn has_unread_allocation(f: &Function, decls: &ModuleDecls) -> bool {
    let is_root = |i: Inst| alloc_call(f, decls, i).is_some();
    if !f.layout_insts().any(|(_, i)| is_root(i)) {
        return false;
    }
    let uses = Uses::new(f);
    let incoming = incoming_edges(f);
    f.layout_insts().filter(|&(_, i)| is_root(i)).any(|(_, i)| {
        Web::of(f, &uses, &incoming, f.first_result(i), &is_root).is_some_and(|web| unread(f, decls, &uses, &web, &|_, _| false).is_some())
    })
}

/// Calls, each with the function it calls.
type GrowthCalls = SmallVec<[(Inst, FuncId); 4]>;

/// The calls that resize a buffer nobody reads through the address of its
/// header, a stack slot: each field of the slot is only loaded and stored
/// here, and the pointer in it is used as [`unread`] wants. (A call that
/// returns the header is not one: see [`crate::sret_partial`].)
fn growth_calls(f: &Function, me: FuncId, around: &Around<'_>) -> GrowthCalls {
    let decls = around.decls;
    let mut out = GrowthCalls::new();
    if f.slots.is_empty() {
        return out;
    }
    // By slot: the calls of helpers its address goes to; `None` when it goes
    // anywhere else.
    let mut slots: Vec<Option<GrowthCalls>> = vec![Some(SmallVec::new()); f.slots.len()];
    let mut returned = vec![false; f.slots.len()];
    let slot_of = |v: Value| match decompose(f, v, 0).0 {
        Base::Slot(s) => Some(s),
        _ => None,
    };
    for (_, i) in f.layout_insts() {
        match *f.inst(i) {
            InstData::Unary { op: UnaryOp::NonNull, .. } => {}
            InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. } if slot_of(f.first_result(i)).is_some() => {}
            InstData::Load { flags, .. } if !flags.contains(MemFlags::VOLATILE) => {}
            InstData::Store { flags, value, .. } if !flags.contains(MemFlags::VOLATILE) => {
                if let Some(s) = slot_of(value) {
                    slots[s.index()] = None;
                }
            }
            InstData::Call { callee, args } => {
                let helper = callee != me && around.helper(callee).is_some() && !is_musttail_call(f, decls, i);
                for (k, &a) in f.list(args).iter().enumerate() {
                    let Some(s) = slot_of(a) else { continue };
                    returned[s.index()] |= decls.func(callee).sig.params.get(k).is_some_and(|p| p.purpose == ArgPurpose::StructReturn);
                    match &mut slots[s.index()] {
                        Some(calls) if helper => {
                            if !calls.contains(&(i, callee)) {
                                calls.push((i, callee));
                            }
                        }
                        to => *to = None,
                    }
                }
            }
            _ => f.for_each_arg(i, |v| {
                if let Some(s) = slot_of(v) {
                    slots[s.index()] = None;
                }
            }),
        }
    }
    if slots.iter().flatten().all(|c| c.is_empty()) {
        return out;
    }
    // The fields of such slots that hold a pointer this function frees.
    let field = |v: Value| -> Option<(StackSlot, i64)> {
        let InstData::Load { addr, offset, .. } = *f.value_inst_data(v)? else { return None };
        match decompose(f, addr, offset as i64) {
            (Base::Slot(s), off) if !returned[s.index()] && slots[s.index()].as_ref().is_some_and(|c| !c.is_empty()) => Some((s, off)),
            _ => None,
        }
    };
    let mut uses: Option<(Uses, IncomingEdges)> = None;
    let mut seen: SmallVec<[(StackSlot, i64); 4]> = SmallVec::new();
    for (_, i) in f.layout_insts() {
        let Some(p) = freed_by(f, decls, i) else { continue };
        let Some(at) = freed_field(f, p, &field) else { continue };
        if seen.contains(&at) {
            continue;
        }
        seen.push(at);
        let (uses, incoming) = uses.get_or_insert_with(|| (Uses::new(f), incoming_edges(f)));
        let is_root = |i: Inst| alloc_call(f, decls, i).is_some() || (f.num_results(i) == 1 && field(f.first_result(i)) == Some(at));
        let header = |addr: Value, off: i32| decompose(f, addr, off as i64) == (Base::Slot(at.0), at.1);
        let all = f.layout_insts().filter(|&(_, l)| f.num_results(l) == 1 && field(f.first_result(l)) == Some(at)).all(|(_, l)| {
            Web::of(f, uses, incoming, f.first_result(l), &is_root).is_some_and(|web| unread(f, decls, uses, &web, &header).is_some())
        });
        if all {
            for &c in slots[at.0.index()].iter().flatten() {
                if !out.contains(&c) {
                    out.push(c);
                }
            }
        }
    }
    out
}

/// The header field the freed pointer `p` was loaded from, looking through
/// `nonnull`.
fn freed_field(f: &Function, p: Value, field: &dyn Fn(Value) -> Option<(StackSlot, i64)>) -> Option<(StackSlot, i64)> {
    let mut v = f.resolve(p);
    for _ in 0..8 {
        if let Some(at) = field(v) {
            return Some(at);
        }
        let InstData::Unary { op: UnaryOp::NonNull, arg, .. } = *f.value_inst_data(v)? else { return None };
        v = f.resolve(arg);
    }
    None
}
