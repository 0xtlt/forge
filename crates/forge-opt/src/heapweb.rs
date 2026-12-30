//! Where the pointers into one heap buffer go inside a function.
//!
//! A [`Web`] is every value that may hold a pointer into the allocations it
//! starts from: the results of the allocating calls, what `nonnull`,
//! additions, subtractions and `select`s compute from them, and the block
//! parameters they are passed to. Allocations that meet in a block parameter
//! are in one web, and so is a `realloc` with the block it resizes: a
//! growable buffer is one web however often it grew.
//!
//! The web says nothing about what the pointers are used for. Its users
//! ([`crate::dead_buffer`], [`crate::heap2stack`]) go through the uses of
//! every member and give up at the first one they do not know.

use forge_ir::*;
use rustc_hash::FxHashSet;
use smallvec::SmallVec;

use crate::heapfwd::callee_is;
use crate::util::*;

/// Largest web followed.
const MAX_MEMBERS: usize = 2048;

/// The instructions that use each value (branch arguments included), once
/// per instruction, in layout order.
pub(crate) struct Uses {
    start: Vec<u32>,
    items: Vec<(Block, Inst)>,
}

impl Uses {
    pub(crate) fn new(f: &Function) -> Uses {
        let mut start = vec![0u32; f.values.len() + 2];
        let each = |go: &mut dyn FnMut(Value, Block, Inst)| {
            let mut args: SmallVec<[Value; 8]> = SmallVec::new();
            for (b, i) in f.layout_insts() {
                args.clear();
                f.for_each_arg(i, |v| {
                    let v = f.resolve(v);
                    if !args.contains(&v) {
                        args.push(v);
                    }
                });
                for &v in &args {
                    go(v, b, i);
                }
            }
        };
        // Counts at `v + 2`: after the prefix sum `start[v + 1]` is the fill
        // cursor of `v`, and ends up as the start of `v + 1`.
        each(&mut |v, _, _| start[v.index() + 2] += 1);
        for k in 1..start.len() {
            start[k] += start[k - 1];
        }
        let mut items = vec![(Block::INVALID, Inst::INVALID); start[start.len() - 1] as usize];
        each(&mut |v, b, i| {
            let at = &mut start[v.index() + 1];
            items[*at as usize] = (b, i);
            *at += 1;
        });
        Uses { start, items }
    }

    pub(crate) fn of(&self, v: Value) -> &[(Block, Inst)] {
        &self.items[self.start[v.index()] as usize..self.start[v.index() + 1] as usize]
    }
}

/// A call of the Rust allocator that makes a block: whether it resizes the
/// one its first argument points to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum AllocKind {
    Alloc,
    Zeroed,
    Realloc,
}

/// The kind, size and alignment of the allocating call `i`.
pub(crate) fn alloc_call(f: &Function, decls: &ModuleDecls, i: Inst) -> Option<(AllocKind, Value, Value)> {
    let InstData::Call { callee, args } = *f.inst(i) else { return None };
    if f.num_results(i) != 1 {
        return None;
    }
    match *f.list(args) {
        [size, align] if callee_is(decls, callee, "__rust_alloc") => Some((AllocKind::Alloc, f.resolve(size), f.resolve(align))),
        [size, align] if callee_is(decls, callee, "__rust_alloc_zeroed") => Some((AllocKind::Zeroed, f.resolve(size), f.resolve(align))),
        [_, _, align, size] if callee_is(decls, callee, "__rust_realloc") => Some((AllocKind::Realloc, f.resolve(size), f.resolve(align))),
        _ => None,
    }
}

/// The pointer the call `i` of `__rust_dealloc` frees.
pub(crate) fn freed_by(f: &Function, decls: &ModuleDecls, i: Inst) -> Option<Value> {
    let InstData::Call { callee, args } = *f.inst(i) else { return None };
    match *f.list(args) {
        [p, _, _] if f.num_results(i) == 0 && callee_is(decls, callee, "__rust_dealloc") => Some(f.resolve(p)),
        _ => None,
    }
}

#[derive(Default)]
pub(crate) struct Web {
    set: FxHashSet<Value>,
    /// The members in the order they were found (the same on every run).
    pub(crate) order: Vec<Value>,
    /// The members that are block parameters.
    pub(crate) params: Vec<(Value, Block)>,
    /// The instructions whose results the web starts from.
    pub(crate) roots: Vec<Inst>,
    /// Differences of two members: integers, not pointers.
    distances: FxHashSet<Inst>,
}

impl Web {
    pub(crate) fn has(&self, f: &Function, v: Value) -> bool {
        self.set.contains(&f.resolve(v))
    }

    pub(crate) fn is_distance(&self, i: Inst) -> bool {
        self.distances.contains(&i)
    }

    fn add(&mut self, v: Value, work: &mut Vec<Value>) {
        if self.set.insert(v) {
            self.order.push(v);
            work.push(v);
        }
    }

    /// The web of `seed`, the result of an instruction `is_root` accepts.
    /// Every other instruction it accepts may join. `None` when a pointer
    /// that is neither [`dangling`] nor from such an instruction meets one of
    /// the web in a block parameter or a `select`.
    pub(crate) fn of(f: &Function, uses: &Uses, incoming: &IncomingEdges, seed: Value, is_root: &dyn Fn(Inst) -> bool) -> Option<Web> {
        let mut distances: FxHashSet<Inst> = FxHashSet::default();
        // A difference is only known for one once both operands are in.
        for _ in 0..8 {
            let before = distances.len();
            match Web::grow(f, uses, incoming, seed, is_root, &mut distances) {
                Some(web) => {
                    let count = distances.len();
                    distances.retain(|&i| {
                        matches!(*f.inst(i), InstData::Binary { op: BinaryOp::Isub, args: [x, y] } if web.has(f, x) && web.has(f, y))
                    });
                    if distances.len() == count {
                        return Some(Web { distances, ..web });
                    }
                }
                None if distances.len() == before => return None,
                None => {}
            }
        }
        None
    }

    fn grow(f: &Function, uses: &Uses, incoming: &IncomingEdges, seed: Value, is_root: &dyn Fn(Inst) -> bool, distances: &mut FxHashSet<Inst>) -> Option<Web> {
        let mut web = Web::default();
        let mut work: Vec<Value> = Vec::new();
        let mut pending: Vec<Value> = Vec::new();
        web.add(f.resolve(seed), &mut work);
        loop {
            while let Some(v) = work.pop() {
                if web.order.len() > MAX_MEMBERS {
                    return None;
                }
                match f.value_def(v) {
                    ValueDef::Param(b, k) => {
                        if Some(b) == f.entry_block() {
                            return None;
                        }
                        web.params.push((v, b));
                        pending.extend(incoming[b.index()].iter().map(|&(t, e)| f.resolve(f.list(edge(f, t, e as usize).args)[k as usize])));
                    }
                    ValueDef::Result(i, _) => {
                        if is_root(i) {
                            web.roots.push(i);
                            if let InstData::Call { args, .. } = *f.inst(i)
                                && f.list(args).len() == 4
                            {
                                // The block a `realloc` resizes.
                                pending.push(f.resolve(f.list(args)[0]));
                            }
                        } else if let InstData::Select { args, .. } = *f.inst(i) {
                            pending.extend(args.iter().map(|&a| f.resolve(a)));
                        }
                    }
                    ValueDef::Alias(_) => return None,
                }
                for &(_, i) in uses.of(v) {
                    match *f.inst(i) {
                        InstData::Unary { op: UnaryOp::NonNull, .. } | InstData::Binary { op: BinaryOp::Iadd, .. } => web.add(f.first_result(i), &mut work),
                        InstData::Binary { op: BinaryOp::Isub, args } if f.resolve(args[0]) == v && !distances.contains(&i) => {
                            web.add(f.first_result(i), &mut work)
                        }
                        InstData::Select { args, .. } if args.iter().any(|&a| f.resolve(a) == v) => web.add(f.first_result(i), &mut work),
                        InstData::Call { args, .. } if is_root(i) && f.list(args).len() == 4 && f.resolve(f.list(args)[0]) == v => {
                            web.add(f.first_result(i), &mut work)
                        }
                        ref d if d.is_terminator() => {
                            for e in 0..num_edges(f, i) {
                                let bc = edge(f, i, e);
                                for (k, &a) in f.list(bc.args).iter().enumerate() {
                                    if f.resolve(a) == v {
                                        web.add(f.block_params(bc.block)[k], &mut work);
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            let before = web.order.len();
            for a in pending.drain(..) {
                if !web.set.contains(&a) && !dangling(f, a) {
                    web.add(pointer_source(f, a, is_root)?, &mut work);
                }
            }
            if web.order.len() == before {
                break;
            }
        }
        // What was added from behind must have reached the values it was
        // looked up for.
        for &(p, b) in &web.params {
            let ValueDef::Param(_, k) = f.value_def(p) else { return None };
            let ok = incoming[b.index()].iter().all(|&(t, e)| {
                let a = f.resolve(f.list(edge(f, t, e as usize).args)[k as usize]);
                web.set.contains(&a) || dangling(f, a)
            });
            if !ok {
                return None;
            }
        }
        let mut retry = false;
        for &v in &web.order {
            let ValueDef::Result(i, _) = f.value_def(v) else { continue };
            match *f.inst(i) {
                InstData::Binary { op: BinaryOp::Isub, args: [x, y] } if web.has(f, x) && web.has(f, y) => retry |= distances.insert(i),
                InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } if web.has(f, x) && web.has(f, y) => return None,
                InstData::Select { args, .. } if !args.iter().all(|&a| web.has(f, a) || dangling(f, a)) => return None,
                InstData::Call { args, .. } if f.list(args).len() == 4 && !web.has(f, f.list(args)[0]) && !dangling(f, f.list(args)[0]) => {
                    return None;
                }
                _ => {}
            }
        }
        (!retry).then_some(web)
    }
}

/// A constant that stands for no block at all: null, or the aligned address
/// an empty collection has. Nothing is read, written or freed through it.
pub(crate) fn dangling(f: &Function, v: Value) -> bool {
    iconst_of(f, v).is_some_and(|(_, k)| k == 0 || (k.is_power_of_two() && k <= 1 << 29))
}

/// The root or block parameter `v` is computed from by `nonnull` and
/// constant offsets.
fn pointer_source(f: &Function, v: Value, is_root: &dyn Fn(Inst) -> bool) -> Option<Value> {
    let mut v = f.resolve(v);
    for _ in 0..32 {
        match f.value_def(v) {
            ValueDef::Param(b, _) => return (Some(b) != f.entry_block()).then_some(v),
            ValueDef::Result(i, _) if is_root(i) => return Some(v),
            ValueDef::Result(i, _) => match *f.inst(i) {
                InstData::Unary { op: UnaryOp::NonNull, arg, .. } => v = f.resolve(arg),
                InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } if iconst_of(f, y).is_some() => v = f.resolve(x),
                _ => return None,
            },
            ValueDef::Alias(_) => return None,
        }
    }
    None
}

/// The value `v` is an offset from: through `nonnull` and the additions and
/// subtractions on a member of `web`.
pub(crate) fn web_base(f: &Function, web: &Web, v: Value) -> Value {
    let mut v = f.resolve(v);
    if !web.has(f, v) {
        return v;
    }
    for _ in 0..64 {
        let Some(d) = f.value_inst_data(v) else { break };
        match *d {
            InstData::Unary { op: UnaryOp::NonNull, arg, .. } => v = f.resolve(arg),
            InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => v = f.resolve(if web.has(f, x) { x } else { y }),
            InstData::Binary { op: BinaryOp::Isub, args: [x, _] } => v = f.resolve(x),
            _ => break,
        }
        if !web.has(f, v) {
            break;
        }
    }
    v
}
