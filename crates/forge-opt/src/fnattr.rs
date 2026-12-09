//! Interprocedural function attributes, inferred bottom-up.
//!
//! A [`Summary`] says what a call of a function can do to the memory its
//! caller knows about, *if the call returns*:
//! * `no_write`: nothing the caller can observe is written (the function
//!   stores only into its own stack slots), nothing is freed, and no atomic
//!   operation or fence runs (those synchronize with other threads, which
//!   may have written). Memory facts of the caller survive the call. The
//!   call is NOT pure: it may read memory, trap, abort or never return, so
//!   it is never removed, duplicated or moved.
//! * `nocapture` (bit per parameter): the pointer passed there is only used
//!   during the call. It is not stored, returned, turned into anything but
//!   an address (compares aside), or handed to a callee that might keep it.
//!   A stack slot whose address only goes to such parameters is accessed by
//!   the function's own loads/stores and by those calls, nothing else.
//! * `readonly` (bit per parameter, implies `nocapture`): additionally
//!   nothing is written through the pointer.
//!
//! The summary of a function is computed from its body once the early
//! pipeline has run on it (so after its callees were inlined), in the
//! bottom-up order of [`crate::inline`]. A callee without a summary
//! (imported, indirect, or a cycle member that is not final yet) is assumed
//! to do anything; self-recursion is solved optimistically (greatest
//! fixpoint). A `noreturn` call is ignored only when it cannot unwind:
//! nothing runs after it. A call that may unwind hands control to the
//! cleanup code of the caller (a panic formats its message, runs hooks and
//! drops values), so its writes and captures count like any other call.

use std::sync::atomic::{AtomicU64, Ordering};

use forge_ir::*;

use crate::alias::{Base, decompose};
use crate::util::{edge, iconst_of, num_edges};

/// Parameters beyond this index are never `nocapture`/`readonly`.
pub const MAX_ARGS: usize = forge_ir::NOCAPTURE_MAX_ARGS;

#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub struct Summary {
    pub no_write: bool,
    /// The (single, pointer) result is memory allocated by this call: an
    /// object that did not exist before it.
    pub ret_fresh: bool,
    pub nocapture: u32,
    pub readonly: u32,
}

impl Summary {
    #[inline]
    pub fn arg_nocapture(&self, k: usize) -> bool {
        k < MAX_ARGS && self.nocapture >> k & 1 != 0
    }
    /// Nothing is written through argument `k` (and it is not captured).
    #[inline]
    pub fn arg_readonly(&self, k: usize) -> bool {
        self.no_write && self.arg_nocapture(k) || k < MAX_ARGS && self.readonly >> k & 1 != 0
    }
    pub(crate) fn encode(self) -> u64 {
        VALID | (self.no_write as u64) << 62 | (self.ret_fresh as u64) << 61 | (self.nocapture as u64) | (self.readonly as u64) << MAX_ARGS
    }
    fn decode(x: u64) -> Option<Summary> {
        let m = (1u64 << MAX_ARGS) - 1;
        (x & VALID != 0).then_some(Summary {
            no_write: x >> 62 & 1 != 0,
            ret_fresh: x >> 61 & 1 != 0,
            nocapture: (x & m) as u32,
            readonly: (x >> MAX_ARGS & m) as u32,
        })
    }
}

const VALID: u64 = 1 << 63;

/// One summary slot per function of a module, filled as functions finish.
pub struct Summaries {
    v: Vec<AtomicU64>,
    /// What the signature alone promises ([`abi_nocapture`]).
    abi: Vec<u32>,
    /// Functions inferred never to unwind ([`body_nounwind`]); only filled
    /// in for modules with `panic=unwind`.
    nounwind: Vec<std::sync::atomic::AtomicBool>,
}

/// `f` cannot unwind into its caller: every call that is not an invoking
/// call (those unwind into a landing pad of `f`, whose own calls count) is
/// a direct call of a function that does not unwind (`known`, or `f`
/// itself). The landing pad of an invoking call that does not unwind is
/// never entered, and what only such pads lead to (their
/// `_Unwind_Resume`) is not looked at: drop glue that calls itself for a
/// boxed field invokes itself, to free the box if the inner drop unwinds.
pub fn body_nounwind(f: &Function, me: FuncId, decls: &ModuleDecls, known: &dyn Fn(FuncId) -> bool) -> bool {
    let quiet = |callee: FuncId| callee == me || decls.func(callee).nounwind || known(callee);
    let Some(entry) = f.entry_block() else { return true };
    let mut seen = vec![false; f.blocks.len()];
    seen[entry.index()] = true;
    let mut stack = vec![entry];
    while let Some(b) = stack.pop() {
        let invoking = f.invoking_call(b);
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Call { callee, .. } => {
                    if Some(i) != invoking && !quiet(callee) {
                        return false;
                    }
                }
                InstData::CallIndirect { .. } if Some(i) != invoking => return false,
                _ => {}
            }
        }
        let Some(t) = f.terminator(b) else { continue };
        let mut reach = |s: Block| {
            if !std::mem::replace(&mut seen[s.index()], true) {
                stack.push(s);
            }
        };
        match *f.inst(t) {
            InstData::Invoke { normal, unwind, .. } => {
                reach(normal.block);
                if has_unwind_edge(f, invoking, &quiet) {
                    reach(unwind.block);
                }
            }
            _ => f.for_each_dest(t, |bc| reach(bc.block)),
        }
    }
    true
}

fn has_unwind_edge(f: &Function, invoking: Option<Inst>, quiet: &impl Fn(FuncId) -> bool) -> bool {
    invoking.is_some_and(|c| !matches!(*f.inst(c), InstData::Call { callee, .. } if quiet(callee)))
}

/// Evaluate [`body_nounwind`] and collect every non-self, non-declared-nounwind
/// callee encountered on blocks reachable under `known` (both non-invoking and
/// invoking calls). Only changes to those callees can ever flip a `true` result
/// to `false`.
fn body_nounwind_deps(
    f: &Function,
    me: FuncId,
    decls: &ModuleDecls,
    known: &dyn Fn(FuncId) -> bool,
    deps: &mut Vec<u32>,
) -> bool {
    let quiet = |callee: FuncId| callee == me || decls.func(callee).nounwind || known(callee);
    let Some(entry) = f.entry_block() else { return true };
    let mut seen = vec![false; f.blocks.len()];
    seen[entry.index()] = true;
    let mut stack = vec![entry];
    while let Some(b) = stack.pop() {
        let invoking = f.invoking_call(b);
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Call { callee, .. } => {
                    if Some(i) != invoking {
                        if !quiet(callee) {
                            return false;
                        }
                        if callee != me && !decls.func(callee).nounwind {
                            deps.push(callee.index() as u32);
                        }
                    } else if callee != me && !decls.func(callee).nounwind {
                        deps.push(callee.index() as u32);
                    }
                }
                InstData::CallIndirect { .. } if Some(i) != invoking => return false,
                _ => {}
            }
        }
        let Some(t) = f.terminator(b) else { continue };
        let mut reach = |s: Block| {
            if !std::mem::replace(&mut seen[s.index()], true) {
                stack.push(s);
            }
        };
        match *f.inst(t) {
            InstData::Invoke { normal, unwind, .. } => {
                reach(normal.block);
                if has_unwind_edge(f, invoking, &quiet) {
                    reach(unwind.block);
                }
            }
            _ => f.for_each_dest(t, |bc| reach(bc.block)),
        }
    }
    true
}

/// [`body_nounwind`] for a whole module, cycles included (greatest fixpoint).
/// `proven` holds any already settled proofs for this set of bodies.
pub(crate) fn solve_nounwind(bodies: &[Option<Function>], decls: &ModuleDecls, locals_only: bool, proven: &[bool]) -> Vec<bool> {
    let n = decls.funcs.len();
    if !decls.unwind {
        return vec![false; n];
    }
    let mut nu: Vec<bool> = (0..n)
        .map(|i| bodies.get(i).is_some_and(|b| b.is_some()) && (!locals_only || decls.funcs[i].linkage == Linkage::Local))
        .collect();
    let check_ids: Vec<usize> = (0..n)
        .filter(|&i| nu[i] && !proven.get(i).copied().unwrap_or(false))
        .collect();
    let nc = check_ids.len();
    if nc == 0 {
        return nu;
    }
    // Round 1 in parallel: check every candidate against the initial optimistic
    // `nu` and record the callees that each surviving candidate depends on.
    let threads = forge_ir::threads::limit().min(nc / 64 + 1);
    let mut per_cand_deps: Vec<Option<Vec<u32>>> = vec![None; nc];
    if threads <= 1 {
        for (pos, &fi) in check_ids.iter().enumerate() {
            let b = bodies[fi].as_ref().unwrap();
            let mut deps = Vec::new();
            if body_nounwind_deps(b, FuncId::new(fi), decls, &|g| nu[g.index()], &mut deps) {
                deps.sort_unstable();
                deps.dedup();
                per_cand_deps[pos] = Some(deps);
            }
        }
    } else {
        type DepSlot = Vec<(usize, Option<Vec<u32>>)>;
        let chunk = nc.div_ceil(threads);
        let slots: Vec<std::sync::Mutex<DepSlot>> =
            (0..threads).map(|_| std::sync::Mutex::new(Vec::new())).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let nu_ref = &nu;
        let ids_ref = &check_ids;
        forge_ir::threads::run(threads, || {
            loop {
                let cid = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if cid >= threads {
                    break;
                }
                let start = (cid * chunk).min(nc);
                let end = (start + chunk).min(nc);
                let mut local = Vec::with_capacity(end - start);
                for (off, &fi) in ids_ref[start..end].iter().enumerate() {
                    let b = bodies[fi].as_ref().unwrap();
                    let mut deps = Vec::new();
                    if body_nounwind_deps(b, FuncId::new(fi), decls, &|g| nu_ref[g.index()], &mut deps) {
                        deps.sort_unstable();
                        deps.dedup();
                        local.push((start + off, Some(deps)));
                    } else {
                        local.push((start + off, None));
                    }
                }
                *slots[cid].lock().unwrap() = local;
            }
        });
        for slot in slots {
            for (pos, res) in slot.into_inner().unwrap() {
                per_cand_deps[pos] = res;
            }
        }
    }
    let mut callers: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut queue: std::collections::VecDeque<u32> = std::collections::VecDeque::new();
    for (pos, &fi) in check_ids.iter().enumerate() {
        match &per_cand_deps[pos] {
            Some(deps) => {
                for &g in deps {
                    callers[g as usize].push(fi as u32);
                }
            }
            None => {
                nu[fi] = false;
                queue.push_back(fi as u32);
            }
        }
    }
    // Propagate `false` backwards along recorded dependency edges. If a caller
    // remains `true` after an invoking callee flips (opening its unwind pad),
    // record any newly exposed callees from that pad too.
    let mut new_deps = Vec::new();
    while let Some(g) = queue.pop_front() {
        let list = std::mem::take(&mut callers[g as usize]);
        for caller in list {
            let ci = caller as usize;
            if !nu[ci] {
                continue;
            }
            new_deps.clear();
            let b = bodies[ci].as_ref().unwrap();
            if !body_nounwind_deps(b, FuncId::new(ci), decls, &|x| nu[x.index()], &mut new_deps) {
                nu[ci] = false;
                queue.push_back(caller);
            } else {
                new_deps.sort_unstable();
                new_deps.dedup();
                for &dep in &new_deps {
                    if nu[dep as usize] && !callers[dep as usize].contains(&caller) {
                        callers[dep as usize].push(caller);
                    }
                }
            }
        }
    }
    nu
}

/// Publish final local proofs for the machine unwind-table writer.
pub(crate) fn mark_local_nounwind(m: &mut Module) {
    let proofs = solve_nounwind(&m.bodies, &m.decls, true, &[]);
    for (d, proven) in m.decls.funcs.iter_mut().zip(proofs) {
        d.nounwind |= proven;
    }
}

/// Persists inferred per-parameter `nocapture` masks on [`FuncDecl::nocapture`]
/// so codegen can prove local stack addresses do not escape across earlier
/// calls before a tail call.
pub(crate) fn mark_nocapture(m: &mut Module) {
    let Some(sums) = solve_module(&m.bodies, &m.decls) else { return };
    for (i, d) in m.decls.funcs.iter_mut().enumerate() {
        let abi = abi_nocapture(&d.sig);
        d.nocapture = if d.linkage == Linkage::Weak {
            abi
        } else if let Some(s) = sums.get(FuncId::new(i)) {
            s.nocapture | abi
        } else {
            abi
        };
    }
}

/// The parameters the ABI says are not captured: the return slot and
/// values passed by reference (`ArgPurpose`). This holds for any callee,
/// known or not.
pub fn abi_nocapture(sig: &Signature) -> u32 {
    let mut m = 0;
    for (k, p) in sig.params.iter().enumerate().take(MAX_ARGS) {
        if matches!(p.purpose, ArgPurpose::StructReturn | ArgPurpose::ByRef) {
            m |= 1 << k;
        }
    }
    m
}

impl Summaries {
    /// Empty table with the well-known imports filled in.
    pub fn new(decls: &ModuleDecls) -> Summaries {
        let v: Vec<AtomicU64> = decls.funcs.iter().map(|d| AtomicU64::new(well_known(d).map_or(0, Summary::encode))).collect();
        let abi = decls.funcs.iter().map(|d| abi_nocapture(&d.sig)).collect();
        let nounwind = decls.funcs.iter().map(|_| std::sync::atomic::AtomicBool::new(false)).collect();
        Summaries { v, abi, nounwind }
    }
    pub fn set_nounwind(&self, f: FuncId) {
        self.nounwind[f.index()].store(true, Ordering::Release);
    }
    #[inline]
    pub fn nounwind(&self, f: FuncId) -> bool {
        self.nounwind.get(f.index()).is_some_and(|b| b.load(Ordering::Acquire))
    }
    pub fn set(&self, f: FuncId, mut s: Summary) {
        s.nocapture |= self.abi[f.index()];
        self.v[f.index()].store(s.encode(), Ordering::Release);
    }
    /// The summary of `f`, or what its signature promises.
    #[inline]
    pub fn get(&self, f: FuncId) -> Option<Summary> {
        Summary::decode(self.v.get(f.index())?.load(Ordering::Acquire)).or_else(|| self.abi_only(f))
    }
    #[inline]
    pub fn abi_only(&self, f: FuncId) -> Option<Summary> {
        let m = *self.abi.get(f.index())?;
        (m != 0).then_some(Summary { no_write: false, ret_fresh: false, nocapture: m, readonly: 0 })
    }
}

/// A nonreturning call has no continuation only when it cannot unwind.
/// A panic can run user formatting, hooks and cleanups with observable effects.
pub fn ignores_noreturn_call(decls: &ModuleDecls, callee: FuncId) -> bool {
    decls.func(callee).noreturn && !decls.may_unwind(callee)
}

/// Imported functions with known behaviour (exact symbols, see
/// `heapfwd::callee_is`): the libc readers, and the Rust allocation entry
/// points, which hand out fresh memory and write nothing a caller can name.
/// (`__rust_dealloc`/`__rust_realloc` free memory: not `no_write`.)
fn well_known(d: &FuncDecl) -> Option<Summary> {
    if d.linkage != Linkage::Import {
        return None;
    }
    let all = (1u32 << d.sig.params.len().min(MAX_ARGS)) - 1;
    if crate::util::is_pure_backend_intrinsic(d) {
        return Some(Summary { no_write: true, ret_fresh: false, nocapture: all, readonly: all });
    }
    let n = d.name.as_str();
    if matches!(n, "memcmp" | "bcmp" | "strlen") {
        return Some(Summary { no_write: true, ret_fresh: false, nocapture: all, readonly: all });
    }
    let rustc = |name: &str| n == name || n.starts_with("_R") && n.contains("7___rustc") && n.ends_with(&format!("{}_{}", name.len(), name));
    if rustc("__rust_alloc") || rustc("__rust_alloc_zeroed") {
        return Some(Summary { no_write: true, ret_fresh: true, nocapture: 0, readonly: 0 });
    }
    if rustc("__rust_no_alloc_shim_is_unstable_v2") {
        return Some(Summary { no_write: true, ret_fresh: false, nocapture: 0, readonly: 0 });
    }
    if rustc("__rust_realloc") {
        // The old block is gone; the result is a new object.
        return Some(Summary { no_write: false, ret_fresh: true, nocapture: 0, readonly: 0 });
    }
    None
}

/// What a pass may read of the table. During the bottom-up phase only
/// summaries that are guaranteed final are visible, so that the result does
/// not depend on thread timing: not the function's own, and not those of
/// functions the scheduler does not order (recursion heads: calls to them
/// from their cycle are not dependencies, and inlining spreads such calls).
#[derive(Copy, Clone)]
pub struct AttrView<'a> {
    pub table: &'a Summaries,
    /// `(unordered functions, the function being optimized)`; `None` once
    /// every summary is final.
    pub hidden: Option<(&'a BitSet, FuncId)>,
}

thread_local! {
    static QUERIES: std::cell::RefCell<Option<rustc_hash::FxHashSet<FuncId>>> = const { std::cell::RefCell::new(None) };
}

/// Track precisely which summaries a cached bottom-up pass consulted,
/// including indirect calls it resolved while rewriting the function.
pub(crate) fn track_queries<R>(f: impl FnOnce() -> R) -> (R, Vec<FuncId>) {
    struct Restore(Option<rustc_hash::FxHashSet<FuncId>>);
    impl Drop for Restore {
        fn drop(&mut self) { QUERIES.replace(self.0.take()); }
    }
    let _guard = Restore(QUERIES.replace(Some(Default::default())));
    let result = f();
    let reads = QUERIES.take().unwrap().into_iter().collect();
    (result, reads)
}

#[inline]
fn note_query(id: FuncId) {
    QUERIES.with_borrow_mut(|reads| {
        if let Some(reads) = reads { reads.insert(id); }
    });
}

impl AttrView<'_> {
    #[inline]
    pub fn get(&self, g: FuncId) -> Option<Summary> {
        note_query(g);
        if let Some((unordered, me)) = self.hidden
            && (g == me || unordered.contains(g.index()))
        {
            return self.table.abi_only(g);
        }
        self.table.get(g)
    }
    /// `g` was inferred never to unwind (same visibility rule).
    #[inline]
    pub fn nounwind(&self, g: FuncId) -> bool {
        note_query(g);
        if let Some((unordered, me)) = self.hidden
            && (g == me || unordered.contains(g.index()))
        {
            return false;
        }
        self.table.nounwind(g)
    }
}

/// The summary of `callee` for a pass (none without module context).
#[inline]
pub fn summary_of(cx: &crate::PassCtx, callee: FuncId) -> Option<Summary> {
    cx.attrs.as_ref().and_then(|a| a.get(callee))
}

/// Whether instruction `d` may write memory the function's caller-visible
/// facts are about, or synchronize with another thread: `writes_memory`
/// minus calls of `no_write` functions.
#[inline]
pub fn inst_clobbers(cx: &crate::PassCtx, d: &InstData) -> bool {
    match *d {
        InstData::Call { callee, .. } => !summary_of(cx, callee).is_some_and(|s| s.no_write),
        _ => d.writes_memory(),
    }
}

/// [`inst_clobbers`] for any instruction of a block.
pub fn block_clobbers(f: &Function, cx: &crate::PassCtx, b: Block) -> bool {
    f.block_insts(b).iter().any(|&i| inst_clobbers(cx, f.inst(i)))
}

/// The reachable CFG after ignoring unwind edges that cannot be taken.
struct EffectPaths {
    live: BitSet,
    no_unwind: BitSet,
}

impl EffectPaths {
    fn new(f: &Function, quiet: &impl Fn(FuncId) -> bool) -> Option<Self> {
        if !f.has_invoke() {
            return None;
        }
        let entry = f.entry_block()?;
        let mut paths = Self { live: BitSet::new(f.blocks.len()), no_unwind: BitSet::new(f.blocks.len()) };
        let mut stack = vec![entry];
        let mut pruned = false;
        while let Some(b) = stack.pop() {
            if !paths.live.insert(b.index()) {
                continue;
            }
            let Some(t) = f.terminator(b) else { continue };
            match *f.inst(t) {
                InstData::Invoke { normal, .. } if !has_unwind_edge(f, f.invoking_call(b), quiet) => {
                    paths.no_unwind.insert(b.index());
                    stack.push(normal.block);
                    pruned = true;
                }
                _ => f.for_each_dest(t, |dest| stack.push(dest.block)),
            }
        }
        pruned.then_some(paths)
    }
}

/// Computes the summary of `f` (function `me`); `lookup` gives the
/// summaries of its callees that are final.
pub fn summarize(f: &Function, me: FuncId, decls: &ModuleDecls, lookup: &dyn Fn(FuncId) -> Option<Summary>) -> Option<Summary> {
    summarize_on_paths(f, me, decls, lookup, None)
}

#[derive(Default)]
struct FnAttrScratch {
    taint: Vec<u32>,
    taint2: Vec<u32>,
    root: Vec<u8>,
    seen: Vec<bool>,
}

thread_local! {
    static FNATTR_SCRATCH: std::cell::RefCell<FnAttrScratch> = std::cell::RefCell::new(FnAttrScratch::default());
}

fn recycle_scratch(sc: FnAttrScratch) {
    if sc.taint.capacity() <= 1 << 16
        && sc.taint2.capacity() <= 1 << 16
        && sc.root.capacity() <= 1 << 16
        && sc.seen.capacity() <= 1 << 16
    {
        let _ = FNATTR_SCRATCH.try_with(|s| *s.borrow_mut() = sc);
    }
}

const FNATTR_ROOT_UNSET: u8 = u8::MAX - 1;
const FNATTR_ROOT_MIXED: u8 = u8::MAX;

#[inline]
fn meet_fnattr_root(a: u8, b: u8) -> u8 {
    if a == FNATTR_ROOT_UNSET {
        b
    } else if b == FNATTR_ROOT_UNSET || a == b {
        a
    } else {
        FNATTR_ROOT_MIXED
    }
}

/// Refines `taint` when a function subtracts two pointers cleanly derived from
/// the same pointer parameter (`p_end - p_start`, e.g. slice length passed to
/// `memcpy`). Shifting `param_k` by `+delta` shifts both operands by `+delta`,
/// so `p_end - p_start` is invariant under `param_k` as long as `param_k`'s
/// numeric address is not leaked into comparisons or control flow.
fn cancel_same_root_subs(
    f: &Function,
    entry: Block,
    ptrs: u32,
    paths: Option<&EffectPaths>,
    sc: &mut FnAttrScratch,
) {
    let nv = f.values.len();
    sc.root.clear();
    sc.root.resize(nv, FNATTR_ROOT_MIXED);
    for (k, &p) in f.block_params(entry).iter().enumerate().take(MAX_ARGS) {
        if ptrs >> k & 1 != 0 {
            sc.root[p.index()] = k as u8;
        }
    }
    for &b in &f.layout {
        if b == entry || paths.is_some_and(|p| !p.live.contains(b.index())) {
            continue;
        }
        for &pv in f.block_params(b) {
            sc.root[pv.index()] = FNATTR_ROOT_UNSET;
        }
    }
    // 1. Compute clean affine roots (`param_k + offset_independent_of_k`) using
    //    the conservative raw `sc.taint`.
    let mut converged = false;
    for round in 0..32 {
        let mut changed = false;
        let mut has_back = false;
        if round == 0 {
            sc.seen.fill(false);
        }
        for &b in &f.layout {
            if paths.is_some_and(|p| !p.live.contains(b.index())) {
                continue;
            }
            if round == 0 {
                sc.seen[b.index()] = true;
            }
            for &i in f.block_insts(b) {
                let d = f.inst(i);
                match *d {
                    InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } | InstData::Invoke { .. } => {
                        let count = if paths.is_some_and(|p| p.no_unwind.contains(b.index())) { 1 } else { num_edges(f, i) };
                        for e in 0..count {
                            let bc = edge(f, i, e);
                            if round == 0 && sc.seen[bc.block.index()] {
                                has_back = true;
                            }
                            for (k, &a) in f.list(bc.args).iter().enumerate() {
                                let pv = f.block_params(bc.block)[k];
                                let m = meet_fnattr_root(sc.root[pv.index()], sc.root[f.resolve(a).index()]);
                                if m != sc.root[pv.index()] {
                                    sc.root[pv.index()] = m;
                                    changed = true;
                                }
                            }
                        }
                    }
                    InstData::Unary { op: UnaryOp::NonNull, arg, .. } => {
                        let r = sc.root[f.resolve(arg).index()];
                        let dst = f.first_result(i).index();
                        if sc.root[dst] != r {
                            sc.root[dst] = r;
                            changed = true;
                        }
                    }
                    InstData::Select { args: [a, b_val], .. } => {
                        let r = meet_fnattr_root(sc.root[f.resolve(a).index()], sc.root[f.resolve(b_val).index()]);
                        let dst = f.first_result(i).index();
                        if sc.root[dst] != r {
                            sc.root[dst] = r;
                            changed = true;
                        }
                    }
                    InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                        let (x, y) = (f.resolve(x), f.resolve(y));
                        let (rx, ry) = (sc.root[x.index()], sc.root[y.index()]);
                        let r = if (rx as usize) < MAX_ARGS && sc.taint[y.index()] & (1u32 << rx) == 0 {
                            rx
                        } else if (ry as usize) < MAX_ARGS && sc.taint[x.index()] & (1u32 << ry) == 0 {
                            ry
                        } else {
                            FNATTR_ROOT_MIXED
                        };
                        let dst = f.first_result(i).index();
                        if sc.root[dst] != r {
                            sc.root[dst] = r;
                            changed = true;
                        }
                    }
                    InstData::Binary { op: BinaryOp::Isub, args: [x, y] } => {
                        let (x, y) = (f.resolve(x), f.resolve(y));
                        let rx = sc.root[x.index()];
                        let r = if (rx as usize) < MAX_ARGS && sc.taint[y.index()] & (1u32 << rx) == 0 {
                            rx
                        } else {
                            FNATTR_ROOT_MIXED
                        };
                        let dst = f.first_result(i).index();
                        if sc.root[dst] != r {
                            sc.root[dst] = r;
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        if !changed || (round == 0 && !has_back) {
            converged = true;
            break;
        }
    }
    if !converged {
        return;
    }
    // 2. Check which pointer params may leak numeric address bits via compares
    //    or control flow (other than same-root pointer compares or null checks).
    let mut leaked = 0u32;
    let is_zero = |v: Value| iconst_of(f, v).is_some_and(|(_, k)| k == 0);
    for &b in &f.layout {
        if paths.is_some_and(|p| !p.live.contains(b.index())) {
            continue;
        }
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Icmp { cc, args: [x, y] } => {
                    let (x, y) = (f.resolve(x), f.resolve(y));
                    let (rx, ry) = (sc.root[x.index()], sc.root[y.index()]);
                    let (tx, ty) = (sc.taint[x.index()], sc.taint[y.index()]);
                    if (rx as usize) < MAX_ARGS
                        && rx == ry
                        && matches!(cc, IntCC::Eq | IntCC::Ne | IntCC::Ult | IntCC::Ule | IntCC::Ugt | IntCC::Uge)
                    {
                        leaked |= (tx | ty) & !(1u32 << rx);
                    } else if matches!(cc, IntCC::Eq | IntCC::Ne) && (rx as usize) < MAX_ARGS && is_zero(y) {
                        leaked |= tx & !(1u32 << rx);
                    } else if matches!(cc, IntCC::Eq | IntCC::Ne) && (ry as usize) < MAX_ARGS && is_zero(x) {
                        leaked |= ty & !(1u32 << ry);
                    } else {
                        leaked |= tx | ty;
                    }
                }
                InstData::Fcmp { args: [x, y], .. } => {
                    leaked |= sc.taint[f.resolve(x).index()] | sc.taint[f.resolve(y).index()];
                }
                InstData::Brif { cond, .. } => {
                    leaked |= sc.taint[f.resolve(cond).index()];
                }
                InstData::Select { cond, .. } => {
                    leaked |= sc.taint[f.resolve(cond).index()];
                }
                InstData::Switch { arg, .. } => {
                    leaked |= sc.taint[f.resolve(arg).index()];
                }
                _ => {}
            }
        }
    }
    // Verify at least one `isub` actually cancels a non-leaked param bit.
    let mut can_cancel = false;
    for &b in &f.layout {
        if paths.is_some_and(|p| !p.live.contains(b.index())) {
            continue;
        }
        for &i in f.block_insts(b) {
            if let InstData::Binary { op: BinaryOp::Isub, args: [x, y] } = *f.inst(i) {
                let rx = sc.root[f.resolve(x).index()];
                if (rx as usize) < MAX_ARGS && rx == sc.root[f.resolve(y).index()] && leaked & (1u32 << rx) == 0 {
                    can_cancel = true;
                    break;
                }
            }
        }
        if can_cancel {
            break;
        }
    }
    if !can_cancel {
        return;
    }
    // 3. Recompute monotone taint with same-root `isub` cancellation applied.
    sc.taint2.clear();
    sc.taint2.resize(nv, 0);
    for (k, &p) in f.block_params(entry).iter().enumerate().take(MAX_ARGS) {
        if ptrs >> k & 1 != 0 {
            sc.taint2[p.index()] = 1 << k;
        }
    }
    for round in 0..=32 {
        if round == 32 {
            return;
        }
        let mut changed = false;
        let mut has_back = false;
        if round == 0 {
            sc.seen.fill(false);
        }
        for &b in &f.layout {
            if paths.is_some_and(|p| !p.live.contains(b.index())) {
                continue;
            }
            if round == 0 {
                sc.seen[b.index()] = true;
            }
            for &i in f.block_insts(b) {
                let d = f.inst(i);
                match *d {
                    InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } | InstData::Invoke { .. } => {
                        let count = if paths.is_some_and(|p| p.no_unwind.contains(b.index())) { 1 } else { num_edges(f, i) };
                        for e in 0..count {
                            let bc = edge(f, i, e);
                            if round == 0 && sc.seen[bc.block.index()] {
                                has_back = true;
                            }
                            for (k, &a) in f.list(bc.args).iter().enumerate() {
                                let t = sc.taint2[f.resolve(a).index()];
                                let pv = f.block_params(bc.block)[k];
                                if t & !sc.taint2[pv.index()] != 0 {
                                    sc.taint2[pv.index()] |= t;
                                    changed = true;
                                }
                            }
                        }
                    }
                    InstData::Iconst { .. }
                    | InstData::Fconst { .. }
                    | InstData::Vconst { .. }
                    | InstData::StackAddr { .. }
                    | InstData::SymbolAddr { .. }
                    | InstData::TlsAddr { .. }
                    | InstData::VariadicStart
                    | InstData::LandingPad
                    | InstData::Fence { .. }
                    | InstData::Trap { .. }
                    | InstData::Icmp { .. }
                    | InstData::Fcmp { .. }
                    | InstData::Load { .. }
                    | InstData::AtomicLoad { .. }
                    | InstData::AtomicRmw { .. }
                    | InstData::AtomicCas { .. }
                    | InstData::Call { .. }
                    | InstData::CallIndirect { .. } => {}
                    InstData::Binary { op: BinaryOp::Isub, args: [x, y] } => {
                        let (x, y) = (f.resolve(x), f.resolve(y));
                        let mut t = sc.taint2[x.index()] | sc.taint2[y.index()];
                        let rx = sc.root[x.index()];
                        if (rx as usize) < MAX_ARGS && rx == sc.root[y.index()] && leaked & (1u32 << rx) == 0 {
                            t &= !(1u32 << rx);
                        }
                        if t != 0 {
                            let r = f.first_result(i);
                            if t & !sc.taint2[r.index()] != 0 {
                                sc.taint2[r.index()] |= t;
                                changed = true;
                            }
                        }
                    }
                    _ => {
                        if f.num_results(i) == 0 {
                            continue;
                        }
                        let mut t = 0;
                        f.for_each_arg(i, |v| t |= sc.taint2[f.resolve(v).index()]);
                        if t != 0 {
                            for r in f.inst_results(i) {
                                if t & !sc.taint2[r.index()] != 0 {
                                    sc.taint2[r.index()] |= t;
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        if !changed || (round == 0 && !has_back) {
            break;
        }
    }
    std::mem::swap(&mut sc.taint, &mut sc.taint2);
}

fn summarize_on_paths(
    f: &Function,
    me: FuncId,
    decls: &ModuleDecls,
    lookup: &dyn Fn(FuncId) -> Option<Summary>,
    paths: Option<&EffectPaths>,
) -> Option<Summary> {
    let entry = f.entry_block()?;
    let d = decls.func(me);
    let params = f.block_params(entry);
    if f.sig.variadic_from.is_some() || f.sig != d.sig || params.len() != f.sig.params.len() {
        return None;
    }
    let mut ptrs = 0u32;
    let ptr_ty = f.ptr_ty();
    for (k, &p) in params.iter().enumerate().take(MAX_ARGS) {
        if f.value_type(p) == ptr_ty {
            ptrs |= 1 << k;
        }
    }
    if ptrs == 0 {
        let assume = Summary { no_write: true, ret_fresh: false, nocapture: 0, readonly: 0 };
        let s = effects(f, me, decls, lookup, &|_| 0, assume, paths);
        return Some(Summary { no_write: s.no_write, ret_fresh: false, nocapture: 0, readonly: 0 });
    }
    let mut sc = FNATTR_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    // Taint: which pointer params each value is computed from.
    sc.taint.clear();
    sc.taint.resize(f.values.len(), 0);
    let taint = &mut sc.taint;
    for (k, &p) in params.iter().enumerate().take(MAX_ARGS) {
        if ptrs >> k & 1 != 0 {
            taint[p.index()] = 1 << k;
        }
    }
    let mut recursive = false;
    let mut has_tainted_sub = false;
    {
        sc.seen.clear();
        sc.seen.resize(f.blocks.len(), false);
        let seen = &mut sc.seen;
        let mut rounds = 0;
        loop {
            let mut changed = false;
            let mut has_back = false;
            for &b in &f.layout {
                if paths.is_some_and(|p| !p.live.contains(b.index())) {
                    continue;
                }
                if rounds == 0 {
                    seen[b.index()] = true;
                }
                for &i in f.block_insts(b) {
                    let d = f.inst(i);
                    match d {
                        InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } | InstData::Invoke { .. } => {
                            let count = if paths.is_some_and(|p| p.no_unwind.contains(b.index())) { 1 } else { num_edges(f, i) };
                            for e in 0..count {
                                let bc = edge(f, i, e);
                                if rounds == 0 && seen[bc.block.index()] {
                                    has_back = true;
                                }
                                for (k, &a) in f.list(bc.args).iter().enumerate() {
                                    let t = taint[f.resolve(a).index()];
                                    let pv = f.block_params(bc.block)[k];
                                    if t & !taint[pv.index()] != 0 {
                                        taint[pv.index()] |= t;
                                        changed = true;
                                    }
                                }
                            }
                        }
                        // The result says nothing about where the pointer points.
                        InstData::Iconst { .. }
                        | InstData::Fconst { .. }
                        | InstData::Vconst { .. }
                        | InstData::StackAddr { .. }
                        | InstData::SymbolAddr { .. }
                        | InstData::TlsAddr { .. }
                        | InstData::VariadicStart
                        | InstData::LandingPad
                        | InstData::Fence { .. }
                        | InstData::Trap { .. }
                        | InstData::Icmp { .. }
                        | InstData::Fcmp { .. }
                        | InstData::Load { .. }
                        | InstData::AtomicLoad { .. }
                        | InstData::AtomicRmw { .. }
                        | InstData::AtomicCas { .. }
                        | InstData::CallIndirect { .. } => {}
                        InstData::Call { callee, .. } => {
                            recursive |= *callee == me;
                        }
                        _ => {
                            if f.num_results(i) == 0 {
                                continue;
                            }
                            if let InstData::Binary { op: BinaryOp::Isub, args: [x, y] } = *d {
                                let (tx, ty) = (taint[f.resolve(x).index()], taint[f.resolve(y).index()]);
                                if tx & ty != 0 {
                                    has_tainted_sub = true;
                                }
                            }
                            let mut t = 0;
                            f.for_each_arg(i, |v| t |= taint[f.resolve(v).index()]);
                            if t != 0 {
                                for r in f.inst_results(i) {
                                    if t & !taint[r.index()] != 0 {
                                        taint[r.index()] |= t;
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if !changed || (rounds == 0 && !has_back) {
                break;
            }
            rounds += 1;
            if rounds > 32 {
                recycle_scratch(sc);
                return Some(Summary::default());
            }
        }
    }
    if has_tainted_sub {
        cancel_same_root_subs(f, entry, ptrs, paths, &mut sc);
    }
    // Self-recursion: assume the best and shrink until stable.
    let mut assume = Summary { no_write: true, ret_fresh: false, nocapture: ptrs, readonly: ptrs };
    let mut res = Summary::default();
    for _ in 0..(2 * MAX_ARGS + 2) {
        let s = {
            let t = |v: Value| sc.taint[f.resolve(v).index()];
            effects(f, me, decls, lookup, &t, assume, paths)
        };
        let s = Summary { no_write: s.no_write && assume.no_write, ret_fresh: false, nocapture: s.nocapture & assume.nocapture, readonly: s.readonly & assume.readonly };
        if !recursive || s == assume {
            res = s;
            break;
        }
        assume = s;
    }
    recycle_scratch(sc);
    Some(res)
}

/// One evaluation of the body with `me_sum` assumed for self calls.
fn effects(
    f: &Function,
    me: FuncId,
    decls: &ModuleDecls,
    lookup: &dyn Fn(FuncId) -> Option<Summary>,
    t: &dyn Fn(Value) -> u32,
    me_sum: Summary,
    paths: Option<&EffectPaths>,
) -> Summary {
    let entry = f.entry_block().unwrap();
    let mut ptrs = 0u32;
    let ptr_ty = f.ptr_ty();
    for (k, &p) in f.block_params(entry).iter().enumerate().take(MAX_ARGS) {
        if f.value_type(p) == ptr_ty {
            ptrs |= 1 << k;
        }
    }
    let mut captured = 0u32;
    let mut written = 0u32;
    let mut writes = false;
    let own_slot = |addr: Value| matches!(decompose(f, addr, 0).0, Base::Slot(_));
    for (b, i) in f.layout_insts() {
        if paths.is_some_and(|p| !p.live.contains(b.index())) {
            continue;
        }
        match *f.inst(i) {
            InstData::Load { .. } => {}
            InstData::Store { value, addr, .. } => {
                captured |= t(value);
                written |= t(addr);
                writes |= !own_slot(addr);
            }
            InstData::MemOp { kind, args: [dst, src, len] } => {
                written |= t(dst);
                captured |= t(len);
                if kind == MemOpKind::Set {
                    captured |= t(src);
                }
                writes |= !own_slot(dst);
            }
            InstData::AtomicLoad { .. } | InstData::Fence { .. } => writes = true,
            InstData::AtomicStore { value, addr, .. } | InstData::AtomicRmw { value, addr, .. } => {
                captured |= t(value);
                written |= t(addr);
                writes = true;
            }
            InstData::AtomicCas { addr, expected, replacement, .. } => {
                captured |= t(expected) | t(replacement);
                written |= t(addr);
                writes = true;
            }
            InstData::Call { callee, args } => {
                // Nothing of this function runs after a call that neither
                // returns nor unwinds (with unwinding, the caller's cleanup
                // code runs after a panicking callee wrote or kept pointers).
                if ignores_noreturn_call(decls, callee) {
                    continue;
                }
                let s = if callee == me { Some(me_sum) } else { lookup(callee) };
                match s {
                    Some(s) => {
                        writes |= !s.no_write;
                        for (j, &a) in f.list(args).iter().enumerate() {
                            let ta = t(a);
                            if ta == 0 {
                                continue;
                            }
                            if !s.arg_nocapture(j) {
                                captured |= ta;
                            }
                            if !s.arg_readonly(j) {
                                written |= ta;
                            }
                        }
                    }
                    None => {
                        writes = true;
                        for &a in f.list(args) {
                            captured |= t(a);
                        }
                    }
                }
            }
            InstData::CallIndirect { sig, callee, args } => {
                writes = true;
                captured |= t(callee);
                let abi = abi_nocapture(&f.sigs[sig.index()]);
                for (j, &a) in f.list(args).iter().enumerate() {
                    if j < MAX_ARGS && abi >> j & 1 != 0 {
                        written |= t(a);
                    } else {
                        captured |= t(a);
                    }
                }
            }
            InstData::Return { args } => {
                for &a in f.list(args) {
                    captured |= t(a);
                }
            }
            InstData::Switch { arg, .. } => captured |= t(arg),
            // Pure computations carry the taint to their results; a branch
            // on a pointer (null test) keeps nothing.
            _ => {}
        }
        if writes && captured == ptrs {
            break;
        }
    }
    let nocapture = ptrs & !captured;
    Summary { no_write: !writes, ret_fresh: false, nocapture, readonly: nocapture & !written }
}

/// Summaries of a whole module at once, cycles included: every function
/// starts with the best summary and loses what its body (given the current
/// summaries of its callees) does not support, until nothing changes — the
/// greatest fixpoint. It is sound because each property fails at one
/// instruction of one body (a store, a kept pointer), which the summary of
/// that body reports whatever is assumed of its callees, and the callers'
/// summaries follow.
///
/// If parallel initialization leads to too many visits, restart with the
/// serial callee-first order. Both orders converge to the same fixpoint.
pub fn solve_module(bodies: &[Option<Function>], decls: &ModuleDecls) -> Option<Summaries> {
    solve_module_with_threads(bodies, decls, forge_ir::threads::limit())
}

fn solve_module_with_threads(bodies: &[Option<Function>], decls: &ModuleDecls, thread_limit: usize) -> Option<Summaries> {
    let n = decls.funcs.len();
    let all = (1u32 << MAX_ARGS) - 1;
    let top = Summary { no_write: true, ret_fresh: false, nocapture: all, readonly: all };
    let abi: Vec<u32> = decls.funcs.iter().map(|d| abi_nocapture(&d.sig)).collect();
    let abi_only = |i: usize| (abi[i] != 0).then_some(Summary { no_write: false, ret_fresh: false, nocapture: abi[i], readonly: 0 });
    let mut cur: Vec<Option<Summary>> =
        (0..n).map(|i| if bodies.get(i).is_some_and(|b| b.is_some()) { Some(top) } else { well_known(&decls.funcs[i]).or(abi_only(i)) }).collect();
    // Effects in a dead cleanup should not prevent proving readonly or
    // nocapture. Infer nounwind from local bodies because a call to an
    // interposable definition might behave differently at runtime.
    let local_nounwind = if decls.unwind { solve_nounwind(bodies, decls, true, &[]) } else { Vec::new() };
    let quiet = |g: FuncId| decls.func(g).nounwind || local_nounwind[g.index()];
    let mut callers: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut callees: Vec<Vec<u32>> = vec![Vec::new(); n];
    let defined: Vec<usize> = (0..n).filter(|&i| bodies.get(i).is_some_and(|b| b.is_some())).collect();
    let nd = defined.len();
    let threads = thread_limit.min(nd / 32 + 1);
    let mut queued = BitSet::new(n);
    let mut queue: std::collections::VecDeque<u32> = std::collections::VecDeque::new();
    if threads <= 1 {
        for &i in &defined {
            let b = bodies[i].as_ref().unwrap();
            for (_, inst) in b.layout_insts() {
                if let InstData::Call { callee, .. } = *b.inst(inst) {
                    let g = callee.index();
                    if g != i && bodies.get(g).is_some_and(|x| x.is_some()) && !callees[i].contains(&(g as u32)) {
                        callees[i].push(g as u32);
                        callers[g].push(i as u32);
                    }
                }
            }
        }
        // Callees first (DFS post-order), so that most functions are final
        // after one visit.
        let mut order: Vec<u32> = Vec::with_capacity(nd);
        let mut state = vec![0u8; n];
        let mut stack: Vec<(u32, usize)> = Vec::new();
        for &root in &defined {
            if state[root] != 0 {
                continue;
            }
            state[root] = 1;
            stack.push((root as u32, 0));
            while let Some(&mut (v, ref mut k)) = stack.last_mut() {
                if let Some(&w) = callees[v as usize].get(*k) {
                    *k += 1;
                    if state[w as usize] == 0 {
                        state[w as usize] = 1;
                        stack.push((w, 0));
                    }
                } else {
                    order.push(v);
                    stack.pop();
                }
            }
        }
        for f in order {
            queued.insert(f as usize);
            queue.push_back(f);
        }
    } else {
        // Round 1 in parallel: compute each function's initial summary against
        // the `top` lattice (plus known/ABI imports) and extract direct callees
        // in one pass. Because the fixpoint operator is monotone on a finite
        // lattice, only callers of functions whose summary changed from `top`
        // can change in subsequent rounds.
        let init_cur = &cur;
        type Round1Result = (Option<Summary>, Vec<u32>);
        let round1: Vec<std::sync::Mutex<Option<Round1Result>>> =
            (0..nd).map(|_| std::sync::Mutex::new(None)).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        forge_ir::threads::run(threads, || {
            loop {
                let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if k >= nd {
                    break;
                }
                let fi = defined[k];
                let body = bodies[fi].as_ref().unwrap();
                let mut f_callees: Vec<u32> = Vec::new();
                for (_, inst) in body.layout_insts() {
                    if let InstData::Call { callee, .. } = *body.inst(inst) {
                        let g = callee.index();
                        if g != fi && bodies.get(g).is_some_and(|x| x.is_some()) && !f_callees.contains(&(g as u32)) {
                            f_callees.push(g as u32);
                        }
                    }
                }
                let paths = if decls.unwind { EffectPaths::new(body, &quiet) } else { None };
                let s = summarize_on_paths(body, FuncId::new(fi), decls, &|g| init_cur.get(g.index()).copied().flatten(), paths.as_ref());
                let new = match (s, init_cur[fi]) {
                    (Some(s), Some(o)) => Some(Summary {
                        no_write: s.no_write && o.no_write,
                        ret_fresh: false,
                        nocapture: (s.nocapture & o.nocapture) | abi[fi],
                        readonly: s.readonly & o.readonly,
                    }),
                    _ => abi_only(fi),
                };
                *round1[k].lock().unwrap() = Some((new, f_callees));
            }
        });
        let mut wave: Vec<u32> = Vec::new();
        let mut changed_r1 = Vec::new();
        for (k, slot) in round1.into_iter().enumerate() {
            let fi = defined[k];
            let (new, f_callees) = slot.into_inner().unwrap().unwrap();
            for &g in &f_callees {
                callers[g as usize].push(fi as u32);
            }
            callees[fi] = f_callees;
            if new != cur[fi] {
                cur[fi] = new;
                changed_r1.push(fi);
            }
        }
        for fi in changed_r1 {
            for &c in &callers[fi] {
                let ci = c as usize;
                if cur[ci] != abi_only(ci) && queued.insert(ci) {
                    wave.push(c);
                }
            }
        }
        // Wave-parallel Jacobi refinement while enough functions are dirty.
        // Because the operator is monotone on a finite lattice, synchronous
        // waves converge to the exact same greatest fixpoint.
        let mut wave_budget = 16 * nd + 1024;
        while wave.len() >= 16 {
            if wave_budget < wave.len() {
                return solve_module_with_threads(bodies, decls, 1);
            }
            wave_budget -= wave.len();
            for &c in &wave {
                queued.remove(c as usize);
            }
            let nw = wave.len();
            let w_threads = threads.min(nw / 8 + 1);
            let cur_ref = &cur;
            let wave_ref = &wave;
            let out_wave: Vec<std::sync::Mutex<Option<Option<Summary>>>> =
                (0..nw).map(|_| std::sync::Mutex::new(None)).collect();
            let next = std::sync::atomic::AtomicUsize::new(0);
            forge_ir::threads::run(w_threads, || {
                loop {
                    let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if k >= nw {
                        break;
                    }
                    let fi = wave_ref[k] as usize;
                    let old = cur_ref[fi];
                    if old == abi_only(fi) {
                        continue;
                    }
                    let body = bodies[fi].as_ref().unwrap();
                    let paths = if decls.unwind { EffectPaths::new(body, &quiet) } else { None };
                    let s = summarize_on_paths(body, FuncId::new(fi), decls, &|g| cur_ref.get(g.index()).copied().flatten(), paths.as_ref());
                    let new = match (s, old) {
                        (Some(s), Some(o)) => Some(Summary {
                            no_write: s.no_write && o.no_write,
                            ret_fresh: false,
                            nocapture: (s.nocapture & o.nocapture) | abi[fi],
                            readonly: s.readonly & o.readonly,
                        }),
                        _ => abi_only(fi),
                    };
                    if new != old {
                        *out_wave[k].lock().unwrap() = Some(new);
                    }
                }
            });
            let mut next_wave: Vec<u32> = Vec::new();
            for (k, slot) in out_wave.into_iter().enumerate() {
                if let Some(new) = slot.into_inner().unwrap() {
                    let fi = wave[k] as usize;
                    cur[fi] = new;
                    for &c in &callers[fi] {
                        let ci = c as usize;
                        if cur[ci] != abi_only(ci) && queued.insert(ci) {
                            next_wave.push(c);
                        }
                    }
                }
            }
            wave = next_wave;
        }
        for c in wave {
            queue.push_back(c);
        }
    }
    let mut budget = 16 * nd + 1024;
    while let Some(fi) = queue.pop_front() {
        let fi = fi as usize;
        queued.remove(fi);
        let old = cur[fi];
        if old == abi_only(fi) {
            continue;
        }
        if threads > 1 {
            if budget == 0 {
                return solve_module_with_threads(bodies, decls, 1);
            }
            budget -= 1;
        }
        let body = bodies[fi].as_ref().unwrap();
        let paths = if decls.unwind { EffectPaths::new(body, &quiet) } else { None };
        let s = summarize_on_paths(body, FuncId::new(fi), decls, &|g| cur.get(g.index()).copied().flatten(), paths.as_ref());
        let new = match (s, old) {
            (Some(s), Some(o)) => Some(Summary {
                no_write: s.no_write && o.no_write,
                ret_fresh: false,
                nocapture: (s.nocapture & o.nocapture) | abi[fi],
                readonly: s.readonly & o.readonly,
            }),
            _ => abi_only(fi),
        };
        if new != old {
            cur[fi] = new;
            for &c in &callers[fi] {
                let ci = c as usize;
                if cur[ci] != abi_only(ci) && queued.insert(ci) {
                    queue.push_back(c);
                }
            }
        }
    }
    let nounwind = solve_nounwind(bodies, decls, false, &local_nounwind).into_iter().map(std::sync::atomic::AtomicBool::new).collect();
    let out = Summaries { v: (0..n).map(|_| AtomicU64::new(0)).collect(), abi, nounwind };
    for (i, s) in cur.iter().enumerate() {
        if let Some(s) = s {
            out.set(FuncId::new(i), *s);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Interpreter, Val, check_refines, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module};

    const RECURSION: &str = r#"
unwind
decl @opaque(i64) import
data @word local rodata align 8 = "\2a\00\00\00\00\00\00\00"
func @a(i64, i8) -> i64 local noinline {
block0(v0: i64, v1: i8):
  brif v1, block1, block4
block1:
  v2 = iconst.i8 0
  v3 = call @relay(v0, v2)
  invoke block2, catch block3
block2:
  return v3
block3: cold
  v4 = landingpad
  call @opaque(v0)
  return v4
block4:
  v5 = load.i64 v0
  return v5
}
func @relay(i64, i8) -> i64 local noinline {
block0(v0: i64, v1: i8):
  v2 = call @b(v0, v1)
  return v2
}
func @b(i64, i8) -> i64 local noinline {
block0(v0: i64, v1: i8):
  v2 = call @a(v0, v1)
  return v2
}
func @f(i64, i8) -> i64 export {
block0(v0: i64, v1: i8):
  v2 = load.i64 v0
  v3 = call @a(v0, v1)
  v4 = load.i64 v0
  v5 = iadd v2, v3
  v6 = iadd v5, v4
  return v6
}
"#;

    #[test]
    fn dead_catch_in_recursive_readers_does_not_clobber_memory() {
        let orig = parse_module(RECURSION).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let table = solve_module(&m.bodies, &m.decls).unwrap();
        for name in ["a", "relay", "b"] {
            let func = m.decls.func_by_name(name).unwrap();
            let s = table.get(func).unwrap();
            assert!(table.nounwind(func) && s.no_write && s.arg_nocapture(0) && s.arg_readonly(0), "{name}: {s:?}");
        }
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: Some(AttrView { table: &table, hidden: None }) };
        let f = m.bodies[id.index()].as_mut().unwrap();
        assert!(crate::run_pass("cse", f, &cx));
        assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Load { .. })).count(), 1);
        let word = orig.decls.data_by_name("word").unwrap();
        let addr = Interpreter::new(&orig).symbol_addr(Symbol::Data(word));
        for recurse in [0, 1] {
            let args = [Val::u64(addr), Val::i8(recurse)];
            let before = run_outcome(&orig, id, &args, 100);
            assert_eq!(before.result, Ok(vec![Val::u64(126)]));
            check_refines(&before, &run_outcome(&m, id, &args, 100)).unwrap();
        }
    }

    #[test]
    fn unwind_effects_remain_if_a_local_wrapper_calls_an_interposable_function() {
        let src = RECURSION.replace("func @b(i64, i8) -> i64 local", "func @b(i64, i8) -> i64 weak");
        let m = parse_module(&src).unwrap();
        verify_module(&m).unwrap();
        let table = solve_module(&m.bodies, &m.decls).unwrap();
        let s = table.get(m.decls.func_by_name("a").unwrap()).unwrap();
        assert!(!s.no_write && !s.arg_nocapture(0) && !s.arg_readonly(0), "{s:?}");
    }

    #[test]
    fn invoke_without_a_call_cannot_reach_its_pad() {
        let m = parse_module(r#"
unwind
decl @opaque(i64) import
func @f(i64) -> i64 local {
block0(v0: i64):
  invoke block1, catch block2
block1:
  v1 = load.i64 v0
  return v1
block2: cold
  v2 = landingpad
  call @opaque(v0)
  return v2
}
"#).unwrap();
        verify_module(&m).unwrap();
        let table = solve_module(&m.bodies, &m.decls).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let s = table.get(id).unwrap();
        assert!(table.nounwind(id) && s.no_write && s.arg_readonly(0), "{s:?}");
    }

    #[test]
    fn same_root_ptr_diff_memcpy_len_preserves_nocapture_and_hoists_pivot() {
        // Mirrors `stable::drift::sort` + `stable::quicksort`:
        // `drift` computes `len = end - start` on `scratch` (arg 1) and passes
        // it to `memcpy`, and mutually recurses with `qsort`. Because both
        // pointers derive cleanly from `scratch` without leaking its address,
        // `scratch` stays `nocapture` in both functions so `qsort` does not
        // taint its pivot load with `scratch` across the recursive call.
        let src = r#"
decl @pick_pivot(i64) -> i64 import
func @drift(i64, i64, i64) local noinline {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 8
  v4 = iadd v1, v2
  jump block1(v1, v4, v0)
block1(v5: i64, v6: i64, v7: i64):
  v8 = icmp ne v6, v5
  brif v8, block2, block3
block2:
  v9 = load.i64 v5
  store v9, v7
  v10 = iadd v5, v3
  v11 = iadd v7, v3
  v12 = icmp eq v10, v6
  brif v12, block3, block4
block4:
  call @qsort(v11, v1, v2)
  jump block1(v10, v6, v11)
block3:
  v13 = isub v6, v5
  memcpy v7, v5, v13
  return
}
func @qsort(i64, i64, i64) local noinline {
  noalias_args 0 1
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 8
  v4 = iconst.i64 0
  jump block1(v0, v2)
block1(v5: i64, v6: i64):
  v7 = icmp ule v6, v3
  brif v7, block2, block3
block2:
  call @drift(v5, v1, v6)
  return
block3:
  v8 = call @pick_pivot(v5)
  v9 = isub v8, v5
  v10 = iadd v5, v9
  v11 = load.i32 notrap v10
  jump block4(v4)
block4(v12: i64):
  v13 = icmp ult v12, v6
  brif v13, block5, block6
block5:
  v14 = load.i32 notrap v10
  v15 = iadd v1, v12
  store v14, v15
  v16 = iadd v12, v3
  jump block4(v16)
block6:
  v17 = isub v6, v3
  call @qsort(v5, v1, v17)
  jump block1(v5, v17)
}
"#;
        let mut m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        let table = solve_module(&m.bodies, &m.decls).unwrap();
        let drift = m.decls.func_by_name("drift").unwrap();
        let qsort = m.decls.func_by_name("qsort").unwrap();
        assert!(table.get(drift).unwrap().arg_nocapture(1), "drift scratch must be nocapture: {:?}", table.get(drift));
        assert!(table.get(qsort).unwrap().arg_nocapture(1), "qsort scratch must be nocapture: {:?}", table.get(qsort));

        let cx = crate::PassCtx {
            decls: &m.decls,
            level: crate::OptLevel::O3,
            attrs: Some(AttrView { table: &table, hidden: None }),
        };
        let f = m.bodies[qsort.index()].as_mut().unwrap();
        crate::run_passes(&["licm", "cse"], f, &cx);
        let loads = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Load { .. })).count();
        assert_eq!(loads, 1, "redundant pivot load inside loop should be eliminated:\n{f}");
    }

    #[test]
    fn leaked_or_cross_param_ptr_diff_still_captures() {
        // Negative 1: leaking an address bit into control flow before `q - p`
        // prevents canceling `p`'s taint on `isub`.
        let leaked_src = r#"
func @leaked(i64, i64) local {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 1
  v3 = iconst.i64 0
  v4 = band v1, v2
  v5 = icmp ne v4, v3
  v6 = iadd v1, v2
  v7 = select v5, v6, v1
  v8 = isub v7, v1
  memcpy v0, v1, v8
  return
}
"#;
        let m = parse_module(leaked_src).unwrap();
        verify_module(&m).unwrap();
        let table = solve_module(&m.bodies, &m.decls).unwrap();
        let id = m.decls.func_by_name("leaked").unwrap();
        assert!(!table.get(id).unwrap().arg_nocapture(1), "leaked address diff must not be nocapture: {:?}", table.get(id));

        // Negative 2: subtracting two different pointer params does not cancel either.
        let cross_src = r#"
func @cross(i64, i64) local {
block0(v0: i64, v1: i64):
  v2 = isub v1, v0
  memcpy v0, v1, v2
  return
}
"#;
        let m2 = parse_module(cross_src).unwrap();
        verify_module(&m2).unwrap();
        let table2 = solve_module(&m2.bodies, &m2.decls).unwrap();
        let id2 = m2.decls.func_by_name("cross").unwrap();
        assert!(!table2.get(id2).unwrap().arg_nocapture(0), "cross-param diff must not be nocapture(0): {:?}", table2.get(id2));
        assert!(!table2.get(id2).unwrap().arg_nocapture(1), "cross-param diff must not be nocapture(1): {:?}", table2.get(id2));
    }

    #[test]
    fn solve_nounwind_worklist_propagates_chains_cycles_and_invoke_pads() {
        let src = r#"
unwind
decl @ext_unwind(i64) -> i64 import
decl @ext_quiet(i64) -> i64 import nounwind

func @clean_a(i64) -> i64 local {
block0(x: i64):
  r = call @clean_b(x)
  return r
}
func @clean_b(i64) -> i64 local {
block0(x: i64):
  z = iconst.i64 0
  done = icmp eq x, z
  brif done, block1, block2
block1:
  q = call @ext_quiet(x)
  return q
block2:
  r = call @clean_a(x)
  return r
}

func @chain1(i64) -> i64 local {
block0(x: i64):
  r = call @ext_unwind(x)
  return r
}
func @chain2(i64) -> i64 local {
block0(x: i64):
  r = call @chain1(x)
  return r
}
func @chain3(i64) -> i64 local {
block0(x: i64):
  r = call @chain2(x)
  return r
}

func @bad_cyc_a(i64) -> i64 local {
block0(x: i64):
  r = call @bad_cyc_b(x)
  return r
}
func @bad_cyc_b(i64) -> i64 local {
block0(x: i64):
  z = iconst.i64 0
  done = icmp eq x, z
  brif done, block1, block2
block1:
  r = call @chain2(x)
  return r
block2:
  r2 = call @bad_cyc_a(x)
  return r2
}

func @inv_catches(i64) -> i64 local {
block0(x: i64):
  r = call @chain2(x)
  invoke block1(r), catch block2
block1(v: i64):
  return v
block2: cold
  _exc = landingpad
  q = call @clean_a(x)
  return q
}

func @inv_pad_unwinds_delayed(i64) -> i64 local {
block0(x: i64):
  r = call @chain1(x)
  invoke block1(r), catch block2
block1(v: i64):
  return v
block2: cold
  _exc = landingpad
  u = call @chain3(x)
  return u
}
"#;
        let m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        let nu = solve_nounwind(&m.bodies, &m.decls, true, &[]);
        let is_nu = |name: &str| nu[m.decls.func_by_name(name).unwrap().index()];
        assert!(is_nu("clean_a"), "clean cycle must stay nounwind");
        assert!(is_nu("clean_b"), "clean cycle must stay nounwind");
        assert!(!is_nu("chain1"), "direct unwinding callee");
        assert!(!is_nu("chain2"), "1-hop chain propagation");
        assert!(!is_nu("chain3"), "2-hop chain propagation");
        assert!(!is_nu("bad_cyc_a"), "cycle calling unwinding chain");
        assert!(!is_nu("bad_cyc_b"), "cycle calling unwinding chain");
        assert!(is_nu("inv_catches"), "invoke landingpad catches and only calls nounwind");
        assert!(!is_nu("inv_pad_unwinds_delayed"), "newly exposed pad calling chain3 must flip to unwinding");
    }

    #[test]
    fn parallel_solve_nounwind_matches_single_threaded() {
        use std::fmt::Write;
        const CHILD: &str = "FORGE_TEST_PARALLEL_NOUNWIND_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let run_child = |threads: &str| {
                let out = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "fnattr::tests::parallel_solve_nounwind_matches_single_threaded", "--nocapture"])
                    .env_remove("CARGO_MAKEFLAGS")
                    .env_remove("MAKEFLAGS")
                    .env_remove("MFLAGS")
                    .env("FORGE_CODEGEN_THREADS", threads)
                    .env(CHILD, threads)
                    .output()
                    .unwrap();
                assert!(out.status.success(), "threads={threads}: {out:?}");
                String::from_utf8(out.stdout).unwrap()
            };
            let single = run_child("1");
            let multi = run_child("4");
            fn extract(s: &str) -> &str {
                let start = s.find("===BEGIN===").expect("missing BEGIN marker");
                let end = s.find("===END===").expect("missing END marker");
                &s[start..end]
            }
            assert_eq!(extract(&single), extract(&multi));
            return;
        }

        let expected_threads: usize = std::env::var(CHILD).unwrap().parse().unwrap();
        assert_eq!(forge_ir::threads::limit(), expected_threads);

        let mut src = String::from("unwind\ndecl @ext_unwind(i64) -> i64 import\n");
        // 48 clean 2-cycles (96 functions) + 48 unwinding chain nodes = 144 local candidates (>= 128).
        for i in 0..48 {
            writeln!(
                src,
                "func @c_a_{i}(i64) -> i64 local {{\nblock0(x: i64):\n  r = call @c_b_{i}(x)\n  return r\n}}"
            ).unwrap();
            writeln!(
                src,
                "func @c_b_{i}(i64) -> i64 local {{\nblock0(x: i64):\n  z = iconst.i64 0\n  d = icmp eq x, z\n  brif d, block1, block2\nblock1:\n  return x\nblock2:\n  r = call @c_a_{i}(x)\n  return r\n}}"
            ).unwrap();
        }
        writeln!(
            src,
            "func @u_0(i64) -> i64 local {{\nblock0(x: i64):\n  r = call @ext_unwind(x)\n  return r\n}}"
        ).unwrap();
        for i in 1..48 {
            writeln!(
                src,
                "func @u_{i}(i64) -> i64 local {{\nblock0(x: i64):\n  r = call @u_{}(x)\n  return r\n}}",
                i - 1
            ).unwrap();
        }
        let m = parse_module(&src).unwrap();
        verify_module(&m).unwrap();
        let nu = solve_nounwind(&m.bodies, &m.decls, true, &[]);
        for i in 0..48 {
            assert!(nu[m.decls.func_by_name(&format!("c_a_{i}")).unwrap().index()]);
            assert!(nu[m.decls.func_by_name(&format!("c_b_{i}")).unwrap().index()]);
            assert!(!nu[m.decls.func_by_name(&format!("u_{i}")).unwrap().index()]);
        }
        println!("===BEGIN==={nu:?}===END===");
    }
}
