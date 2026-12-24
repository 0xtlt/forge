//! Interprocedural function attributes, inferred bottom-up.
//!
//! A [`Summary`] describes what a call can do to caller-visible memory if it returns:
//! * `no_write`: writes only to its own stack slots; no frees, atomics, or fences.
//!   Not pure (may read, trap, or diverge).
//! * `nocapture`: pointer parameter is not stored, returned, leaked via address bits,
//!   or passed to a capturing callee.
//! * `readonly` (implies `nocapture`): nothing is written through the pointer.
//! * `null_tested` (subset of `nocapture`): may compare the pointer against null,
//!   requiring a `null_safe` argument at call sites to stay non-capturing.
//!
//! Computed bottom-up in [`crate::inline`] or as a whole-module greatest fixpoint
//! ([`solve_module`]). Weak definitions are opaque; `noreturn` calls are ignored
//! only when they cannot unwind.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use forge_ir::*;

use crate::alias::{Base, decompose};
use crate::util::{edge, iconst_of, num_edges};

/// Parameters beyond this index are never `nocapture`/`readonly`.
pub const MAX_ARGS: usize = forge_ir::NOCAPTURE_MAX_ARGS;

#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub struct Summary {
    pub no_write: bool,
    /// Single pointer result is freshly allocated by this call.
    pub ret_fresh: bool,
    pub nocapture: u32,
    pub readonly: u32,
    /// Subset of `nocapture` params that may be tested against null; callers must
    /// pass a `null_safe` value (not a shifted `p + k`) to avoid capturing `p`.
    pub null_tested: u32,
}

impl Summary {
    #[inline]
    pub fn arg_nocapture(&self, k: usize) -> bool {
        k < MAX_ARGS && self.nocapture >> k & 1 != 0
    }
    /// Argument `k` may be tested against null (requires a `null_safe`
    /// argument at call sites to stay non-capturing).
    #[inline]
    pub fn arg_null_tested(&self, k: usize) -> bool {
        k < MAX_ARGS && self.null_tested >> k & 1 != 0
    }
    /// Nothing is written through argument `k` (and it is not captured).
    #[inline]
    pub fn arg_readonly(&self, k: usize) -> bool {
        self.no_write && self.arg_nocapture(k) || k < MAX_ARGS && self.readonly >> k & 1 != 0
    }
    fn encode_lo(self) -> u64 {
        VALID | (self.no_write as u64) << 62 | (self.ret_fresh as u64) << 61 | (self.nocapture as u64) | (self.readonly as u64) << MAX_ARGS
    }
    pub(crate) fn encode(self) -> u128 {
        u128::from(self.encode_lo()) | (u128::from(self.null_tested) << 64)
    }
    fn decode(x: u64, null_tested: u32) -> Option<Summary> {
        let m = (1u64 << MAX_ARGS) - 1;
        let nocapture = (x & m) as u32;
        (x & VALID != 0).then_some(Summary {
            no_write: x >> 62 & 1 != 0,
            ret_fresh: x >> 61 & 1 != 0,
            nocapture,
            readonly: (x >> MAX_ARGS & m) as u32,
            null_tested: null_tested & nocapture,
        })
    }
}

const VALID: u64 = 1 << 63;

/// One summary slot per function of a module, filled as functions finish.
pub struct Summaries {
    v: Vec<AtomicU64>,
    /// Per-function [`Summary::null_tested`] masks, published before `v`
    /// transitions to `VALID` (Release/Acquire on `v`).
    null_tested: Vec<AtomicU32>,
    /// What the signature alone promises ([`abi_nocapture`]).
    abi: Vec<u32>,
    /// Functions inferred never to unwind ([`body_nounwind`]); only filled
    /// in for modules with `panic=unwind`.
    nounwind: Vec<std::sync::atomic::AtomicBool>,
}

/// True if `f` cannot unwind into its caller: every reachable non-invoking call
/// targets a known-nounwind callee (or `me`), and unwind pads of nounwind invokes
/// are skipped (handling self-recursive drop glue).
pub fn body_nounwind(f: &Function, me: FuncId, decls: &ModuleDecls, known: &dyn Fn(FuncId) -> bool) -> bool {
    if decls.func(me).linkage == Linkage::Weak {
        return false;
    }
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

/// Like [`body_nounwind`], also recording non-self, non-declared-nounwind callees
/// encountered on reachable blocks so worklist propagation only revisits affected callers.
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

/// Whole-module greatest-fixpoint [`body_nounwind`] solver (`proven` skips settled functions).
pub(crate) fn solve_nounwind(bodies: &[Option<Function>], decls: &ModuleDecls, locals_only: bool, proven: &[bool]) -> Vec<bool> {
    solve_nounwind_with_threads(bodies, decls, locals_only, proven, forge_ir::threads::limit())
}

fn solve_nounwind_with_threads(
    bodies: &[Option<Function>],
    decls: &ModuleDecls,
    locals_only: bool,
    proven: &[bool],
    thread_limit: usize,
) -> Vec<bool> {
    let n = decls.funcs.len();
    if !decls.unwind {
        return vec![false; n];
    }
    let mut nu: Vec<bool> = (0..n)
        .map(|i| {
            bodies.get(i).is_some_and(|b| b.is_some())
                && decls.funcs[i].linkage != Linkage::Weak
                && (!locals_only || decls.funcs[i].linkage == Linkage::Local)
        })
        .collect();
    let check_ids: Vec<usize> = (0..n)
        .filter(|&i| nu[i] && !proven.get(i).copied().unwrap_or(false))
        .collect();
    let nc = check_ids.len();
    if nc == 0 {
        return nu;
    }
    let threads = thread_limit.min(nc / 64 + 1);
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

/// Persists inferred `nocapture` (excluding `null_tested`) on [`FuncDecl::nocapture`] for tail-call codegen.
pub(crate) fn mark_nocapture(m: &mut Module) {
    let Some(sums) = solve_module(&m.bodies, &m.decls) else { return };
    for (i, d) in m.decls.funcs.iter_mut().enumerate() {
        let abi = abi_nocapture(&d.sig);
        d.nocapture = if d.linkage == Linkage::Weak {
            abi
        } else if let Some(s) = sums.get(FuncId::new(i)) {
            (s.nocapture & !s.null_tested) | abi
        } else {
            abi
        };
    }
}

/// ABI-guaranteed non-capturing params (`StructReturn` / `ByRef`).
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
        let mut v = Vec::with_capacity(decls.funcs.len());
        let mut null_tested = Vec::with_capacity(decls.funcs.len());
        for d in &decls.funcs {
            match well_known(d) {
                Some(s) => {
                    v.push(AtomicU64::new(s.encode_lo()));
                    null_tested.push(AtomicU32::new(s.null_tested));
                }
                None => {
                    v.push(AtomicU64::new(0));
                    null_tested.push(AtomicU32::new(0));
                }
            }
        }
        let abi = decls.funcs.iter().map(|d| abi_nocapture(&d.sig) | d.nocapture).collect();
        let nounwind = decls.funcs.iter().map(|_| std::sync::atomic::AtomicBool::new(false)).collect();
        Summaries { v, null_tested, abi, nounwind }
    }
    pub fn set_nounwind(&self, f: FuncId) {
        self.nounwind[f.index()].store(true, Ordering::Release);
    }
    #[inline]
    pub fn nounwind(&self, f: FuncId) -> bool {
        self.nounwind.get(f.index()).is_some_and(|b| b.load(Ordering::Acquire))
    }
    /// Publishes the summary for `f`. Each `FuncId` must be published at most
    /// once so concurrent readers observing `VALID` with `Acquire` cannot mix
    /// `null_tested` and `v` halves from different writes.
    pub fn set(&self, f: FuncId, mut s: Summary) {
        let abi = self.abi[f.index()];
        let forced_abi = abi & !s.nocapture;
        s.nocapture |= abi;
        s.null_tested = (s.null_tested | forced_abi) & s.nocapture;
        self.null_tested[f.index()].store(s.null_tested, Ordering::Relaxed);
        self.v[f.index()].store(s.encode_lo(), Ordering::Release);
    }
    /// The summary of `f`, or what its signature promises.
    #[inline]
    pub fn get(&self, f: FuncId) -> Option<Summary> {
        let lo = self.v.get(f.index())?.load(Ordering::Acquire);
        if lo & VALID != 0 {
            let nt = self.null_tested[f.index()].load(Ordering::Relaxed);
            Summary::decode(lo, nt)
        } else {
            self.abi_only(f)
        }
    }
    #[inline]
    pub fn abi_only(&self, f: FuncId) -> Option<Summary> {
        let m = *self.abi.get(f.index())?;
        (m != 0).then_some(Summary { no_write: false, ret_fresh: false, nocapture: m, readonly: 0, null_tested: m })
    }
}

/// A nonreturning call has no continuation only when it cannot unwind.
/// A panic can run user formatting, hooks and cleanups with observable effects.
pub fn ignores_noreturn_call(decls: &ModuleDecls, callee: FuncId) -> bool {
    decls.func(callee).noreturn && !decls.may_unwind(callee)
}

/// Known summaries for standard imports (libc readers, Rust allocators, pure/RO backend intrinsics).
fn well_known(d: &FuncDecl) -> Option<Summary> {
    if d.linkage != Linkage::Import {
        return None;
    }
    let all = (1u32 << d.sig.params.len().min(MAX_ARGS)) - 1;
    if crate::util::is_pure_backend_intrinsic(d) {
        // Pure value-transforming intrinsics do not write memory, but their
        // results can carry input bits (e.g. `pext`/`pdep`/`crc32`), so do
        // not mark their inputs `nocapture`.
        return Some(Summary { no_write: true, ret_fresh: false, nocapture: 0, readonly: 0, null_tested: 0 });
    }
    if let Some((spec, _)) = forge_ir::x86_intrinsic::lookup_x86_intrinsic(&d.name)
        && matches!(
            spec.kind,
            forge_ir::x86_intrinsic::X86IntrinsicKind::AvxBroadcastMem
                | forge_ir::x86_intrinsic::X86IntrinsicKind::AvxMaskLoad
                | forge_ir::x86_intrinsic::X86IntrinsicKind::Avx2GatherD256
                | forge_ir::x86_intrinsic::X86IntrinsicKind::EvexMaskLoad
        )
    {
        let ptrs = all & 0b1;
        return Some(Summary { no_write: true, ret_fresh: false, nocapture: ptrs, readonly: ptrs, null_tested: 0 });
    }
    let n = d.name.as_str();
    if matches!(n, "memcmp" | "bcmp") {
        let ptrs = all & 0b11;
        return Some(Summary { no_write: true, ret_fresh: false, nocapture: ptrs, readonly: ptrs, null_tested: 0 });
    }
    if n == "strlen" {
        let ptrs = all & 0b1;
        return Some(Summary { no_write: true, ret_fresh: false, nocapture: ptrs, readonly: ptrs, null_tested: 0 });
    }
    let rustc = |name: &str| n == name || n.starts_with("_R") && n.contains("7___rustc") && n.ends_with(&format!("{}_{}", name.len(), name));
    if rustc("__rust_alloc") || rustc("__rust_alloc_zeroed") {
        return Some(Summary { no_write: true, ret_fresh: true, nocapture: 0, readonly: 0, null_tested: 0 });
    }
    if rustc("__rust_no_alloc_shim_is_unstable_v2") {
        return Some(Summary { no_write: true, ret_fresh: false, nocapture: 0, readonly: 0, null_tested: 0 });
    }
    if rustc("__rust_realloc") {
        // The old block is gone; the result is a new object.
        return Some(Summary { no_write: false, ret_fresh: true, nocapture: 0, readonly: 0, null_tested: 0 });
    }
    None
}

/// Visibility-gated view of [`Summaries`]; hides unordered/self entries during parallel bottom-up passes.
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

/// True if `d` may write caller-visible memory or synchronize (`writes_memory` minus `no_write` calls and lifetimes).
#[inline]
pub fn inst_clobbers(cx: &crate::PassCtx, d: &InstData) -> bool {
    match *d {
        InstData::Call { callee, .. } => !summary_of(cx, callee).is_some_and(|s| s.no_write),
        InstData::Lifetime { .. } => false,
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
    affine: Vec<u32>,
    null_safe: Vec<u32>,
    seen: Vec<bool>,
    /// The instructions a round of [`compute_affine_and_null_safe`] goes
    /// through, with their blocks.
    work: Vec<(Block, Inst)>,
}

thread_local! {
    static FNATTR_SCRATCH: crate::util::ScratchPool<FnAttrScratch> = crate::util::ScratchPool::default();
}

/// Sentinel for an unvisited block parameter during `affine` / `null_safe`
/// intersection. Valid masks only use bits `0..MAX_ARGS` (`MAX_ARGS == 30`).
const FNATTR_MASK_UNSET: u32 = u32::MAX;

#[inline]
fn meet_fnattr_mask(a: u32, b: u32) -> u32 {
    if a == FNATTR_MASK_UNSET {
        b
    } else if b == FNATTR_MASK_UNSET {
        a
    } else {
        a & b
    }
}

/// Computes `sc.affine` (`param_k + offset`) and `sc.null_safe` (`param_k` or `0`)
/// over only the instructions that can update a mask (`sc.work`).
fn compute_affine_and_null_safe(
    f: &Function,
    entry: Block,
    ptrs: u32,
    paths: Option<&EffectPaths>,
    sc: &mut FnAttrScratch,
) {
    let nv = f.values.len();
    sc.affine.clear();
    sc.affine.resize(nv, 0);
    sc.null_safe.clear();
    sc.null_safe.resize(nv, 0);
    for (k, &p) in f.block_params(entry).iter().enumerate().take(MAX_ARGS) {
        if ptrs >> k & 1 != 0 {
            sc.affine[p.index()] = 1 << k;
            sc.null_safe[p.index()] = 1 << k;
        }
    }
    sc.work.clear();
    sc.seen.fill(false);
    let mut has_back = false;
    for &b in &f.layout {
        if paths.is_some_and(|p| !p.live.contains(b.index())) {
            continue;
        }
        sc.seen[b.index()] = true;
        if b != entry {
            for &pv in f.block_params(b) {
                if sc.taint[pv.index()] != 0 {
                    sc.affine[pv.index()] = FNATTR_MASK_UNSET;
                    sc.null_safe[pv.index()] = FNATTR_MASK_UNSET;
                }
            }
        }
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Iconst { ty, imm } if crate::util::mask(ty, imm as i128 as u128) == 0 => {
                    sc.null_safe[f.first_result(i).index()] = ptrs;
                }
                InstData::Unary { op: UnaryOp::NonNull, .. } | InstData::Select { .. } => {
                    let dst = f.first_result(i).index();
                    if sc.taint[dst] != 0 {
                        sc.affine[dst] = FNATTR_MASK_UNSET;
                        sc.null_safe[dst] = FNATTR_MASK_UNSET;
                    }
                    sc.work.push((b, i));
                }
                InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. } => {
                    let dst = f.first_result(i).index();
                    if sc.taint[dst] != 0 {
                        sc.affine[dst] = FNATTR_MASK_UNSET;
                        sc.work.push((b, i));
                    }
                }
                InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } | InstData::Invoke { .. } => {
                    let mut merges = false;
                    for e in 0..affine_edges(f, b, i, paths) {
                        let bc = edge(f, i, e);
                        has_back |= sc.seen[bc.block.index()];
                        merges |= !f.list(bc.args).is_empty();
                    }
                    if merges {
                        sc.work.push((b, i));
                    }
                }
                _ => {}
            }
        }
    }
    let mut converged = false;
    for round in 0..32 {
        let mut changed = false;
        for &(b, i) in &sc.work {
            changed |= affine_step(f, b, i, paths, &sc.taint, &mut sc.affine, &mut sc.null_safe);
        }
        if !changed || (round == 0 && !has_back) {
            converged = true;
            break;
        }
    }
    if !converged {
        sc.affine.fill(0);
        sc.null_safe.fill(0);
        return;
    }
    if cfg!(debug_assertions) {
        let mut listed = vec![false; f.insts.len()];
        for &(_, i) in &sc.work {
            listed[i.index()] = true;
        }
        for &b in &f.layout {
            if paths.is_some_and(|p| !p.live.contains(b.index())) {
                continue;
            }
            for &i in f.block_insts(b) {
                assert!(
                    listed[i.index()] || !affine_step(f, b, i, paths, &sc.taint, &mut sc.affine, &mut sc.null_safe),
                    "forge-opt: an instruction left out of the affine rounds moves a mask in {}",
                    f.name
                );
            }
        }
    }
    for m in &mut sc.affine {
        if *m == FNATTR_MASK_UNSET {
            *m = 0;
        }
    }
    for m in &mut sc.null_safe {
        if *m == FNATTR_MASK_UNSET {
            *m = 0;
        }
    }
}

/// The edges of terminator `i` of block `b` that [`compute_affine_and_null_safe`]
/// merges along: the normal one alone when the unwind edge cannot be taken.
#[inline]
fn affine_edges(f: &Function, b: Block, i: Inst, paths: Option<&EffectPaths>) -> usize {
    if paths.is_some_and(|p| p.no_unwind.contains(b.index())) { 1 } else { num_edges(f, i) }
}

/// One instruction of a round of [`compute_affine_and_null_safe`]; returns
/// whether a mask changed.
#[inline]
fn affine_step(
    f: &Function,
    b: Block,
    i: Inst,
    paths: Option<&EffectPaths>,
    taint: &[u32],
    affine: &mut [u32],
    null_safe: &mut [u32],
) -> bool {
    let mut changed = false;
    match *f.inst(i) {
        InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } | InstData::Invoke { .. } => {
            for e in 0..affine_edges(f, b, i, paths) {
                let bc = edge(f, i, e);
                for (k, &a) in f.list(bc.args).iter().enumerate() {
                    let av = f.resolve(a).index();
                    let pv = f.block_params(bc.block)[k].index();
                    let ma = meet_fnattr_mask(affine[pv], affine[av]);
                    if ma != affine[pv] {
                        affine[pv] = ma;
                        changed = true;
                    }
                    let mn = meet_fnattr_mask(null_safe[pv], null_safe[av]);
                    if mn != null_safe[pv] {
                        null_safe[pv] = mn;
                        changed = true;
                    }
                }
            }
        }
        InstData::Unary { op: UnaryOp::NonNull, arg, .. } => {
            let av = f.resolve(arg).index();
            let dst = f.first_result(i).index();
            let ma = affine[av];
            if affine[dst] != ma {
                affine[dst] = ma;
                changed = true;
            }
            let mn = null_safe[av];
            if null_safe[dst] != mn {
                null_safe[dst] = mn;
                changed = true;
            }
        }
        InstData::Select { args: [a, b_val], .. } => {
            let (ai, bi) = (f.resolve(a).index(), f.resolve(b_val).index());
            let dst = f.first_result(i).index();
            let ma = meet_fnattr_mask(affine[ai], affine[bi]);
            if affine[dst] != ma {
                affine[dst] = ma;
                changed = true;
            }
            let mn = meet_fnattr_mask(null_safe[ai], null_safe[bi]);
            if null_safe[dst] != mn {
                null_safe[dst] = mn;
                changed = true;
            }
        }
        InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
            let (xi, yi) = (f.resolve(x).index(), f.resolve(y).index());
            let (ax, ay) = (affine[xi], affine[yi]);
            if ax != FNATTR_MASK_UNSET && ay != FNATTR_MASK_UNSET {
                let (tx, ty) = (taint[xi], taint[yi]);
                let ma = (ax & !ty) | (ay & !tx);
                let dst = f.first_result(i).index();
                if affine[dst] != ma {
                    affine[dst] = ma;
                    changed = true;
                }
            }
        }
        InstData::Binary { op: BinaryOp::Isub, args: [x, y] } => {
            let (xi, yi) = (f.resolve(x).index(), f.resolve(y).index());
            let ax = affine[xi];
            if ax != FNATTR_MASK_UNSET {
                let ma = ax & !taint[yi];
                let dst = f.first_result(i).index();
                if affine[dst] != ma {
                    affine[dst] = ma;
                    changed = true;
                }
            }
        }
        _ => {}
    }
    changed
}

/// Returns `(leaked, null_tested)`:
/// * `leaked`: pointer parameters whose numeric address bits may leak through
///   comparison, control-flow, or non-affine memory addressing in `d`.
/// * `null_tested`: pointer parameters tested for null via a `null_safe` value
///   in `Icmp` (`== 0` / `!= 0`), `Brif`, or `Select`.
#[inline]
fn inst_address_leak(f: &Function, d: &InstData, t: &dyn Fn(Value) -> u32, affine: &[u32], null_safe: &[u32]) -> (u32, u32) {
    let is_zero = |v: Value| iconst_of(f, v).is_some_and(|(_, k)| k == 0);
    match *d {
        InstData::Icmp { cc, args: [x, y] } => {
            let (xr, yr) = (f.resolve(x), f.resolve(y));
            let (tx, ty) = (t(xr), t(yr));
            let tab = tx | ty;
            if tab == 0 {
                return (0, 0);
            }
            let mut nt = 0u32;
            let safe = if matches!(cc, IntCC::Eq | IntCC::Ne) {
                let mut s = affine[xr.index()] & affine[yr.index()];
                if ty == 0 && is_zero(yr) {
                    let n = tx & null_safe[xr.index()];
                    s |= n;
                    nt |= n;
                }
                if tx == 0 && is_zero(xr) {
                    let n = ty & null_safe[yr.index()];
                    s |= n;
                    nt |= n;
                }
                s
            } else {
                0
            };
            (tab & !safe, nt)
        }
        InstData::Fcmp { args: [x, y], .. } => (t(x) | t(y), 0),
        InstData::Brif { cond, .. } | InstData::Select { cond, .. } => {
            let cr = f.resolve(cond);
            let tc = t(cr);
            let nt = tc & null_safe[cr.index()];
            (tc & !nt, nt)
        }
        InstData::Switch { arg, .. } => (t(arg), 0),
        InstData::Load { addr, .. }
        | InstData::AtomicLoad { addr, .. }
        | InstData::Store { addr, .. }
        | InstData::AtomicStore { addr, .. }
        | InstData::AtomicRmw { addr, .. }
        | InstData::AtomicCas { addr, .. } => {
            let ar = f.resolve(addr);
            (t(ar) & !(affine[ar.index()] | null_safe[ar.index()]), 0)
        }
        InstData::MemOp { kind, args: [dst, src, _] } => {
            let dr = f.resolve(dst);
            let mut leak = t(dr) & !(affine[dr.index()] | null_safe[dr.index()]);
            if kind != MemOpKind::Set {
                let sr = f.resolve(src);
                leak |= t(sr) & !(affine[sr.index()] | null_safe[sr.index()]);
            }
            (leak, 0)
        }
        _ => (0, 0),
    }
}

/// Cancels taint on same-root pointer differences (`p_end - p_start`) when the
/// base pointer's numeric address is never leaked.
fn cancel_same_root_subs(
    f: &Function,
    entry: Block,
    ptrs: u32,
    paths: Option<&EffectPaths>,
    sc: &mut FnAttrScratch,
) {
    let nv = f.values.len();
    // 1. Check which pointer params may leak numeric address bits via compares,
    //    control flow, or non-affine memory indexing.
    let mut leaked = 0u32;
    {
        let t = |v: Value| sc.taint[f.resolve(v).index()];
        for &b in &f.layout {
            if paths.is_some_and(|p| !p.live.contains(b.index())) {
                continue;
            }
            for &i in f.block_insts(b) {
                leaked |= inst_address_leak(f, f.inst(i), &t, &sc.affine, &sc.null_safe).0;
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
                let common = sc.affine[f.resolve(x).index()] & sc.affine[f.resolve(y).index()] & !leaked;
                if common != 0 {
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
    // 2. Recompute monotone taint with same-root `isub` cancellation applied.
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
                        let cancel = sc.affine[x.index()] & sc.affine[y.index()] & !leaked;
                        t &= !cancel;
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
    if d.linkage == Linkage::Weak {
        return None;
    }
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
        let assume = Summary { no_write: true, ret_fresh: false, nocapture: 0, readonly: 0, null_tested: 0 };
        let s = effects(f, me, decls, lookup, &|_| 0, &[], &[], assume, paths);
        return Some(Summary { no_write: s.no_write, ret_fresh: false, nocapture: 0, readonly: 0, null_tested: 0 });
    }
    let mut sc = crate::util::ScratchPool::take(&FNATTR_SCRATCH, |sc| {
        sc.taint.capacity() <= 1 << 16
            && sc.taint2.capacity() <= 1 << 16
            && sc.affine.capacity() <= 1 << 16
            && sc.null_safe.capacity() <= 1 << 16
            && sc.seen.capacity() <= 1 << 16
            && sc.work.capacity() <= 1 << 16
    });
    // Taint: which pointer params each value is computed from.
    let sc_ref = &mut *sc;
    sc_ref.taint.clear();
    sc_ref.taint.resize(f.values.len(), 0);
    let taint = &mut sc_ref.taint;
    for (k, &p) in params.iter().enumerate().take(MAX_ARGS) {
        if ptrs >> k & 1 != 0 {
            taint[p.index()] = 1 << k;
        }
    }
    let mut recursive = false;
    let mut has_tainted_sub = false;
    {
        sc_ref.seen.clear();
        sc_ref.seen.resize(f.blocks.len(), false);
        let seen = &mut sc_ref.seen;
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
                        // Comparisons, loads and calls do not directly carry
                        // pointer bits here; `effects` checks them for address
                        // leaks and captures.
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
                return Some(Summary::default());
            }
        }
    }
    compute_affine_and_null_safe(f, entry, ptrs, paths, &mut sc);
    if has_tainted_sub {
        cancel_same_root_subs(f, entry, ptrs, paths, &mut sc);
    }
    // Self-recursion: assume the best and shrink until stable.
    let mut assume = Summary { no_write: true, ret_fresh: false, nocapture: ptrs, readonly: ptrs, null_tested: 0 };
    let mut res = Summary::default();
    for _ in 0..(3 * MAX_ARGS + 2) {
        let s = {
            let t = |v: Value| sc.taint[f.resolve(v).index()];
            effects(f, me, decls, lookup, &t, &sc.affine, &sc.null_safe, assume, paths)
        };
        let nocapture = s.nocapture & assume.nocapture;
        let s = Summary {
            no_write: s.no_write && assume.no_write,
            ret_fresh: false,
            nocapture,
            readonly: s.readonly & assume.readonly & nocapture,
            null_tested: (s.null_tested | assume.null_tested) & nocapture,
        };
        if !recursive || s == assume {
            res = s;
            break;
        }
        assume = s;
    }
    Some(res)
}

/// One evaluation of the body with `me_sum` assumed for self calls.
#[allow(clippy::too_many_arguments)]
fn effects(
    f: &Function,
    me: FuncId,
    decls: &ModuleDecls,
    lookup: &dyn Fn(FuncId) -> Option<Summary>,
    t: &dyn Fn(Value) -> u32,
    affine: &[u32],
    null_safe: &[u32],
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
    let mut null_tested = 0u32;
    let mut written = 0u32;
    let mut writes = false;
    let own_slot = |addr: Value| matches!(decompose(f, addr, 0).0, Base::Slot(_));
    let null_safe_of = |v: Value| null_safe.get(f.resolve(v).index()).copied().unwrap_or(0);
    let clean_ptr = |v: Value| {
        let idx = f.resolve(v).index();
        affine.get(idx).copied().unwrap_or(0) | null_safe.get(idx).copied().unwrap_or(0)
    };
    for (b, i) in f.layout_insts() {
        if paths.is_some_and(|p| !p.live.contains(b.index())) {
            continue;
        }
        let d = f.inst(i);
        if ptrs != 0 {
            let (leak, nt) = inst_address_leak(f, d, t, affine, null_safe);
            captured |= leak;
            null_tested |= nt;
        }
        match *d {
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
                            } else if s.arg_null_tested(j) {
                                // A `null_tested` callee tests `arg == 0`: passing an
                                // affine offset `p + k` leaks `p == -k` and captures `p`,
                                // while a `null_safe` argument keeps `nocapture` and
                                // propagates `null_tested`.
                                let ns = null_safe_of(a);
                                captured |= ta & !ns;
                                null_tested |= ta & ns;
                            } else {
                                // Passing a non-affine integer computed from a
                                // pointer (e.g. `p & mask` or `table[p & 1]`)
                                // to a `nocapture` callee can leak address bits.
                                captured |= ta & !clean_ptr(a);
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
                    let ta = t(a);
                    if ta == 0 {
                        continue;
                    }
                    if j < MAX_ARGS && abi >> j & 1 != 0 {
                        written |= ta;
                        let ns = null_safe_of(a);
                        captured |= ta & !ns;
                        null_tested |= ta & ns;
                    } else {
                        captured |= ta;
                    }
                }
            }
            InstData::Return { args } => {
                for &a in f.list(args) {
                    captured |= t(a);
                }
            }
            _ => {}
        }
        if writes && captured == ptrs {
            break;
        }
    }
    let nocapture = ptrs & !captured;
    Summary { no_write: !writes, ret_fresh: false, nocapture, readonly: nocapture & !written, null_tested: null_tested & nocapture }
}

/// Greatest-fixpoint summary solver over an entire module (including cycles).
/// Falls back to serial callee-first order if parallel waves exceed their visit budget.
pub fn solve_module(bodies: &[Option<Function>], decls: &ModuleDecls) -> Option<Summaries> {
    solve_module_with_threads(bodies, decls, forge_ir::threads::limit())
}

fn solve_module_with_threads(bodies: &[Option<Function>], decls: &ModuleDecls, thread_limit: usize) -> Option<Summaries> {
    let n = decls.funcs.len();
    let all = (1u32 << MAX_ARGS) - 1;
    let top = Summary { no_write: true, ret_fresh: false, nocapture: all, readonly: all, null_tested: 0 };
    let abi: Vec<u32> = decls.funcs.iter().map(|d| abi_nocapture(&d.sig)).collect();
    let abi_only = |i: usize| (abi[i] != 0).then_some(Summary { no_write: false, ret_fresh: false, nocapture: abi[i], readonly: 0, null_tested: abi[i] });
    let merge = |fi: usize, s: Option<Summary>, old: Option<Summary>| match (s, old) {
        (Some(s), Some(o)) => {
            let kept_nc = s.nocapture & o.nocapture;
            let nocapture = kept_nc | abi[fi];
            let forced_abi = abi[fi] & !kept_nc;
            Some(Summary {
                no_write: s.no_write && o.no_write,
                ret_fresh: false,
                nocapture,
                readonly: s.readonly & o.readonly & nocapture,
                null_tested: (s.null_tested | o.null_tested | forced_abi) & nocapture,
            })
        }
        _ => abi_only(fi),
    };
    // Weak definitions may be replaced by a strong override at link time, so
    // their local bodies cannot prove any summary or nounwind property.
    let analyzable = |i: usize| {
        bodies.get(i).is_some_and(|b| b.is_some()) && decls.funcs[i].linkage != Linkage::Weak
    };
    let mut cur: Vec<Option<Summary>> =
        (0..n).map(|i| if analyzable(i) { Some(top) } else { well_known(&decls.funcs[i]).or(abi_only(i)) }).collect();
    let local_nounwind = if decls.unwind { solve_nounwind_with_threads(bodies, decls, true, &[], thread_limit) } else { Vec::new() };
    let quiet = |g: FuncId| decls.func(g).nounwind || local_nounwind[g.index()];
    let mut callers: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut callees: Vec<Vec<u32>> = vec![Vec::new(); n];
    let defined: Vec<usize> = (0..n).filter(|&i| analyzable(i)).collect();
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
                    if g != i && analyzable(g) && !callees[i].contains(&(g as u32)) {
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
                        if g != fi && analyzable(g) && !f_callees.contains(&(g as u32)) {
                            f_callees.push(g as u32);
                        }
                    }
                }
                let paths = if decls.unwind { EffectPaths::new(body, &quiet) } else { None };
                let s = summarize_on_paths(body, FuncId::new(fi), decls, &|g| init_cur.get(g.index()).copied().flatten(), paths.as_ref());
                let new = merge(fi, s, init_cur[fi]);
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
                    let new = merge(fi, s, old);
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
        let new = merge(fi, s, old);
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
    let nounwind = solve_nounwind_with_threads(bodies, decls, false, &local_nounwind, thread_limit)
        .into_iter()
        .map(std::sync::atomic::AtomicBool::new)
        .collect();
    let out = Summaries {
        v: (0..n).map(|_| AtomicU64::new(0)).collect(),
        null_tested: (0..n).map(|_| AtomicU32::new(0)).collect(),
        abi,
        nounwind,
    };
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
    use crate::test_util::{opt, parse};
    use crate::OptLevel;
    use forge_interp::{Interpreter, Val, check_refines, run_outcome};
    use std::fmt::Write;

    const RECURSION: &str = "\
unwind\ndecl @opaque(i64) import\ndata @word local rodata align 8 = \"\\2a\\00\\00\\00\\00\\00\\00\\00\"\n\
func @a(i64, i8) -> i64 local noinline {\n\
block0(v0: i64, v1: i8): brif v1, block1, block4\n\
block1:\n  v2 = iconst.i8 0\n  v3 = call @relay(v0, v2)\n  invoke block2, catch block3\n\
block2: return v3\n\
block3: cold\n  v4 = landingpad\n  call @opaque(v0)\n  return v4\n\
block4:\n  v5 = load.i64 v0\n  return v5\n}\n\
func @relay(i64, i8) -> i64 local noinline {\nblock0(v0: i64, v1: i8):\n  v2 = call @b(v0, v1)\n  return v2\n}\n\
func @b(i64, i8) -> i64 local noinline {\nblock0(v0: i64, v1: i8):\n  v2 = call @a(v0, v1)\n  return v2\n}\n\
func @f(i64, i8) -> i64 export {\nblock0(v0: i64, v1: i8):\n  v2 = load.i64 v0\n  v3 = call @a(v0, v1)\n  v4 = load.i64 v0\n  v5 = iadd v2, v3\n  v6 = iadd v5, v4\n  return v6\n}\n";

    #[test]
    fn dead_catch_and_interposable_unwind_effects() {
        let orig = parse(RECURSION);
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let table = solve_module(&m.bodies, &m.decls).unwrap();
        for name in ["a", "relay", "b"] {
            let fid = m.decls.func_by_name(name).unwrap();
            let s = table.get(fid).unwrap();
            assert!(table.nounwind(fid) && s.no_write && s.arg_nocapture(0) && s.arg_readonly(0), "{name}: {s:?}");
        }
        let cx = crate::PassCtx { decls: &m.decls, level: OptLevel::O2, attrs: Some(AttrView { table: &table, hidden: None }) };
        let f = m.bodies[id.index()].as_mut().unwrap();
        assert!(crate::run_pass("cse", f, &cx));
        assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Load { .. })).count(), 1);
        let addr = Interpreter::new(&orig).symbol_addr(Symbol::Data(orig.decls.data_by_name("word").unwrap()));
        for recurse in [0i8, 1] {
            let args = [Val::u64(addr), Val::i8(recurse)];
            let before = run_outcome(&orig, id, &args, 100);
            assert_eq!(before.result, Ok(vec![Val::u64(126)]));
            check_refines(&before, &run_outcome(&m, id, &args, 100)).unwrap();
        }

        // Weak @b restores unwind effects in @a.
        let mw = parse(&RECURSION.replace("func @b(i64, i8) -> i64 local", "func @b(i64, i8) -> i64 weak"));
        let tw = solve_module(&mw.bodies, &mw.decls).unwrap();
        let sa = tw.get(mw.decls.func_by_name("a").unwrap()).unwrap();
        assert!(!sa.no_write && !sa.arg_nocapture(0) && !sa.arg_readonly(0));

        // Invoke without a preceding call cannot reach its pad.
        let mi = parse(
            "unwind\ndecl @opaque(i64) import\nfunc @f(i64) -> i64 local {\n\
             block0(v0: i64): invoke block1, catch block2\n\
             block1:\n  v1 = load.i64 v0\n  return v1\n\
             block2: cold\n  v2 = landingpad\n  call @opaque(v0)\n  return v2\n}\n",
        );
        let ti = solve_module(&mi.bodies, &mi.decls).unwrap();
        let fid = mi.decls.func_by_name("f").unwrap();
        let si = ti.get(fid).unwrap();
        assert!(ti.nounwind(fid) && si.no_write && si.arg_readonly(0));
    }

    #[test]
    fn same_root_ptr_diff_preserves_nocapture_and_rejects_leaks() {
        let mut m = parse(
            "decl @pick_pivot(i64) -> i64 import\n\
             func @drift(i64, i64, i64) local noinline {\n\
             block0(v0: i64, v1: i64, v2: i64):\n  v3 = iconst.i64 8\n  v4 = iadd v1, v2\n  jump block1(v1, v4, v0)\n\
             block1(v5: i64, v6: i64, v7: i64):\n  v8 = icmp ne v6, v5\n  brif v8, block2, block3\n\
             block2:\n  v9 = load.i64 v5\n  store v9, v7\n  v10 = iadd v5, v3\n  v11 = iadd v7, v3\n  v12 = icmp eq v10, v6\n  brif v12, block3, block4\n\
             block4:\n  call @qsort(v11, v1, v2)\n  jump block1(v10, v6, v11)\n\
             block3:\n  v13 = isub v6, v5\n  memcpy v7, v5, v13\n  return\n}\n\
             func @qsort(i64, i64, i64) local noinline {\n  noalias_args 0 1\n\
             block0(v0: i64, v1: i64, v2: i64):\n  v3 = iconst.i64 8\n  v4 = iconst.i64 0\n  jump block1(v0, v2)\n\
             block1(v5: i64, v6: i64):\n  v7 = icmp ule v6, v3\n  brif v7, block2, block3\n\
             block2:\n  call @drift(v5, v1, v6)\n  return\n\
             block3:\n  v8 = call @pick_pivot(v5)\n  v9 = isub v8, v5\n  v10 = iadd v5, v9\n  v11 = load.i32 notrap v10\n  jump block4(v4)\n\
             block4(v12: i64):\n  v13 = icmp ult v12, v6\n  brif v13, block5, block6\n\
             block5:\n  v14 = load.i32 notrap v10\n  v15 = iadd v1, v12\n  store v14, v15\n  v16 = iadd v12, v3\n  jump block4(v16)\n\
             block6:\n  v17 = isub v6, v3\n  call @qsort(v5, v1, v17)\n  jump block1(v5, v17)\n}\n",
        );
        let table = solve_module(&m.bodies, &m.decls).unwrap();
        let drift = m.decls.func_by_name("drift").unwrap();
        let qsort = m.decls.func_by_name("qsort").unwrap();
        assert!(table.get(drift).unwrap().arg_nocapture(1) && table.get(qsort).unwrap().arg_nocapture(1));
        let cx = crate::PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: Some(AttrView { table: &table, hidden: None }) };
        let f = m.bodies[qsort.index()].as_mut().unwrap();
        crate::run_passes(&["licm", "cse"], f, &cx);
        assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Load { .. })).count(), 1);

        // Leaked bit before `isub` and cross-param `v1 - v0` both capture.
        let neg = parse(
            "func @leaked(i64, i64) local {\nblock0(v0: i64, v1: i64):\n  v2 = iconst.i64 1\n  v3 = iconst.i64 0\n  v4 = band v1, v2\n  v5 = icmp ne v4, v3\n  v6 = iadd v1, v2\n  v7 = select v5, v6, v1\n  v8 = isub v7, v1\n  memcpy v0, v1, v8\n  return\n}\n\
             func @cross(i64, i64) local {\nblock0(v0: i64, v1: i64):\n  v2 = isub v1, v0\n  memcpy v0, v1, v2\n  return\n}\n",
        );
        let tn = solve_module(&neg.bodies, &neg.decls).unwrap();
        assert!(!tn.get(neg.decls.func_by_name("leaked").unwrap()).unwrap().arg_nocapture(1));
        let sc = tn.get(neg.decls.func_by_name("cross").unwrap()).unwrap();
        assert!(!sc.arg_nocapture(0) && !sc.arg_nocapture(1));
    }

    #[test]
    fn solve_nounwind_chains_cycles_pads_and_parallel_determinism() {
        let m = parse(
            "unwind\ndecl @ext_unwind(i64) -> i64 import\ndecl @ext_quiet(i64) -> i64 import nounwind\n\
             func @clean_a(i64) -> i64 local {\nblock0(x: i64):\n  r = call @clean_b(x)\n  return r\n}\n\
             func @clean_b(i64) -> i64 local {\nblock0(x: i64):\n  z = iconst.i64 0\n  d = icmp eq x, z\n  brif d, block1, block2\nblock1:\n  q = call @ext_quiet(x)\n  return q\nblock2:\n  r = call @clean_a(x)\n  return r\n}\n\
             func @chain1(i64) -> i64 local {\nblock0(x: i64):\n  r = call @ext_unwind(x)\n  return r\n}\n\
             func @chain2(i64) -> i64 local {\nblock0(x: i64):\n  r = call @chain1(x)\n  return r\n}\n\
             func @chain3(i64) -> i64 local {\nblock0(x: i64):\n  r = call @chain2(x)\n  return r\n}\n\
             func @bad_cyc_a(i64) -> i64 local {\nblock0(x: i64):\n  r = call @bad_cyc_b(x)\n  return r\n}\n\
             func @bad_cyc_b(i64) -> i64 local {\nblock0(x: i64):\n  z = iconst.i64 0\n  d = icmp eq x, z\n  brif d, block1, block2\nblock1:\n  r = call @chain2(x)\n  return r\nblock2:\n  r2 = call @bad_cyc_a(x)\n  return r2\n}\n\
             func @inv_catches(i64) -> i64 local {\nblock0(x: i64):\n  r = call @chain2(x)\n  invoke block1(r), catch block2\nblock1(v: i64): return v\nblock2: cold\n  _e = landingpad\n  q = call @clean_a(x)\n  return q\n}\n\
             func @inv_pad_unwinds(i64) -> i64 local {\nblock0(x: i64):\n  r = call @chain1(x)\n  invoke block1(r), catch block2\nblock1(v: i64): return v\nblock2: cold\n  _e = landingpad\n  u = call @chain3(x)\n  return u\n}\n",
        );
        let nu = solve_nounwind(&m.bodies, &m.decls, true, &[]);
        for (name, exp) in [
            ("clean_a", true), ("clean_b", true), ("chain1", false), ("chain2", false), ("chain3", false),
            ("bad_cyc_a", false), ("bad_cyc_b", false), ("inv_catches", true), ("inv_pad_unwinds", false),
        ] {
            assert_eq!(nu[m.decls.func_by_name(name).unwrap().index()], exp, "{name}");
        }

        // In-process parallel determinism: 1 vs 4 threads on 192 local functions.
        let mut src = String::from("unwind\ndecl @ext_unwind(i64) -> i64 import\n");
        for i in 0..64 {
            writeln!(src, "func @c_a_{i}(i64) -> i64 local {{\nblock0(x: i64):\n  r = call @c_b_{i}(x)\n  return r\n}}").unwrap();
            writeln!(src, "func @c_b_{i}(i64) -> i64 local {{\nblock0(x: i64):\n  z = iconst.i64 0\n  d = icmp eq x, z\n  brif d, block1, block2\nblock1: return x\nblock2:\n  r = call @c_a_{i}(x)\n  return r\n}}").unwrap();
        }
        writeln!(src, "func @u_0(i64) -> i64 local {{\nblock0(x: i64):\n  r = call @ext_unwind(x)\n  return r\n}}").unwrap();
        for i in 1..64 {
            writeln!(src, "func @u_{i}(i64) -> i64 local {{\nblock0(x: i64):\n  r = call @u_{}(x)\n  return r\n}}", i - 1).unwrap();
        }
        let mp = parse(&src);
        let single = solve_nounwind_with_threads(&mp.bodies, &mp.decls, true, &[], 1);
        let multi = solve_nounwind_with_threads(&mp.bodies, &mp.decls, true, &[], 4);
        assert_eq!(single, multi);
        for i in 0..64 {
            assert!(single[mp.decls.func_by_name(&format!("c_a_{i}")).unwrap().index()]);
            assert!(single[mp.decls.func_by_name(&format!("c_b_{i}")).unwrap().index()]);
            assert!(!single[mp.decls.func_by_name(&format!("u_{i}")).unwrap().index()]);
        }
    }

    #[test]
    fn control_flow_compare_table_and_null_tested_captures() {
        // 1. Bit-extraction via band+brif and icmp+brif captures arg 0 and preserves store at O2/O3.
        for cond in ["  bit = band p, mask\n  brif bit, block2, block3", "  bit = band p, mask\n  nz = icmp ne bit, z\n  brif nz, block2, block3"] {
            let src = format!(
                "func @expose(i64) -> i64 local noinline {{\n\
                 block0(p: i64):\n  z = iconst.i64 0\n  k64 = iconst.i64 64\n  k1 = iconst.i64 1\n  jump block1(z, z)\n\
                 block1(b: i64, out: i64):\n  lt = icmp ult b, k64\n  brif lt, block5, block6\n\
                 block5:\n  nb = iadd b, k1\n  mask = ishl k1, b\n{cond}\n\
                 block2:\n  nout = bor out, mask\n  jump block4(nout)\n\
                 block3: jump block4(out)\n\
                 block4(acc: i64): jump block1(nb, acc)\n\
                 block6: return out\n}}\n\
                 func @bug() -> i64 export {{\n  ss0 = slot 8 align 8\n\
                 block0:\n  x = stack_addr ss0\n  k10 = iconst.i64 10\n  store notrap stack k10, x\n  addr = call @expose(x)\n  k99 = iconst.i64 99\n  store notrap k99, addr\n  v = load.i64 notrap stack x\n  return v\n}}\n"
            );
            let orig = parse(&src);
            let t = solve_module(&orig.bodies, &orig.decls).unwrap();
            assert!(!t.get(orig.decls.func_by_name("expose").unwrap()).unwrap().arg_nocapture(0));
            let bid = orig.decls.func_by_name("bug").unwrap();
            let base = run_outcome(&orig, bid, &[], 50_000);
            assert_eq!(base.result, Ok(vec![Val::i64(99)]));
            for level in [OptLevel::O2, OptLevel::O3] {
                let m = opt(&src, level);
                let got = run_outcome(&m, m.decls.func_by_name("bug").unwrap(), &[], 50_000);
                check_refines(&base, &got).unwrap();
                assert_eq!(got.result, Ok(vec![Val::i64(99)]));
            }
        }

        // 2. Compare/table/fcmp leaks capture; null/same-root-eq stay nocapture.
        let m = parse(
            "data @tbl local rodata align 8 zero 16\n\
             func @bsearch_cmp(i64, i64) -> i8 local {\nblock0(p: i64, m: i64):\n  c = icmp ugt p, m\n  return c\n}\n\
             func @same_root_ult(i64, i64) -> i8 local {\nblock0(p: i64, m: i64):\n  q = iadd p, m\n  c = icmp ult q, p\n  return c\n}\n\
             func @sub_zero_cmp(i64, i64) -> i8 local {\nblock0(p: i64, g: i64):\n  d = isub p, g\n  z = iconst.i64 0\n  c = icmp eq d, z\n  return c\n}\n\
             func @nonzero_const_cmp(i64) -> i8 local {\nblock0(p: i64):\n  k = iconst.i64 4096\n  c = icmp eq p, k\n  return c\n}\n\
             func @table_lookup(i64) -> i64 local {\nblock0(p: i64):\n  k1 = iconst.i64 1\n  k3 = iconst.i64 3\n  b = band p, k1\n  off = ishl b, k3\n  tbl = symbol_addr @tbl\n  a = iadd tbl, off\n  v = load.i64 a\n  return v\n}\n\
             func @is_nonzero(i64) -> i8 local noinline {\nblock0(p: i64):\n  z = iconst.i64 0\n  c = icmp ne p, z\n  return c\n}\n\
             func @bit_via_helper(i64) -> i8 local {\nblock0(p: i64):\n  k1 = iconst.i64 1\n  b = band p, k1\n  c = call @is_nonzero(b)\n  return c\n}\n\
             func @fcmp_leak(i64) -> i8 local {\nblock0(p: i64):\n  f = bitcast.f64 p\n  z = fconst.f64 0x0\n  c = fcmp eq f, z\n  return c\n}\n\
             func @safe_null_brif(i64) -> i64 local {\nblock0(p: i64): brif p, block1, block2\nblock1:\n  v = load.i64 p\n  return v\nblock2:\n  z = iconst.i64 0\n  return z\n}\n\
             func @safe_null_select(i64, i64) -> i64 local {\nblock0(p: i64, c: i64):\n  z = iconst.i64 0\n  q = select c, p, z\n  nn = icmp ne q, z\n  brif nn, block1, block2\nblock1:\n  v = load.i64 q\n  return v\nblock2: return z\n}\n\
             func @safe_same_root_eq(i64, i64) -> i64 local {\nblock0(p: i64, n: i64):\n  end = iadd p, n\n  z = iconst.i64 0\n  k8 = iconst.i64 8\n  jump block1(p, z)\nblock1(cur: i64, acc: i64):\n  done = icmp eq cur, end\n  brif done, block3, block2\nblock2:\n  v = load.i64 cur\n  na = iadd acc, v\n  nc = iadd cur, k8\n  jump block1(nc, na)\nblock3: return acc\n}\n",
        );
        let t = solve_module(&m.bodies, &m.decls).unwrap();
        for (name, exp) in [
            ("bsearch_cmp", false), ("same_root_ult", false), ("sub_zero_cmp", false), ("nonzero_const_cmp", false),
            ("table_lookup", false), ("bit_via_helper", false), ("fcmp_leak", false),
            ("is_nonzero", true), ("safe_null_brif", true), ("safe_null_select", true), ("safe_same_root_eq", true),
        ] {
            assert_eq!(t.get(m.decls.func_by_name(name).unwrap()).unwrap().arg_nocapture(0), exp, "{name}");
        }

        // 3. `null_tested` propagation & shifted-call capture (end-to-end O2/O3 for slot & noalias).
        let nt_src = "\
func @is_null(i64) -> i8 local noinline {\nblock0(p: i64):\n  z = iconst.i64 0\n  c = icmp eq p, z\n  return c\n}\n\
func @is_null_brif(i64) -> i64 local noinline {\nblock0(p: i64): brif p, block1, block2\nblock1:\n  k1 = iconst.i64 1\n  return k1\nblock2:\n  z = iconst.i64 0\n  return z\n}\n\
func @is_null_fwd(i64) -> i8 local noinline {\nblock0(p: i64):\n  c = call @is_null(p)\n  return c\n}\n\
func @is_null_sel(i64, i64) -> i8 local noinline {\nblock0(p: i64, c: i64):\n  z = iconst.i64 0\n  q = select c, p, z\n  r = call @is_null(q)\n  return r\n}\n\
func @same_addr(i64, i64) -> i8 local noinline {\nblock0(p: i64, k: i64):\n  q = iadd p, k\n  c = call @is_null(q)\n  return c\n}\n\
func @same_addr_fwd(i64, i64) -> i8 local noinline {\nblock0(p: i64, k: i64):\n  q = iadd p, k\n  c = call @is_null_fwd(q)\n  return c\n}\n\
func @rec_null_shift(i64, i64) -> i8 local noinline {\nblock0(p: i64, n: i64):\n  z = iconst.i64 0\n  done = icmp eq n, z\n  brif done, block1, block2\nblock1:\n  c = icmp eq p, z\n  return c\nblock2:\n  k1 = iconst.i64 1\n  p1 = iadd p, k1\n  n1 = isub n, k1\n  r = call @rec_null_shift(p1, n1)\n  return r\n}\n\
func @read_only(i64) -> i64 local noinline {\nblock0(p: i64):\n  v = load.i64 p\n  return v\n}\n\
func @read_shifted(i64, i64) -> i64 local noinline {\nblock0(p: i64, k: i64):\n  q = iadd p, k\n  v = call @read_only(q)\n  return v\n}\n\
func @scan_noalias(i64, i64) -> i64 local noinline {\n  noalias_args 0\n\
block0(p: i64, hint: i64):\n  k10 = iconst.i64 10\n  store notrap k10, p\n  k64 = iconst.i64 64\n  base = isub hint, k64\n  k128 = iconst.i64 128\n  z = iconst.i64 0\n  k1 = iconst.i64 1\n  jump block1(z)\n\
block1(off: i64):\n  done = icmp uge off, k128\n  brif done, block4, block2\n\
block2:\n  guess = iadd base, off\n  neg = isub z, guess\n  hit = call @same_addr(p, neg)\n  brif hit, block3, block5\n\
block3:\n  k99 = iconst.i64 99\n  store notrap k99, guess\n  jump block4\n\
block5:\n  noff = iadd off, k1\n  jump block1(noff)\n\
block4:\n  v = load.i64 notrap p\n  return v\n}\n\
func @scan_slot() -> i64 export {\n  ss0 = slot 8 align 8\n  ss1 = slot 8 align 8\n\
block0:\n  x = stack_addr ss0\n  y = stack_addr ss1\n  k10 = iconst.i64 10\n  store notrap stack k10, x\n  k64 = iconst.i64 64\n  base = isub y, k64\n  k128 = iconst.i64 128\n  z = iconst.i64 0\n  k1 = iconst.i64 1\n  jump block1(z)\n\
block1(off: i64):\n  done = icmp uge off, k128\n  brif done, block4, block2\n\
block2:\n  guess = iadd base, off\n  neg = isub z, guess\n  hit = call @same_addr(x, neg)\n  brif hit, block3, block5\n\
block3:\n  k99 = iconst.i64 99\n  store notrap k99, guess\n  jump block4\n\
block5:\n  noff = iadd off, k1\n  jump block1(noff)\n\
block4:\n  v = load.i64 notrap stack x\n  return v\n}\n\
func @run_scan_noalias() -> i64 export {\n  ss0 = slot 8 align 8\n  ss1 = slot 8 align 8\n\
block0:\n  x = stack_addr ss0\n  y = stack_addr ss1\n  v = call @scan_noalias(x, y)\n  return v\n}\n";
        let orig_nt = parse(nt_src);
        let tnt = solve_module(&orig_nt.bodies, &orig_nt.decls).unwrap();
        let sum = |n: &str| tnt.get(orig_nt.decls.func_by_name(n).unwrap()).unwrap();
        for n in ["is_null", "is_null_brif", "is_null_fwd", "is_null_sel"] {
            assert!(sum(n).arg_nocapture(0) && sum(n).arg_null_tested(0), "{n}");
        }
        for n in ["same_addr", "same_addr_fwd", "rec_null_shift"] {
            assert!(!sum(n).arg_nocapture(0), "{n}");
        }
        for n in ["read_only", "read_shifted"] {
            assert!(sum(n).arg_nocapture(0) && !sum(n).arg_null_tested(0), "{n}");
        }
        for entry in ["scan_slot", "run_scan_noalias"] {
            let id = orig_nt.decls.func_by_name(entry).unwrap();
            let base = run_outcome(&orig_nt, id, &[], 50_000);
            assert_eq!(base.result, Ok(vec![Val::i64(99)]));
            for level in [OptLevel::O2, OptLevel::O3] {
                let m = opt(nt_src, level);
                let got = run_outcome(&m, m.decls.func_by_name(entry).unwrap(), &[], 50_000);
                check_refines(&base, &got).unwrap();
                assert_eq!(got.result, Ok(vec![Val::i64(99)]));
            }
        }
    }

    #[test]
    fn weak_callees_avx_intrinsics_and_persisted_decl_nocapture() {
        let weak_src = "\
unwind\ndecl @cleanup(i64) import\n\
func @weak_hook(i64) weak {\nblock0(v0: i64): return\n}\n\
func @call_weak_write() -> i64 export {\n  ss0 = slot 8 align 8\n\
block0:\n  v0 = stack_addr ss0\n  v1 = iconst.i64 0\n  store notrap aligned v1, v0\n  call @weak_hook(v0)\n  v2 = load.i64 notrap aligned v0\n  return v2\n}\n\
func @call_weak_unwind(i64) -> i64 export {\n\
block0(v0: i64):\n  call @weak_hook(v0)\n  invoke block1, catch block2\n\
block1:\n  v1 = iconst.i64 1\n  return v1\n\
block2: cold\n  v2 = landingpad\n  call @cleanup(v2)\n  v3 = iconst.i64 2\n  return v3\n}\n";
        let orig = parse(weak_src);
        let (wid, wrid, uid) = (
            orig.decls.func_by_name("weak_hook").unwrap(),
            orig.decls.func_by_name("call_weak_write").unwrap(),
            orig.decls.func_by_name("call_weak_unwind").unwrap(),
        );
        assert!(summarize(orig.body(wid).unwrap(), wid, &orig.decls, &|_| None).is_none());
        assert!(!body_nounwind(orig.body(wid).unwrap(), wid, &orig.decls, &|_| false));
        for threads in [1, 4] {
            let t = solve_module_with_threads(&orig.bodies, &orig.decls, threads).unwrap();
            assert!(t.get(wid).is_none() && !t.nounwind(wid) && !t.nounwind(uid) && !t.get(wrid).is_some_and(|s| s.no_write));
        }
        for level in [OptLevel::O2, OptLevel::O3] {
            let m = opt(weak_src, level);
            let wf = m.body(m.decls.func_by_name("call_weak_write").unwrap()).unwrap();
            let wopt = m.decls.func_by_name("weak_hook").unwrap();
            let (mut saw_st, mut saw_call, mut saw_ld) = (false, false, false);
            for (_, i) in wf.layout_insts() {
                match *wf.inst(i) {
                    InstData::Store { .. } if !saw_call => saw_st = true,
                    InstData::Call { callee, .. } if callee == wopt => saw_call = true,
                    InstData::Load { .. } if saw_call => saw_ld = true,
                    _ => {}
                }
            }
            assert!(saw_st && saw_call && saw_ld);
            let uf = m.body(m.decls.func_by_name("call_weak_unwind").unwrap()).unwrap();
            let cid = m.decls.func_by_name("cleanup").unwrap();
            assert!(uf.layout_insts().any(|(_, i)| matches!(uf.inst(i), InstData::Invoke { .. })));
            assert!(uf.layout_insts().any(|(_, i)| matches!(*uf.inst(i), InstData::Call { callee, .. } if callee == cid)));
        }

        // AVX pure, RO-load, and maskstore summaries.
        let avx = parse(
            "decl @__forge_x86_vfmadd_ps_256(v256, v256, v256) -> v256 import\n\
             decl @__forge_x86_minps_256(v256, v256) -> v256 import\n\
             decl @__forge_x86_cmpps_256_17(v256, v256) -> v256 import\n\
             decl @__forge_x86_vtestz_ps_256(v256, v256) -> i32 import\n\
             decl @__forge_x86_broadcastss_256(i64) -> v256 import\n\
             decl @__forge_x86_maskload_ps_256(i64, v256) -> v256 import\n\
             decl @__forge_x86_maskstore_ps_256(i64, v256, v256) import\n\
             func @caller(i64, v256) -> i32 local {\n\
             block0(p: i64, m: v256):\n  a = call @__forge_x86_broadcastss_256(p)\n  b = call @__forge_x86_maskload_ps_256(p, m)\n  c = call @__forge_x86_vfmadd_ps_256(a, b, m)\n  d = call @__forge_x86_minps_256(c, a)\n  e = call @__forge_x86_cmpps_256_17(d, b)\n  r = call @__forge_x86_vtestz_ps_256(e, m)\n  return r\n}\n",
        );
        let ta = solve_module(&avx.bodies, &avx.decls).unwrap();
        for sym in ["__forge_x86_vfmadd_ps_256", "__forge_x86_minps_256", "__forge_x86_cmpps_256_17", "__forge_x86_vtestz_ps_256"] {
            assert!(ta.get(avx.decls.func_by_name(sym).unwrap()).unwrap().no_write);
        }
        for sym in ["__forge_x86_broadcastss_256", "__forge_x86_maskload_ps_256", "caller"] {
            let s = ta.get(avx.decls.func_by_name(sym).unwrap()).unwrap();
            assert!(s.no_write && s.arg_readonly(0) && s.arg_nocapture(0), "{sym}: {s:?}");
        }
        assert!(ta.get(avx.decls.func_by_name("__forge_x86_maskstore_ps_256").unwrap()).is_none_or(|s| !s.no_write));

        // Persisted FuncDecl::nocapture flows into Summaries::abi.
        let mut mp = parse("decl @ext(i64, i64) -> i64 import\nfunc @c(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n  r = call @ext(a, b)\n  return r\n}\n");
        let ext = mp.decls.func_by_name("ext").unwrap();
        mp.decls.funcs[ext.index()].nocapture = 0b10;
        assert_eq!(Summaries::new(&mp.decls).abi[ext.index()] & 0b11, 0b10);
    }

    #[test]
    fn affine_worklist_matches_full_body_fixpoint() {
        let m = parse(
            "decl @opaque(i64) import\n\
             func @walk(i64, i64, i64) -> i64 local {\n\
             block0(p: i64, n: i64, q: i64):\n  end = iadd p, n\n  z = iconst.i64 0\n  k8 = iconst.i64 8\n  jump block1(p, z)\n\
             block1(cur: i64, acc: i64):\n  done = icmp eq cur, end\n  brif done, block3, block2\n\
             block2:\n  v = load.i64 cur\n  acc2 = iadd acc, v\n  next = iadd cur, k8\n  nn = nonnull.i64 next\n  jump block1(nn, acc2)\n\
             block3:\n  c = icmp ne acc, z\n  s = select c, q, z\n  call @opaque(s)\n  d = isub end, cur\n  j = iadd k8, n\n  jj = isub j, k8\n  r = iadd d, jj\n  return r\n}\n\
             func @backward_layout(i64, i64) -> i64 local {\n\
             block0(p: i64, c: i64): brif c, block2, block1(p)\n\
             block1(x: i64):\n  y = nonnull.i64 x\n  return y\n\
             block2:\n  k = iconst.i64 16\n  r = iadd p, k\n  jump block1(r)\n}\n\
             func @swap(i64, i64, i64) -> i64 local {\n\
             block0(p: i64, q: i64, i: i64): jump block1(p, q)\n\
             block1(a: i64, b: i64): switch i, block3 [1: block2, 2: block4]\n\
             block2: jump block1(b, a)\n\
             block4:\n  l = load.i64 a\n  jump block1(a, l)\n\
             block3:\n  s = iadd a, b\n  t = isub s, q\n  return t\n}\n\
             func @chain(i64, i64) -> i64 local {\n\
             block0(p: i64, n: i64):\n  z = iconst.i64 0\n  jump block4(p, n)\n\
             block1(a: i64, k: i64):\n  one = iconst.i64 1\n  k1 = isub k, one\n  more = icmp ne k1, z\n  brif more, block2(a, k1), block3(a)\n\
             block2(b: i64, kb: i64):\n  e = iadd b, z\n  jump block1(e, kb)\n\
             block3(r: i64):\n  w = select r, r, z\n  return w\n\
             block4(x: i64, kx: i64): jump block1(x, kx)\n}\n",
        );
        let mut sc = FnAttrScratch::default();
        for f in m.bodies.iter().flatten() {
            let entry = f.entry_block().unwrap();
            let ptrs = (1u32 << f.block_params(entry).len()) - 1;
            let mut taint = vec![0u32; f.values.len()];
            for (k, &p) in f.block_params(entry).iter().enumerate() {
                taint[p.index()] = 1 << k;
            }
            let mut ch = true;
            while ch {
                ch = false;
                for (_, i) in f.layout_insts() {
                    let mut flows = Vec::new();
                    match f.inst(i) {
                        InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } | InstData::Invoke { .. } => {
                            for e in 0..num_edges(f, i) {
                                let bc = edge(f, i, e);
                                for (k, &a) in f.list(bc.args).iter().enumerate() {
                                    flows.push((taint[f.resolve(a).index()], f.block_params(bc.block)[k]));
                                }
                            }
                        }
                        InstData::Iconst { .. } | InstData::Icmp { .. } | InstData::Load { .. } | InstData::Call { .. } | InstData::CallIndirect { .. } => {}
                        _ => {
                            let mut t = 0;
                            f.for_each_arg(i, |v| t |= taint[f.resolve(v).index()]);
                            flows.extend(f.inst_results(i).map(|r| (t, r)));
                        }
                    }
                    for (t, r) in flows {
                        if t & !taint[r.index()] != 0 {
                            taint[r.index()] |= t;
                            ch = true;
                        }
                    }
                }
            }
            sc.taint = taint.clone();
            sc.seen.clear();
            sc.seen.resize(f.blocks.len(), false);
            compute_affine_and_null_safe(f, entry, ptrs, None, &mut sc);
            // Reference: run `affine_step` across every instruction until convergence.
            let (mut ra, mut rn) = (vec![0u32; f.values.len()], vec![0u32; f.values.len()]);
            for (k, &p) in f.block_params(entry).iter().enumerate() {
                ra[p.index()] = 1 << k;
                rn[p.index()] = 1 << k;
            }
            for &b in &f.layout {
                if b != entry {
                    for &pv in f.block_params(b) {
                        if taint[pv.index()] != 0 {
                            ra[pv.index()] = FNATTR_MASK_UNSET;
                            rn[pv.index()] = FNATTR_MASK_UNSET;
                        }
                    }
                }
                for &i in f.block_insts(b) {
                    match *f.inst(i) {
                        InstData::Iconst { ty, imm } if crate::util::mask(ty, imm as i128 as u128) == 0 => rn[f.first_result(i).index()] = ptrs,
                        InstData::Unary { op: UnaryOp::NonNull, .. } | InstData::Select { .. } if taint[f.first_result(i).index()] != 0 => {
                            ra[f.first_result(i).index()] = FNATTR_MASK_UNSET;
                            rn[f.first_result(i).index()] = FNATTR_MASK_UNSET;
                        }
                        InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. } if taint[f.first_result(i).index()] != 0 => {
                            ra[f.first_result(i).index()] = FNATTR_MASK_UNSET;
                        }
                        _ => {}
                    }
                }
            }
            for _ in 0..32 {
                let mut moved = false;
                for (b, i) in f.layout_insts() {
                    moved |= affine_step(f, b, i, None, &taint, &mut ra, &mut rn);
                }
                if !moved {
                    break;
                }
            }
            for v in ra.iter_mut().chain(rn.iter_mut()) {
                if *v == FNATTR_MASK_UNSET {
                    *v = 0;
                }
            }
            assert_eq!((&sc.affine, &sc.null_safe), (&ra, &rn), "{}", f.name);
            assert!(sc.work.len() < f.layout_insts().count());
            if f.name == "walk" {
                assert_eq!(sc.affine[f.block_params(f.layout[1])[0].index()], 0b001);
                let sel = f.layout_insts().find(|&(_, i)| matches!(f.inst(i), InstData::Select { .. })).unwrap().1;
                assert_eq!(sc.null_safe[f.first_result(sel).index()], 0b100);
            }
        }
    }
}
