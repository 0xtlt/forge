//! Identical code folding, shared by the Mach-O, ELF, AMD64 COFF and
//! WebAssembly writers.

use forge_codegen::{Arch, BinaryFormat, CompiledFunction, Reloc, RelocKind, RelocTarget, Triple, UnwindInfo};
use forge_ir::{DataId, DataKind, FuncId, Linkage, ModuleDecls, Symbol as IrSymbol};
use rustc_hash::{FxHashMap, FxHasher};
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::hash::{BuildHasher, Hash, Hasher};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

/// Minimum number of functions or data declarations required to enable
/// parallel congruence-respecting fingerprinting and bucketed singleton
/// elimination in [`refine`], and of candidates for its parallel rounds.
const PAR_ICF_MIN: usize = 512;

/// Work-stealing chunk size for parallel Phase-1 fingerprinting.
const PAR_ICF_CHUNK: usize = 64;

/// Number of independent hash shards used by parallel partition refinement.
/// Must be a power of two; shard assignment depends only on the deterministic
/// key hash, so results are identical to single-threaded refinement.
const ICF_SHARDS: usize = 64;
const ICF_CHUNK: usize = 64;

#[derive(Default)]
struct IdentityHasher(u64);

impl Hasher for IdentityHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.wrapping_mul(0x517c_c1b7_2722_0a95) ^ u64::from(b);
        }
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = i;
    }
}

#[derive(Default, Clone, Copy)]
struct IdentityBuildHasher;

impl BuildHasher for IdentityBuildHasher {
    type Hasher = IdentityHasher;
    #[inline]
    fn build_hasher(&self) -> IdentityHasher {
        IdentityHasher(0)
    }
}

struct HashedKey<K> {
    hash: u64,
    key: K,
}

impl<K> Hash for HashedKey<K> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash);
    }
}

impl<K: PartialEq> PartialEq for HashedKey<K> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.hash == other.hash && self.key == other.key
    }
}

impl<K: Eq> Eq for HashedKey<K> {}

#[inline]
fn fx_hash<T: Hash>(value: &T) -> u64 {
    let mut h = FxHasher::default();
    value.hash(&mut h);
    h.finish()
}

/// A language-specific data area (LSDA): its bytes, the types its type
/// table names (relocation offset and target) and the routine that reads it.
pub(crate) type LsdaKey<'a> = (&'a [u8], &'a [(u32, DataId)], forge_ir::Personality);
type FunctionKey<'a> =
    (&'a [u8], Vec<forge_codegen::Reloc>, &'a UnwindInfo, LsdaKey<'a>, u32, (&'a [forge_codegen::JumpTable], &'a [forge_codegen::Constant]));

/// A hash-map key over a borrowed relocation list. Normalizing its targets
/// on traversal avoids allocating and retaining a copy of every list.
struct RelocList<I>(I);

impl<I: ExactSizeIterator + Clone> Hash for RelocList<I>
where
    I::Item: Hash,
{
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.len().hash(state);
        for reloc in self.0.clone() {
            reloc.hash(state);
        }
    }
}

impl<I: ExactSizeIterator + Clone> PartialEq for RelocList<I>
where
    I::Item: Eq,
{
    fn eq(&self, other: &Self) -> bool {
        self.0.len() == other.0.len() && self.0.clone().eq(other.0.clone())
    }
}

impl<I: ExactSizeIterator + Clone> Eq for RelocList<I> where I::Item: Eq {}

/// Name prefix of the anonymous constant allocations made by the rustc
/// frontend (string literals, vtables, promoted constants). Their address
/// is not significant, so identical ones are merged, and their symbols are
/// not in the linked symbol table: linker-private (`l` prefix) on Mach-O,
/// where the linker still sees one atom per allocation (dead stripping);
/// the section symbol on ELF or a short local COMDAT key on AMD64 COFF.
pub(crate) const ANON_DATA_PREFIX: &str = "__forge_alloc.";

/// Identical code folding. Returns, per entry of `funcs` and per data
/// declaration, the index of the entry it is emitted as (itself when it is
/// not folded; a representative always comes first).
///
/// Functions are folded when their machine code, relocations, constants,
/// unwind encoding and LSDA are identical (rustc's functions are `unnamed_addr`:
/// LLVM's MergeFunctions does the same); anonymous read-only allocations
/// when their bytes and relocations are. Callers compute each equivalence
/// class's representative alignment (`max`) and cold placement (`&&`) via
/// [`func_rep_props`] / [`data_rep_align`]. Relocation targets are
/// compared as what they fold to: two vtables of identical functions
/// fold, and the functions that only differ by the vtable; so do two
/// copies of a function that calls itself (the drop glue of a recursive
/// type, a recursive visitor, instantiated by several crates), each of
/// which names another target. An [address-significant] function neither
/// folds nor is folded onto: its symbol must be the only one at its address.
///
/// [address-significant]: forge_ir::FuncDecl::addr_significant
#[cfg(test)]
pub(crate) fn fold_identical(decls: &ModuleDecls, funcs: &[(FuncId, CompiledFunction)], enabled: bool) -> (Vec<u32>, Vec<u32>) {
    fold_identical_tagged(decls, funcs, enabled, false, &[], &[])
}

/// [`fold_identical`] where functions also fold only when their `tags`
/// are equal (e.g. the WebAssembly function type, which the code does not
/// encode) and data objects only when their `data_tags` are equal. An empty
/// slice tags every entry 0. With `keep_functions`, only constants fold (see
/// [`crate::ObjectOptions::keep_functions`]).
pub(crate) fn fold_identical_tagged(
    decls: &ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
    enabled: bool,
    keep_functions: bool,
    tags: &[u32],
    data_tags: &[u32],
) -> (Vec<u32>, Vec<u32>) {
    if !enabled || std::env::var_os("FORGE_NO_ICF").is_some() {
        return ((0..funcs.len() as u32).collect(), (0..decls.datas.len() as u32).collect());
    }
    let mut slot = vec![u32::MAX; decls.funcs.len()];
    for (k, (id, _)) in funcs.iter().enumerate() {
        slot[id.index()] = k as u32;
    }
    // A weak definition may be replaced by another object's at link time, and
    // an address-significant function shares its address with no other.
    let f_ok: Vec<bool> = funcs
        .iter()
        .map(|(id, cf)| {
            let d = decls.func(*id);
            !keep_functions && !d.linkage.is_weak() && d.comdat.is_none() && !d.addr_significant && !d.used && !cf.code.is_empty()
        })
        .collect();
    let d_ok: Vec<bool> = decls.datas.iter().map(is_anon_const).collect();
    refine(decls, funcs, &slot, &f_ok, &d_ok, tags, data_tags, false)
        .unwrap_or_else(|| fixed_point(decls, funcs, &slot, &f_ok, &d_ok, tags, data_tags))
}

/// Leaves one body of each group of AArch64 functions with the same machine
/// code, and a jump to it at the address of each of the others: unlike
/// [`fold_identical_tagged`], two functions keep two addresses. Swift writes
/// the same `==` once for each type that conforms, and names each of them in
/// a table.
///
/// A replaceable definition may jump to a permanent body. It cannot
/// supply that body or stand for any other call: the linker may choose
/// each weak definition or COMDAT group from a different object.
pub fn share_bodies(triple: &Triple, decls: &ModuleDecls, funcs: &mut [(FuncId, CompiledFunction)]) {
    // A jump, and at least two instructions less.
    const MIN_BYTES: usize = 12;
    if triple.arch != Arch::Aarch64 || !matches!(triple.format, BinaryFormat::MachO | BinaryFormat::Elf) || std::env::var_os("FORGE_NO_ICF").is_some() {
        return;
    }
    // Use this same set for refinement, body selection and redirection.
    // Swift restores STV_PROTECTED after code generation. Treat every ELF
    // export as an exact symbol here, including those still marked default.
    let mut slot = vec![u32::MAX; decls.funcs.len()];
    for (k, (id, _)) in funcs.iter().enumerate() {
        let d = decls.func(*id);
        if d.linkage.is_strong_definition() && d.group().is_none() && (d.linkage.binds_locally() || triple.format == BinaryFormat::MachO) {
            slot[id.index()] = k as u32;
        }
    }
    let shared: Vec<bool> = funcs
        .iter()
        .map(|(id, cf)| {
            let linkage = decls.func(*id).linkage;
            cf.code.len() >= MIN_BYTES
                && (!linkage.is_weak() || linkage.is_odr())
                && cf.lsda.is_empty()
                && cf.debug_slots.is_empty()
                && cf.jump_tables.is_empty()
                && cf.constants.is_empty()
        })
        .collect();
    let Some((class, _)) = refine(decls, funcs, &slot, &shared, &vec![false; decls.datas.len()], &[], &[], true) else { return };
    let mut body = vec![u32::MAX; funcs.len()];
    for (k, &c) in class.iter().enumerate() {
        if shared[k] && slot[funcs[k].0.index()] != u32::MAX && body[c as usize] == u32::MAX {
            body[c as usize] = k as u32;
        }
    }
    // The function each one jumps to.
    let to: Vec<Option<FuncId>> = class
        .iter()
        .enumerate()
        .map(|(k, &c)| match body[c as usize] {
            u32::MAX => None,
            b if b == k as u32 => None,
            b => Some(funcs[b as usize].0),
        })
        .collect();
    for (k, (id, cf)) in funcs.iter_mut().enumerate() {
        if let Some(target) = to[k] {
            cf.code = 0x1400_0000u32.to_le_bytes().to_vec();
            cf.relocs = vec![Reloc { offset: 0, kind: RelocKind::Arm64Call26, target: RelocTarget::Func(target), addend: 0 }];
            cf.align = cf.align.max(decls.func(*id).align).max(4);
            cf.num_insts = 1;
            cf.lines.retain(|&(at, _)| at == 0);
            cf.unwind = match cf.unwind {
                // No frame, and the return address in its register.
                UnwindInfo::CompactUnwind(_) | UnwindInfo::CompactUnwindAt { .. } => UnwindInfo::CompactUnwind(0x0200_0000),
                UnwindInfo::DwarfCfi(_) => UnwindInfo::DwarfCfi(Vec::new()),
                _ => UnwindInfo::None,
            };
            continue;
        }
        for r in &mut cf.relocs {
            if r.kind == RelocKind::Arm64Call26
                && let RelocTarget::Func(f) = r.target
                && let Some(Some(target)) = to.get(slot[f.index()] as usize)
            {
                r.target = RelocTarget::Func(*target);
            }
        }
    }
}

/// Computes per-equivalence-class representative alignment (`max` over all
/// class members) and cold placement (`&&` over all members, so hot absorbs
/// cold) for folded functions.
pub(crate) fn func_rep_props(funcs: &[(FuncId, CompiledFunction)], fcanon: &[u32]) -> (Vec<u32>, Vec<bool>) {
    let mut rep_align: Vec<u32> = funcs.iter().map(|(_, cf)| cf.align).collect();
    let mut rep_cold: Vec<bool> = funcs.iter().map(|(_, cf)| cf.cold).collect();
    for (k, (_, cf)) in funcs.iter().enumerate() {
        let rep = fcanon[k] as usize;
        rep_align[rep] = rep_align[rep].max(cf.align);
        rep_cold[rep] &= cf.cold;
    }
    (rep_align, rep_cold)
}

/// Computes per-equivalence-class representative alignment (`max` over all
/// class members) for folded data declarations.
pub(crate) fn data_rep_align(decls: &ModuleDecls, dcanon: &[u32]) -> Vec<u32> {
    let mut rep_align: Vec<u32> = decls.datas.iter().map(|d| d.align).collect();
    for (i, d) in decls.datas.iter().enumerate() {
        let rep = dcanon[i] as usize;
        rep_align[rep] = rep_align[rep].max(d.align);
    }
    rep_align
}

#[inline]
fn tag_at(tags: &[u32], idx: usize) -> u32 {
    tags.get(idx).copied().unwrap_or(0)
}

/// Start with one class per kind of foldable target. Keep the same
/// relocation key in every round, including exact targets such as an
/// import with ID zero. A class number is never a symbol identity.
#[derive(PartialEq, Eq, Hash, Clone, Copy)]
enum Target {
    Exact(RelocTarget),
    FunctionClass(u32),
    DataClass(u32),
}

#[derive(Clone, Copy)]
struct RelocCtx<'a> {
    slot: &'a [u32],
    f_ok: &'a [bool],
    d_ok: &'a [bool],
    nf: usize,
    exact_addresses: bool,
}

impl RelocCtx<'_> {
    #[inline]
    fn target(self, t: RelocTarget, direct: bool, classes: Option<&[u32]>) -> Target {
        let class_of = |n: usize| classes.map_or(0, |c| c[n]);
        match t {
            RelocTarget::Func(f) if (!self.exact_addresses || direct) && self.f_ok.get(self.slot[f.index()] as usize) == Some(&true) => {
                Target::FunctionClass(class_of(self.slot[f.index()] as usize))
            }
            RelocTarget::Data(d) if !self.exact_addresses && self.d_ok[d.index()] => Target::DataClass(class_of(self.nf + d.index())),
            _ => Target::Exact(t),
        }
    }

    #[inline]
    fn code_reloc(self, r: &Reloc, classes: Option<&[u32]>) -> (u32, RelocKind, i64, Target) {
        (r.offset, r.kind, r.addend, self.target(r.target, r.kind == RelocKind::Arm64Call26, classes))
    }

    #[inline]
    fn data_reloc(self, r: &forge_ir::DataReloc, classes: Option<&[u32]>) -> (u32, bool, i64, Target) {
        let t = match r.target {
            IrSymbol::Func(f) => RelocTarget::Func(f),
            IrSymbol::Data(d) => RelocTarget::Data(d),
        };
        (r.offset, r.rel32, r.addend, self.target(t, false, classes))
    }
}

type FuncInitKey<'a, I> =
    (&'a [u8], RelocList<I>, &'a UnwindInfo, LsdaKey<'a>, u32, (&'a [forge_codegen::JumpTable], &'a [forge_codegen::Constant]));
type DataInitKey<'a, I> = (&'a [u8], RelocList<I>, u32);

#[inline]
fn func_init_key<'a>(
    cf: &'a CompiledFunction,
    ctx: RelocCtx<'a>,
    tag: u32,
) -> FuncInitKey<'a, impl ExactSizeIterator<Item = (u32, RelocKind, i64, Target)> + Clone + 'a> {
    let relocs = RelocList(cf.relocs.iter().map(move |r| ctx.code_reloc(r, None)));
    // (An LSDA's type table names its types: `lsda_relocs`.)
    let lsda = (&cf.lsda[..], &cf.lsda_relocs[..], cf.personality);
    (&cf.code[..], relocs, &cf.unwind, lsda, tag, (&cf.jump_tables[..], &cf.constants[..]))
}

#[inline]
fn data_init_key<'a>(
    d: &'a forge_ir::DataDecl,
    ctx: RelocCtx<'a>,
    dtag: u32,
) -> DataInitKey<'a, impl ExactSizeIterator<Item = (u32, bool, i64, Target)> + Clone + 'a> {
    let relocs = RelocList(d.relocs.iter().map(move |r| ctx.data_reloc(r, None)));
    (&d.bytes[..], relocs, dtag)
}

#[inline]
fn func_init_fingerprint(cf: &CompiledFunction, ctx: RelocCtx<'_>, tag: u32) -> u64 {
    let mut h = rustc_hash::FxHasher::default();
    func_init_key(cf, ctx, tag).hash(&mut h);
    h.finish()
}

#[inline]
fn data_init_fingerprint(d: &forge_ir::DataDecl, ctx: RelocCtx<'_>, dtag: u32) -> u64 {
    let mut h = rustc_hash::FxHasher::default();
    data_init_key(d, ctx, dtag).hash(&mut h);
    h.finish()
}

/// Phase 2 (functions): linear scan over `u64` fingerprints to short-circuit
/// unique singletons without touching code bytes, followed by exact structural
/// equality resolution in ascending index order only for multi-member buckets.
fn assign_bucketed_func_classes(
    funcs: &[(FuncId, CompiledFunction)],
    ctx: RelocCtx<'_>,
    tags: &[u32],
    f_fp: &[AtomicU64],
    class: &mut [u32],
) {
    let nf = funcs.len();
    let mut fp_counts: FxHashMap<u64, (u32, u32)> = FxHashMap::with_capacity_and_hasher(nf, Default::default());
    let mut multi_pairs: Vec<(u32, u32)> = Vec::new();
    for (k, &ok) in ctx.f_ok.iter().enumerate() {
        if !ok {
            continue;
        }
        let fp = f_fp[k].load(Ordering::Relaxed);
        match fp_counts.entry(fp) {
            Entry::Vacant(e) => {
                e.insert((k as u32, 1));
            }
            Entry::Occupied(mut e) => {
                let (first, count) = e.get_mut();
                *count += 1;
                multi_pairs.push((k as u32, *first));
            }
        }
    }
    drop(fp_counts);
    if multi_pairs.is_empty() {
        return;
    }
    // Only allocated if a 64-bit fingerprint collision occurs inside a bucket.
    let mut extra_reps: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
    for &(k, first) in &multi_pairs {
        let k_idx = k as usize;
        let first_idx = first as usize;
        let k_key = func_init_key(&funcs[k_idx].1, ctx, tag_at(tags, k_idx));
        if k_key == func_init_key(&funcs[first_idx].1, ctx, tag_at(tags, first_idx)) {
            class[k_idx] = first;
            continue;
        }
        let reps = extra_reps.entry(first).or_default();
        let mut matched = None;
        for &rep in reps.iter() {
            let rep_idx = rep as usize;
            if k_key == func_init_key(&funcs[rep_idx].1, ctx, tag_at(tags, rep_idx)) {
                matched = Some(rep);
                break;
            }
        }
        if let Some(rep) = matched {
            class[k_idx] = rep;
        } else {
            reps.push(k);
        }
    }
}

/// Phase 2 (data): linear scan over `u64` fingerprints to short-circuit unique
/// singletons without touching data bytes, followed by exact structural
/// equality resolution in ascending index order only for multi-member buckets.
fn assign_bucketed_data_classes(
    decls: &ModuleDecls,
    ctx: RelocCtx<'_>,
    data_tags: &[u32],
    d_fp: &[AtomicU64],
    class_data: &mut [u32],
) {
    let nd = decls.datas.len();
    let mut fp_counts: FxHashMap<u64, (u32, u32)> = FxHashMap::with_capacity_and_hasher(nd, Default::default());
    let mut multi_pairs: Vec<(u32, u32)> = Vec::new();
    for (i, &ok) in ctx.d_ok.iter().enumerate() {
        if !ok {
            continue;
        }
        let fp = d_fp[i].load(Ordering::Relaxed);
        match fp_counts.entry(fp) {
            Entry::Vacant(e) => {
                e.insert((i as u32, 1));
            }
            Entry::Occupied(mut e) => {
                let (first, count) = e.get_mut();
                *count += 1;
                multi_pairs.push((i as u32, *first));
            }
        }
    }
    drop(fp_counts);
    if multi_pairs.is_empty() {
        return;
    }
    let mut extra_reps: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
    for &(i, first) in &multi_pairs {
        let i_idx = i as usize;
        let first_idx = first as usize;
        let i_key = data_init_key(&decls.datas[i_idx], ctx, tag_at(data_tags, i_idx));
        if i_key == data_init_key(&decls.datas[first_idx], ctx, tag_at(data_tags, first_idx)) {
            class_data[i_idx] = (ctx.nf + first_idx) as u32;
            continue;
        }
        let reps = extra_reps.entry(first).or_default();
        let mut matched = None;
        for &rep in reps.iter() {
            let rep_idx = rep as usize;
            if i_key == data_init_key(&decls.datas[rep_idx], ctx, tag_at(data_tags, rep_idx)) {
                matched = Some(rep);
                break;
            }
        }
        if let Some(rep) = matched {
            class_data[i_idx] = (ctx.nf + rep as usize) as u32;
        } else {
            reps.push(i);
        }
    }
}

/// Folding by partition refinement: the functions (and constants) that
/// are the same but for what their relocations name start in one class,
/// and a class is split while two of its members name, at the same
/// place, targets of different classes. What is left in a class when
/// nothing splits is the same code once every class is one symbol,
/// whatever cycles the references make. `None` when that takes more
/// rounds than a chain of references in real code is long. With
/// `exact_addresses`, only what a function calls is compared by class, and
/// not a function whose address it takes.
#[allow(clippy::too_many_arguments)]
fn refine(
    decls: &ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
    slot: &[u32],
    f_ok: &[bool],
    d_ok: &[bool],
    tags: &[u32],
    data_tags: &[u32],
    exact_addresses: bool,
) -> Option<(Vec<u32>, Vec<u32>)> {
    refine_with_threshold(decls, funcs, slot, f_ok, d_ok, tags, data_tags, exact_addresses, PAR_ICF_MIN, forge_ir::threads::limit())
}

#[allow(clippy::too_many_arguments)]
fn refine_with_threshold(
    decls: &ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
    slot: &[u32],
    f_ok: &[bool],
    d_ok: &[bool],
    tags: &[u32],
    data_tags: &[u32],
    exact_addresses: bool,
    par_min: usize,
    threads: usize,
) -> Option<(Vec<u32>, Vec<u32>)> {
    let (nf, nd) = (funcs.len(), decls.datas.len());
    let ctx = RelocCtx { slot, f_ok, d_ok, nf, exact_addresses };
    // Classes are named by their first member: functions then constants.
    let mut class: Vec<u32> = (0..(nf + nd) as u32).collect();
    // Phase 1 & 2: parallel congruence-respecting fingerprinting + exact
    // singleton elimination + bucketed initial class assignment when above
    // `par_min`, falling back to serial map insertion for small inputs.
    if nf >= par_min && nf > 0 {
        let f_fp: Vec<AtomicU64> = (0..nf).map(|_| AtomicU64::new(0)).collect();
        let next = AtomicUsize::new(0);
        let nthreads = threads.clamp(1, nf.div_ceil(PAR_ICF_CHUNK));
        forge_ir::threads::run(nthreads, || loop {
            let start = next.fetch_add(PAR_ICF_CHUNK, Ordering::Relaxed);
            if start >= nf {
                break;
            }
            let end = (start + PAR_ICF_CHUNK).min(nf);
            for k in start..end {
                if f_ok[k] {
                    f_fp[k].store(func_init_fingerprint(&funcs[k].1, ctx, tag_at(tags, k)), Ordering::Relaxed);
                }
            }
        });
        assign_bucketed_func_classes(funcs, ctx, tags, &f_fp, &mut class[..nf]);
    } else {
        let mut seen = FxHashMap::with_capacity_and_hasher(nf, Default::default());
        for k in 0..nf {
            if !f_ok[k] {
                continue;
            }
            class[k] = *seen.entry(func_init_key(&funcs[k].1, ctx, tag_at(tags, k))).or_insert(k as u32);
        }
    }
    if nd >= par_min && nd > 0 {
        let d_fp: Vec<AtomicU64> = (0..nd).map(|_| AtomicU64::new(0)).collect();
        let next = AtomicUsize::new(0);
        let nthreads = threads.clamp(1, nd.div_ceil(PAR_ICF_CHUNK));
        forge_ir::threads::run(nthreads, || loop {
            let start = next.fetch_add(PAR_ICF_CHUNK, Ordering::Relaxed);
            if start >= nd {
                break;
            }
            let end = (start + PAR_ICF_CHUNK).min(nd);
            for i in start..end {
                if d_ok[i] {
                    d_fp[i].store(data_init_fingerprint(&decls.datas[i], ctx, tag_at(data_tags, i)), Ordering::Relaxed);
                }
            }
        });
        assign_bucketed_data_classes(decls, ctx, data_tags, &d_fp, &mut class[nf..]);
    } else {
        let mut seen = FxHashMap::with_capacity_and_hasher(nd, Default::default());
        for i in 0..nd {
            if !d_ok[i] {
                continue;
            }
            class[nf + i] = *seen.entry(data_init_key(&decls.datas[i], ctx, tag_at(data_tags, i))).or_insert((nf + i) as u32);
        }
    }
    refine_from_initial_classes(decls, funcs, ctx, class, par_min, threads)
}

/// Phase 3: filtered partition refinement from an exact canonical round-0
/// `class` vector. From `par_min` candidates a round runs on `threads`
/// threads; the result is the same.
fn refine_from_initial_classes(
    decls: &ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
    ctx: RelocCtx<'_>,
    mut class: Vec<u32>,
    par_min: usize,
    threads: usize,
) -> Option<(Vec<u32>, Vec<u32>)> {
    const MAX_ROUNDS: usize = 64;
    type HashChunk = (Vec<(u32, u64)>, [u32; ICF_SHARDS]);
    let nf = funcs.len();
    // Only a class with multiple members and relocations can split. Include
    // its representative so that numbering stays in first-member order.
    let mut candidates: Vec<usize> = {
        let mut can_split = vec![false; class.len()];
        for (n, &c) in class.iter().enumerate() {
            if n != c as usize {
                let has_relocs = if n < nf { !funcs[n].1.relocs.is_empty() } else { !decls.datas[n - nf].relocs.is_empty() };
                can_split[c as usize] = has_relocs;
            }
        }
        (0..class.len()).filter(|&n| can_split[class[n] as usize]).collect()
    };
    let mut next = Vec::with_capacity(candidates.len());
    let mut class_members = vec![0u32; class.len()];
    for _ in 0..MAX_ROUNDS {
        let nc = candidates.len();
        if nc == 0 {
            let dcanon = class[nf..].iter().map(|&c| c - nf as u32).collect();
            class.truncate(nf);
            return Some((class, dcanon));
        }
        let code_count = candidates.partition_point(|&n| n < nf);
        let r_threads = if nc >= par_min { threads } else { 1 };
        let changed = if r_threads > 1 {
            let class_ref = &class;
            let cands_ref = &candidates;
            let num_chunks = nc.div_ceil(ICF_CHUNK);
            let chunk_hashes: Vec<Mutex<HashChunk>> =
                (0..num_chunks).map(|_| Mutex::new((Vec::new(), [0u32; ICF_SHARDS]))).collect();
            let next_chunk = AtomicUsize::new(0);
            forge_ir::threads::run(r_threads.min(num_chunks), || {
                loop {
                    let ci = next_chunk.fetch_add(1, Ordering::Relaxed);
                    if ci >= num_chunks {
                        break;
                    }
                    let start = ci * ICF_CHUNK;
                    let end = (start + ICF_CHUNK).min(nc);
                    let mut local = Vec::with_capacity(end - start);
                    let mut counts = [0u32; ICF_SHARDS];
                    for (offset, &n) in cands_ref[start..end].iter().enumerate() {
                        let pos = start + offset;
                        let h = if n < nf {
                            let relocs = RelocList(funcs[n].1.relocs.iter().map(|r| ctx.code_reloc(r, Some(class_ref))));
                            fx_hash(&(class_ref[n], relocs))
                        } else {
                            let relocs = RelocList(decls.datas[n - nf].relocs.iter().map(|r| ctx.data_reloc(r, Some(class_ref))));
                            fx_hash(&(class_ref[n], relocs))
                        };
                        counts[(h as usize) & (ICF_SHARDS - 1)] += 1;
                        local.push((pos as u32, h));
                    }
                    *chunk_hashes[ci].lock().unwrap() = (local, counts);
                }
            });
            let mut shard_totals = [0usize; ICF_SHARDS];
            let mut chunks_vec = Vec::with_capacity(num_chunks);
            for slot_m in chunk_hashes {
                let (local, counts) = slot_m.into_inner().unwrap();
                for (total, &cnt) in shard_totals.iter_mut().zip(&counts) {
                    *total += cnt as usize;
                }
                chunks_vec.push(local);
            }
            let mut shards: Vec<Vec<(u32, u64)>> = shard_totals.iter().map(|&n| Vec::with_capacity(n)).collect();
            for local in chunks_vec {
                for (pos, h) in local {
                    shards[(h as usize) & (ICF_SHARDS - 1)].push((pos, h));
                }
            }
            let shard_updates: Vec<Mutex<Vec<(usize, u32)>>> = (0..ICF_SHARDS).map(|_| Mutex::new(Vec::new())).collect();
            let any_changed = AtomicBool::new(false);
            let next_shard = AtomicUsize::new(0);
            forge_ir::threads::run(r_threads.min(ICF_SHARDS), || {
                loop {
                    let s = next_shard.fetch_add(1, Ordering::Relaxed);
                    if s >= ICF_SHARDS {
                        break;
                    }
                    let items = &shards[s];
                    if items.is_empty() {
                        continue;
                    }
                    let mut code: HashMap<HashedKey<_>, u32, IdentityBuildHasher> =
                        HashMap::with_capacity_and_hasher(items.len(), IdentityBuildHasher);
                    let mut data: HashMap<HashedKey<_>, u32, IdentityBuildHasher> =
                        HashMap::with_capacity_and_hasher(items.len(), IdentityBuildHasher);
                    let mut updates = Vec::new();
                    let mut local_changed = false;
                    for &(pos, hash) in items {
                        let n = cands_ref[pos as usize];
                        let c = if n < nf {
                            let relocs = RelocList(funcs[n].1.relocs.iter().map(|r| ctx.code_reloc(r, Some(class_ref))));
                            *code.entry(HashedKey { hash, key: (class_ref[n], relocs) }).or_insert(n as u32)
                        } else {
                            let relocs = RelocList(decls.datas[n - nf].relocs.iter().map(|r| ctx.data_reloc(r, Some(class_ref))));
                            *data.entry(HashedKey { hash, key: (class_ref[n], relocs) }).or_insert(n as u32)
                        };
                        if c != class_ref[n] {
                            local_changed = true;
                            updates.push((n, c));
                        }
                    }
                    if local_changed {
                        any_changed.store(true, Ordering::Relaxed);
                        *shard_updates[s].lock().unwrap() = updates;
                    }
                }
            });
            let changed = any_changed.load(Ordering::Relaxed);
            if changed {
                for slot_m in shard_updates {
                    for (n, c) in slot_m.into_inner().unwrap() {
                        class[n] = c;
                    }
                }
            }
            changed
        } else {
            let mut code = FxHashMap::with_capacity_and_hasher(code_count, Default::default());
            let mut data = FxHashMap::with_capacity_and_hasher(nc - code_count, Default::default());
            let mut changed = false;
            next.clear();
            for &n in &candidates {
                let c = if n < nf {
                    let relocs = RelocList(funcs[n].1.relocs.iter().map(|r| ctx.code_reloc(r, Some(&class))));
                    *code.entry((class[n], relocs)).or_insert(n as u32)
                } else {
                    let relocs = RelocList(decls.datas[n - nf].relocs.iter().map(|r| ctx.data_reloc(r, Some(&class))));
                    *data.entry((class[n], relocs)).or_insert(n as u32)
                };
                next.push(c);
                changed |= c != class[n];
            }
            if changed {
                for (&n, &c) in candidates.iter().zip(&next) {
                    class[n] = c;
                }
            }
            changed
        };
        if !changed {
            let dcanon = class[nf..].iter().map(|&c| c - nf as u32).collect();
            class.truncate(nf);
            return Some((class, dcanon));
        }
        // Singleton classes can never split in later rounds; prune them from
        // `candidates` while keeping their fixed representative in `class`.
        for &n in &candidates {
            class_members[class[n] as usize] += 1;
        }
        let class_ref = &class;
        let members_ref = &class_members;
        candidates.retain(|&n| members_ref[class_ref[n] as usize] >= 2);
        class_members.fill(0);
    }
    None
}

/// Folding to a fixed point from below: what is identical folds, then
/// what became identical. It misses the cycles.
fn fixed_point(
    decls: &ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
    slot: &[u32],
    f_ok: &[bool],
    d_ok: &[bool],
    tags: &[u32],
    data_tags: &[u32],
) -> (Vec<u32>, Vec<u32>) {
    let mut fcanon: Vec<u32> = (0..funcs.len() as u32).collect();
    let mut dcanon: Vec<u32> = (0..decls.datas.len() as u32).collect();
    for _ in 0..8 {
        let mut changed = false;
        {
            // Sized for every function: a table that grows hashes the code
            // of all its keys again, each time.
            let mut seen: FxHashMap<FunctionKey<'_>, u32> = FxHashMap::with_capacity_and_hasher(funcs.len(), Default::default());
            for (k, (_, cf)) in funcs.iter().enumerate() {
                if !f_ok[k] || fcanon[k] != k as u32 {
                    continue;
                }
                let relocs = cf
                    .relocs
                    .iter()
                    .map(|r| {
                        let mut r = *r;
                        r.target = match r.target {
                            RelocTarget::Func(f) if slot[f.index()] != u32::MAX => {
                                RelocTarget::Func(funcs[fcanon[slot[f.index()] as usize] as usize].0)
                            }
                            RelocTarget::Data(d) => RelocTarget::Data(DataId::new(dcanon[d.index()] as usize)),
                            t => t,
                        };
                        r
                    })
                    .collect();
                let lsda = (&cf.lsda[..], &cf.lsda_relocs[..], cf.personality);
                match seen.entry((&cf.code[..], relocs, &cf.unwind, lsda, tag_at(tags, k), (&cf.jump_tables[..], &cf.constants[..]))) {
                    Entry::Occupied(e) => {
                        fcanon[k] = *e.get();
                        changed = true;
                    }
                    Entry::Vacant(e) => {
                        e.insert(k as u32);
                    }
                }
            }
        }
        {
            let mut seen: FxHashMap<(&[u8], Vec<forge_ir::DataReloc>, u32), u32> =
                FxHashMap::with_capacity_and_hasher(decls.datas.len(), Default::default());
            for (i, d) in decls.datas.iter().enumerate() {
                if !d_ok[i] || dcanon[i] != i as u32 {
                    continue;
                }
                let relocs = d
                    .relocs
                    .iter()
                    .map(|r| {
                        let mut r = *r;
                        r.target = match r.target {
                            IrSymbol::Func(f) if slot[f.index()] != u32::MAX => {
                                IrSymbol::Func(funcs[fcanon[slot[f.index()] as usize] as usize].0)
                            }
                            IrSymbol::Data(t) => IrSymbol::Data(DataId::new(dcanon[t.index()] as usize)),
                            t => t,
                        };
                        r
                    })
                    .collect();
                match seen.entry((&d.bytes[..], relocs, tag_at(data_tags, i))) {
                    Entry::Occupied(e) => {
                        dcanon[i] = *e.get();
                        changed = true;
                    }
                    Entry::Vacant(e) => {
                        e.insert(i as u32);
                    }
                }
            }
        }
        if !changed {
            break;
        }
        // A representative precedes what folds into it.
        for k in 0..fcanon.len() {
            fcanon[k] = fcanon[fcanon[k] as usize];
        }
        for i in 0..dcanon.len() {
            dcanon[i] = dcanon[dcanon[i] as usize];
        }
    }
    (fcanon, dcanon)
}

/// Whether `d` is an anonymous constant allocation (see [`ANON_DATA_PREFIX`]).
pub(crate) fn is_anon_const(d: &forge_ir::DataDecl) -> bool {
    d.linkage == Linkage::Local
        && d.kind == DataKind::ReadOnly
        && !d.bytes.is_empty()
        && d.section.is_none()
        && d.name.starts_with(ANON_DATA_PREFIX)
}

/// Content keys of the anonymous constant allocations: two allocations
/// with the same key have the same contents in every object file of a
/// link, so the linker may keep one of them (a crate's copies of the
/// source paths, panic messages and `Location`s of the generic code it
/// instantiates are the same as the other crates').
///
/// The key hashes the alignment, the bytes and the relocations; a
/// relocation target is named by its key when it is an anonymous constant
/// and by its symbol name otherwise. An allocation that refers to a local
/// symbol has no key (the name means something else in another object),
/// nor does one on a reference cycle.
pub(crate) fn content_keys(decls: &ModuleDecls, dcanon: &[u32], rep_align: &[u32]) -> Vec<Option<u128>> {
    use std::hash::Hasher;
    #[derive(Clone, Copy)]
    enum State {
        New,
        Busy,
        Done(Option<u128>),
    }
    fn key(
        decls: &ModuleDecls,
        dcanon: &[u32],
        rep_align: &[u32],
        state: &mut [State],
        meta: &mut Vec<u8>,
        i: usize,
        depth: u32,
    ) -> Option<u128> {
        match state[i] {
            State::Done(k) => return k,
            State::Busy => return None,
            State::New => {}
        }
        state[i] = State::Busy;
        let base = meta.len();
        let k = (|| {
            let d = &decls.datas[i];
            if !is_anon_const(d) || depth > 100 {
                return None;
            }
            // Everything but the bytes, as fixed-size fields and
            // length-prefixed names: hashed in one call (a hasher call
            // costs more than hashing a few bytes). Keep `rep_align[i]` in the
            // key so cross-object weak coalescing never picks a lower-aligned atom.
            meta.extend_from_slice(&rep_align[i].to_le_bytes());
            meta.extend_from_slice(&(d.bytes.len() as u64).to_le_bytes());
            meta.extend_from_slice(&(d.relocs.len() as u64).to_le_bytes());
            let name = |meta: &mut Vec<u8>, tag: u8, name: &str| {
                meta.push(tag);
                meta.extend_from_slice(&(name.len() as u64).to_le_bytes());
                meta.extend_from_slice(name.as_bytes());
            };
            for r in &d.relocs {
                meta.extend_from_slice(&r.offset.to_le_bytes());
                meta.extend_from_slice(&r.addend.to_le_bytes());
                // (Only for these: the other keys stay what they were.)
                if r.rel32 {
                    meta.push(b'r');
                }
                match r.target {
                    IrSymbol::Func(f) => {
                        let f = decls.func(f);
                        if f.linkage == Linkage::Local {
                            return None;
                        }
                        name(meta, b'f', &f.name);
                    }
                    IrSymbol::Data(t) => {
                        let t = dcanon[t.index()] as usize;
                        let td = &decls.datas[t];
                        if is_anon_const(td) {
                            let k = key(decls, dcanon, rep_align, state, meta, t, depth + 1)?;
                            meta.push(b'c');
                            meta.extend_from_slice(&k.to_le_bytes());
                        } else if td.linkage == Linkage::Local {
                            return None;
                        } else {
                            name(meta, b'd', &td.name);
                        }
                    }
                }
            }
            // Two SipHash values of the same input under different
            // prefixes: a 128-bit key.
            let mut h = [std::collections::hash_map::DefaultHasher::new(), std::collections::hash_map::DefaultHasher::new()];
            h[1].write_u8(0x5a);
            let slice = &meta[base..];
            for h in &mut h {
                h.write(slice);
                h.write(&d.bytes);
            }
            Some(((h[0].finish() as u128) << 64) | h[1].finish() as u128)
        })();
        meta.truncate(base);
        state[i] = State::Done(k);
        k
    }
    let nd = decls.datas.len();
    let mut state = vec![State::New; nd];
    // Leaf anonymous constants (no relocations) depend only on their own bytes
    // and alignment, so hash them in parallel before walking the relocation DAG.
    let threads = crate::parallel_limit(nd, crate::PAR_THRESHOLD);
    if threads > 1 {
        let leaves: Vec<usize> = (0..nd)
            .filter(|&i| dcanon[i] == i as u32 && is_anon_const(&decls.datas[i]) && decls.datas[i].relocs.is_empty())
            .collect();
        if leaves.len() >= crate::PAR_THRESHOLD {
            let num_chunks = leaves.len().div_ceil(ICF_CHUNK);
            let slots: Vec<Mutex<Vec<(usize, u128)>>> = (0..num_chunks).map(|_| Mutex::new(Vec::new())).collect();
            let next_chunk = AtomicUsize::new(0);
            let leaves_ref = &leaves;
            forge_ir::threads::run(threads.min(num_chunks), || {
                let mut hdr = [0u8; 20];
                loop {
                    let ci = next_chunk.fetch_add(1, Ordering::Relaxed);
                    if ci >= num_chunks {
                        break;
                    }
                    let start = ci * ICF_CHUNK;
                    let end = (start + ICF_CHUNK).min(leaves_ref.len());
                    let mut out = Vec::with_capacity(end - start);
                    for &i in &leaves_ref[start..end] {
                        let d = &decls.datas[i];
                        // As in `key`: the alignment the representative is emitted with.
                        hdr[0..4].copy_from_slice(&rep_align[i].to_le_bytes());
                        hdr[4..12].copy_from_slice(&(d.bytes.len() as u64).to_le_bytes());
                        hdr[12..20].copy_from_slice(&0u64.to_le_bytes());
                        let mut h = [
                            std::collections::hash_map::DefaultHasher::new(),
                            std::collections::hash_map::DefaultHasher::new(),
                        ];
                        h[1].write_u8(0x5a);
                        for h in &mut h {
                            h.write(&hdr);
                            h.write(&d.bytes);
                        }
                        out.push((i, ((h[0].finish() as u128) << 64) | h[1].finish() as u128));
                    }
                    *slots[ci].lock().unwrap() = out;
                }
            });
            for slot_m in slots {
                for (i, k) in slot_m.into_inner().unwrap() {
                    state[i] = State::Done(Some(k));
                }
            }
        }
    }
    let mut meta = Vec::with_capacity(256);
    (0..nd)
        .map(|i| if dcanon[i] == i as u32 { key(decls, dcanon, rep_align, &mut state, &mut meta, i, 0) } else { None })
        .collect()
}

/// A 128-bit key of `bytes`: like [`content_keys`], without relocations.
pub(crate) fn bytes_key(bytes: &[u8]) -> u128 {
    use std::hash::Hasher;
    let mut h = [std::collections::hash_map::DefaultHasher::new(), std::collections::hash_map::DefaultHasher::new()];
    h[1].write_u8(0x5a);
    for h in &mut h {
        h.write(bytes);
    }
    ((h[0].finish() as u128) << 64) | h[1].finish() as u128
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_codegen::{Reloc, RelocKind};

    /// `bl target; ret` after `nops` nops.
    fn calls(d: &ModuleDecls, name: &str, target: &str, nops: usize) -> (FuncId, CompiledFunction) {
        let words = std::iter::repeat_n(0xD503_201Fu32, nops).chain([0x9400_0000, 0xD65F_03C0]);
        let cf = CompiledFunction {
            lines: Vec::new(),
            code: words.flat_map(|w| w.to_le_bytes()).collect(),
            relocs: vec![Reloc { offset: 4 * nops as u32, kind: RelocKind::Arm64Call26, target: RelocTarget::Func(d.func_by_name(target).unwrap()), addend: 0 }],
            align: 4,
            unwind: UnwindInfo::CompactUnwind(0x0200_0000),
            num_insts: nops as u32 + 2,
            lsda: Vec::new(),
            cold: false,
            ..Default::default()
        };
        (d.func_by_name(name).unwrap(), cf)
    }

    #[test]
    fn copies_of_recursive_functions_fold() {
        let names = ["a", "b", "p1", "q1", "p2", "q2", "c", "e", "x", "y", "z"];
        let ir: String =
            names.iter().map(|n| format!("func @{n}() local {{\nblock0:\n  return\n}}\n")).chain(["decl @ext() import\n".to_string()]).collect();
        let m = forge_ir::parse::parse_module(&ir).unwrap();
        let d = &m.decls;
        let funcs = vec![
            // Two copies of a function that calls itself.
            calls(d, "a", "a", 0),
            calls(d, "b", "b", 0),
            // Two copies of a pair that call each other.
            calls(d, "p1", "q1", 1),
            calls(d, "q1", "p1", 2),
            calls(d, "p2", "q2", 1),
            calls(d, "q2", "p2", 2),
            // The code of `a`, calling something else.
            calls(d, "c", "ext", 0),
            calls(d, "e", "p1", 0),
            // A chain: `x` and `y` have the same code, and `y` calls what
            // `x` calls only once `z` is told apart from `a`.
            calls(d, "x", "a", 3),
            calls(d, "y", "z", 3),
            calls(d, "z", "ext", 0),
        ];
        let (fcanon, _) = fold_identical(d, &funcs, true);
        //                 a  b  p1 q1 p2 q2 c  e  x  y  z
        assert_eq!(fcanon, [0, 0, 2, 3, 2, 3, 6, 7, 8, 9, 6]);
        // The fixed point from below folds none of the cycles.
        let slot: Vec<u32> = (0..d.funcs.len()).map(|i| funcs.iter().position(|f| f.0.index() == i).map_or(u32::MAX, |k| k as u32)).collect();
        let (fcanon, _) = fixed_point(d, &funcs, &slot, &vec![true; funcs.len()], &[], &[], &[]);
        assert_eq!(fcanon, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 6]);
    }

    /// An import that is the module's first function must not look like a
    /// defined one: these two name `ext` and `g` in opposite order.
    #[test]
    fn swapped_import_and_definition_do_not_fold() {
        assert_eq!(fold_swapped().0, [0, 1, 2]);
    }

    #[test]
    fn tables_with_swapped_import_and_definition_do_not_fold() {
        assert_eq!(fold_swapped().1, [0, 1]);
    }

    fn fold_swapped() -> (Vec<u32>, Vec<u32>) {
        let ir = r#"
decl @ext() import
func @g() local {
block0:
  return
}
func @ab() local {
block0:
  return
}
func @ba() local {
block0:
  return
}
data @__forge_alloc.0 local rodata align 8 zero 16 reloc 0 @ext reloc 8 @g
data @__forge_alloc.1 local rodata align 8 zero 16 reloc 0 @g reloc 8 @ext
"#;
        let m = forge_ir::parse::parse_module(ir).unwrap();
        let d = &m.decls;
        assert_eq!(d.func_by_name("ext"), Some(FuncId(0)));
        // `bl first; bl second; ret`.
        let two = |name: &str, targets: [&str; 2]| {
            let (id, mut cf) = calls(d, name, targets[0], 0);
            cf.code = [0x9400_0000u32, 0x9400_0000, 0xD65F_03C0].iter().flat_map(|w| w.to_le_bytes()).collect();
            let mut second = cf.relocs[0];
            (second.offset, second.target) = (4, RelocTarget::Func(d.func_by_name(targets[1]).unwrap()));
            cf.relocs.push(second);
            (id, cf)
        };
        let funcs = vec![calls(d, "g", "g", 1), two("ab", ["ext", "g"]), two("ba", ["g", "ext"])];
        fold_identical(d, &funcs, true)
    }

    #[test]
    fn alignment_agnostic_and_hot_cold_unified_folding() {
        let ir = r#"
data @__forge_alloc.0 local rodata align 1 = "\01\02\03\04\05\06\07\08"
data @__forge_alloc.1 local rodata align 16 = "\01\02\03\04\05\06\07\08"
data @__forge_alloc.2 local rodata align 16 = "\01\02\03\04\05\06\07\08"
func @cold_lo() export {
block0:
  return
}
func @hot_hi() export {
block0:
  return
}
"#;
        let m = forge_ir::parse::parse_module(ir).unwrap();
        let d = &m.decls;
        let body = vec![0x90, 0xC3];
        let funcs = vec![
            (
                d.func_by_name("cold_lo").unwrap(),
                CompiledFunction { code: body.clone(), align: 4, cold: true, ..Default::default() },
            ),
            (
                d.func_by_name("hot_hi").unwrap(),
                CompiledFunction { code: body, align: 16, cold: false, ..Default::default() },
            ),
        ];
        let (fcanon, dcanon) = fold_identical(d, &funcs, true);
        assert_eq!(fcanon, [0, 0]);
        assert_eq!(dcanon, [0, 0, 0]);
        let (rep_falign, rep_cold) = func_rep_props(&funcs, &fcanon);
        assert_eq!(rep_falign[0], 16);
        assert!(!rep_cold[0]);
        let rep_dalign = data_rep_align(d, &dcanon);
        assert_eq!(rep_dalign[0], 16);
        // `content_keys` hashes `rep_align[i]` (16), not the representative's
        // original lower alignment (1), so cross-object coalescing matches an
        // align-16 standalone constant and never coalesces with an align-1 one.
        let keys = content_keys(d, &dcanon, &rep_dalign);
        let standalone16 = forge_ir::parse::parse_module(
            r#"data @__forge_alloc.0 local rodata align 16 = "\01\02\03\04\05\06\07\08""#,
        )
        .unwrap();
        let k16 = content_keys(&standalone16.decls, &[0], &[16]);
        let standalone1 = forge_ir::parse::parse_module(
            r#"data @__forge_alloc.0 local rodata align 1 = "\01\02\03\04\05\06\07\08""#,
        )
        .unwrap();
        let k1 = content_keys(&standalone1.decls, &[0], &[1]);
        assert_eq!(keys[0], k16[0]);
        assert_ne!(keys[0], k1[0]);
    }

    fn build_inputs(decls: &ModuleDecls, funcs: &[(FuncId, CompiledFunction)]) -> (Vec<u32>, Vec<bool>, Vec<bool>) {
        let mut slot = vec![u32::MAX; decls.funcs.len()];
        for (k, (id, _)) in funcs.iter().enumerate() {
            slot[id.index()] = k as u32;
        }
        let f_ok: Vec<bool> =
            funcs.iter().map(|(id, cf)| !decls.func(*id).linkage.is_weak() && !cf.code.is_empty()).collect();
        let d_ok: Vec<bool> = decls.datas.iter().map(is_anon_const).collect();
        (slot, f_ok, d_ok)
    }

    fn assert_serial_parallel_parity(
        decls: &ModuleDecls,
        funcs: &[(FuncId, CompiledFunction)],
        tags: &[u32],
        data_tags: &[u32],
    ) -> (Vec<u32>, Vec<u32>) {
        let (slot, f_ok, d_ok) = build_inputs(decls, funcs);
        let serial = refine_with_threshold(decls, funcs, &slot, &f_ok, &d_ok, tags, data_tags, false, usize::MAX, 1)
            .expect("serial refine should converge");
        let par1 = refine_with_threshold(decls, funcs, &slot, &f_ok, &d_ok, tags, data_tags, false, 0, 1)
            .expect("parallel 1-thread refine should converge");
        let par8 = refine_with_threshold(decls, funcs, &slot, &f_ok, &d_ok, tags, data_tags, false, 0, 8)
            .expect("parallel 8-thread refine should converge");
        let prod = refine(decls, funcs, &slot, &f_ok, &d_ok, tags, data_tags, false).expect("default refine should converge");
        assert_eq!(par1, serial, "parallel 1-thread diverged from serial");
        assert_eq!(par8, serial, "parallel 8-thread diverged from serial");
        assert_eq!(prod, serial, "default threshold refine diverged from serial");
        serial
    }

    fn empty_sig() -> forge_ir::Signature {
        forge_ir::Signature::new(&[], &[])
    }

    fn call_cf(target: FuncId, nops: usize) -> CompiledFunction {
        let words = std::iter::repeat_n(0xD503_201Fu32, nops).chain([0x9400_0000, 0xD65F_03C0]);
        CompiledFunction {
            code: words.flat_map(u32::to_le_bytes).collect(),
            relocs: vec![Reloc {
                offset: 4 * nops as u32,
                kind: RelocKind::Arm64Call26,
                target: RelocTarget::Func(target),
                addend: 0,
            }],
            align: 4,
            unwind: UnwindInfo::CompactUnwind(0x0200_0000),
            num_insts: nops as u32 + 2,
            ..Default::default()
        }
    }

    fn data_ref_cf(target: DataId, tag_byte: u8) -> CompiledFunction {
        CompiledFunction {
            code: vec![0x48, 0x8D, 0x05, 0x00, 0x00, 0x00, 0x00, tag_byte, 0xC3],
            relocs: vec![Reloc {
                offset: 3,
                kind: RelocKind::X86PcRel32,
                target: RelocTarget::Data(target),
                addend: 0,
            }],
            align: 8,
            unwind: UnwindInfo::CompactUnwind(0x0100_0000),
            num_insts: 2,
            ..Default::default()
        }
    }

    fn add_anon_data(decls: &mut ModuleDecls, idx: usize, bytes: Vec<u8>, relocs: Vec<forge_ir::DataReloc>) -> DataId {
        let id = decls.declare_data(&format!("{ANON_DATA_PREFIX}{idx}"), Linkage::Local, DataKind::ReadOnly);
        let d = &mut decls.datas[id.index()];
        d.align = 8;
        d.bytes = bytes;
        d.relocs = relocs;
        id
    }

    /// `ext; g` and `g; ext` differ whichever id the import has, in the
    /// serial, parallel and fallback foldings alike.
    #[test]
    fn swapped_import_and_definition_do_not_fold_on_any_path() {
        for pad in [0, 1] {
            let mut decls = ModuleDecls::default();
            for i in 0..pad {
                decls.declare_func(&format!("pad{i}"), empty_sig(), Linkage::Import);
            }
            let ext = decls.declare_func("ext", empty_sig(), Linkage::Import);
            let g = decls.declare_func("g", empty_sig(), Linkage::Local);
            let two = |x: FuncId, y: FuncId| {
                let mut cf = call_cf(x, 0);
                cf.code = [0x9400_0000u32, 0x9400_0000, 0xD65F_03C0].iter().flat_map(|w| w.to_le_bytes()).collect();
                let mut second = cf.relocs[0];
                (second.offset, second.target) = (4, RelocTarget::Func(y));
                cf.relocs.push(second);
                cf
            };
            // The third repeats the first: folding still works.
            let mut funcs = vec![(g, call_cf(g, 1))];
            for (i, (x, y)) in [(ext, g), (g, ext), (ext, g)].into_iter().enumerate() {
                funcs.push((decls.declare_func(&format!("f{i}"), empty_sig(), Linkage::Local), two(x, y)));
                let reloc = |offset, f| forge_ir::DataReloc { offset, target: IrSymbol::Func(f), addend: 0, rel32: false };
                add_anon_data(&mut decls, i, vec![0; 16], vec![reloc(0, x), reloc(8, y)]);
            }
            let want = (vec![0, 1, 2, 1], vec![0, 1, 0]);
            assert_eq!(assert_serial_parallel_parity(&decls, &funcs, &[], &[]), want, "import id {pad}");
            let (slot, f_ok, d_ok) = build_inputs(&decls, &funcs);
            assert_eq!(fixed_point(&decls, &funcs, &slot, &f_ok, &d_ok, &[], &[]), want, "import id {pad}, fallback");
        }
    }

    #[test]
    fn parallel_parity_large_singletons_and_classes() {
        let mut decls = ModuleDecls::default();
        let ext0 = decls.declare_func("ext0", empty_sig(), Linkage::Import);
        let ext1 = decls.declare_func("ext1", empty_sig(), Linkage::Import);

        let nf = 1200usize;
        let mut funcs = Vec::with_capacity(nf);
        let mut tags = Vec::with_capacity(nf);

        // ~80% unique singletons + ~20% multi-member equivalence classes spread
        // across chunks, plus non-foldable Weak / empty-code entries and tag splits.
        for k in 0..nf {
            let linkage = if k % 150 == 149 { Linkage::Weak } else { Linkage::Local };
            let fid = decls.declare_func(&format!("fn_{k}"), empty_sig(), linkage);
            let (cf, tag) = if k % 5 == 0 {
                // 240 functions in 12 equivalence classes (20 copies each), with
                // a tag split on every 4th copy of class 0..3.
                let class_id = (k / 5) % 12;
                let code = vec![0x55, 0x48, 0x89, 0xE5, (class_id as u8).wrapping_mul(17), 0x5D, 0xC3];
                let relocs = if class_id % 3 == 0 {
                    vec![Reloc {
                        offset: 1,
                        kind: RelocKind::X86CallPc32,
                        target: RelocTarget::Func(if class_id % 2 == 0 { ext0 } else { ext1 }),
                        addend: 0,
                    }]
                } else {
                    Vec::new()
                };
                let t = if class_id < 4 && (k / 60) % 2 == 1 { 1 } else { 0 };
                (
                    CompiledFunction {
                        code,
                        relocs,
                        align: 16,
                        unwind: UnwindInfo::CompactUnwind(class_id as u32),
                        ..Default::default()
                    },
                    t,
                )
            } else if k % 300 == 298 {
                // Empty-code function: must not fold.
                (CompiledFunction::default(), 0)
            } else {
                // Unique singleton (~80% of all functions).
                let mut code = vec![0xB8];
                code.extend_from_slice(&(k as u32).to_le_bytes());
                code.push(0xC3);
                (
                    CompiledFunction {
                        code,
                        align: 16,
                        unwind: UnwindInfo::CompactUnwind(0x1000 + k as u32),
                        ..Default::default()
                    },
                    0,
                )
            };
            funcs.push((fid, cf));
            tags.push(tag);
        }

        // 600 data declarations (>= PAR_ICF_MIN): ~80% singletons + ~20% classes
        // + non-anonymous exported data + tag distinctions.
        let nd = 600usize;
        let mut data_tags = Vec::with_capacity(nd);
        for i in 0..nd {
            if i % 100 == 99 {
                let id = decls.declare_data(&format!("pub_data_{i}"), Linkage::Export, DataKind::ReadOnly);
                decls.datas[id.index()].bytes = vec![0xAA; 16];
                data_tags.push(0);
            } else if i % 5 == 0 {
                let grp = (i / 5) % 10;
                let bytes = vec![grp as u8; 16];
                let relocs = if grp % 2 == 0 {
                    vec![forge_ir::DataReloc { offset: 0, target: IrSymbol::Func(funcs[grp * 5].0), addend: 0, rel32: false }]
                } else {
                    Vec::new()
                };
                add_anon_data(&mut decls, i, bytes, relocs);
                data_tags.push(if grp < 3 && (i / 50) % 2 == 1 { 7 } else { 0 });
            } else {
                let mut bytes = vec![0xCC; 12];
                bytes.extend_from_slice(&(i as u32).to_le_bytes());
                add_anon_data(&mut decls, i, bytes, Vec::new());
                data_tags.push(0);
            }
        }

        let (fcanon, dcanon) = assert_serial_parallel_parity(&decls, &funcs, &tags, &data_tags);
        // Verify singletons stayed self-mapped, equivalent classes folded to
        // their first member, weak/empty stayed distinct, and tags split classes.
        assert_eq!(fcanon[1], 1);
        assert_eq!(fcanon[2], 2);
        // k = 0 and k = 120 are both class_id = 0, tag = 0 (k/60 = 0 vs 2).
        assert_eq!(fcanon[120], 0);
        // k = 60 is class_id = 0, tag = 1 -> must NOT fold into 0.
        assert_eq!(fcanon[60], 60);
        // k = 180 is class_id = 0, tag = 1 -> MUST fold into 60.
        assert_eq!(fcanon[180], 60);
        // k = 298 is empty-code -> self.
        assert_eq!(fcanon[298], 298);
        // k = 149 is Weak -> self.
        assert_eq!(fcanon[149], 149);
        // Data: i = 0 and i = 100 are grp = 0, dtag = 0 -> fold to 0.
        assert_eq!(dcanon[100], 0);
        // Data: i = 50 is grp = 0, dtag = 7 -> must NOT fold into 0.
        assert_eq!(dcanon[50], 50);
        // Data: i = 99 and i = 199 are Export non-anon -> must NOT fold.
        assert_eq!(dcanon[99], 99);
        assert_eq!(dcanon[199], 199);
    }

    #[test]
    fn parallel_parity_mutually_recursive_cycles_and_splits() {
        let mut decls = ModuleDecls::default();
        let ext1 = decls.declare_func("ext1", empty_sig(), Linkage::Import);
        let ext2 = decls.declare_func("ext2", empty_sig(), Linkage::Import);
        let names = [
            "a1", "a2", // 0, 1: self-recursive isomorphic pair
            "p1", "q1", // 2, 3: 2-cycle copy 1
            "p2", "q2", // 4, 5: 2-cycle copy 2 (isomorphic to p1/q1)
            "p3", "q3", // 6, 7: 2-cycle whose q3 diverges via helper
            "h1", "h2", // 8, 9: helpers calling ext1 vs ext2
            "r1", "s1", "t1", // 10, 11, 12: 3-cycle copy 1
            "r2", "s2", "t2", // 13, 14, 15: 3-cycle copy 2
            "x", "m1", "y", "m2", // 16..19: multi-round splitting chain
        ];
        let ids: Vec<FuncId> = names.iter().map(|n| decls.declare_func(n, empty_sig(), Linkage::Local)).collect();

        // Build `q1`/`q2`/`q3` with TWO calls (one back to `p*`, one to `h1`/`h1`/`h2`)
        // so all three start in the SAME round-0 class and `p3/q3` only split in refinement!
        let make_q = |p_id: FuncId, h_id: FuncId| CompiledFunction {
            code: [0xD503_201Fu32, 0x9400_0000, 0x9400_0000, 0xD65F_03C0].into_iter().flat_map(u32::to_le_bytes).collect(),
            relocs: vec![
                Reloc { offset: 4, kind: RelocKind::Arm64Call26, target: RelocTarget::Func(p_id), addend: 0 },
                Reloc { offset: 8, kind: RelocKind::Arm64Call26, target: RelocTarget::Func(h_id), addend: 0 },
            ],
            align: 4,
            unwind: UnwindInfo::CompactUnwind(0x0200_0000),
            num_insts: 4,
            ..Default::default()
        };

        let funcs = vec![
            (ids[0], call_cf(ids[0], 0)),
            (ids[1], call_cf(ids[1], 0)),
            (ids[2], call_cf(ids[3], 1)),
            (ids[3], make_q(ids[2], ids[8])),
            (ids[4], call_cf(ids[5], 1)),
            (ids[5], make_q(ids[4], ids[8])),
            (ids[6], call_cf(ids[7], 1)),
            (ids[7], make_q(ids[6], ids[9])),
            (ids[8], call_cf(ext1, 2)),
            (ids[9], call_cf(ext2, 2)),
            (ids[10], call_cf(ids[11], 3)),
            (ids[11], call_cf(ids[12], 4)),
            (ids[12], call_cf(ids[10], 5)),
            (ids[13], call_cf(ids[14], 3)),
            (ids[14], call_cf(ids[15], 4)),
            (ids[15], call_cf(ids[13], 5)),
            (ids[16], call_cf(ids[17], 6)),
            (ids[17], call_cf(ids[8], 7)),
            (ids[18], call_cf(ids[19], 6)),
            (ids[19], call_cf(ids[9], 7)),
        ];

        let (fcanon, dcanon) = assert_serial_parallel_parity(&decls, &funcs, &[], &[]);
        assert!(dcanon.is_empty());
        assert_eq!(
            fcanon,
            vec![
                0, 0, // a1, a2 fold
                2, 3, 2, 3, // p1/q1 and p2/q2 fold
                6, 7, // p3/q3 diverge and stay distinct
                8, 9, // h1, h2 diverge (ext1 vs ext2)
                10, 11, 12, 10, 11, 12, // 3-cycles fold
                16, 17, 18, 19, // x/m1 vs y/m2 split across rounds
            ]
        );
    }

    #[test]
    fn parallel_parity_vtable_data_relocation_chains() {
        let mut decls = ModuleDecls::default();
        let ext1 = decls.declare_func("ext1", empty_sig(), Linkage::Import);
        let ext2 = decls.declare_func("ext2", empty_sig(), Linkage::Import);

        let f_a1 = decls.declare_func("f_a1", empty_sig(), Linkage::Local);
        let f_a2 = decls.declare_func("f_a2", empty_sig(), Linkage::Local);
        let f_b1 = decls.declare_func("f_b1", empty_sig(), Linkage::Local);
        let f_b2 = decls.declare_func("f_b2", empty_sig(), Linkage::Local);
        let f_weak = decls.declare_func("f_weak", empty_sig(), Linkage::Weak);
        let use_desc1 = decls.declare_func("use_desc1", empty_sig(), Linkage::Local);
        let use_desc2 = decls.declare_func("use_desc2", empty_sig(), Linkage::Local);
        let use_desc3 = decls.declare_func("use_desc3", empty_sig(), Linkage::Local);
        let use_pub1 = decls.declare_func("use_pub1", empty_sig(), Linkage::Local);
        let use_pub2 = decls.declare_func("use_pub2", empty_sig(), Linkage::Local);

        // Data 0..3: vtables referencing functions.
        let vt_a1 = add_anon_data(
            &mut decls,
            0,
            vec![0; 16],
            vec![
                forge_ir::DataReloc { offset: 0, target: IrSymbol::Func(f_a1), addend: 0, rel32: false },
                forge_ir::DataReloc { offset: 8, target: IrSymbol::Func(f_b1), addend: 0, rel32: false },
            ],
        );
        let vt_a2 = add_anon_data(
            &mut decls,
            1,
            vec![0; 16],
            vec![
                forge_ir::DataReloc { offset: 0, target: IrSymbol::Func(f_a2), addend: 0, rel32: false },
                forge_ir::DataReloc { offset: 8, target: IrSymbol::Func(f_b1), addend: 0, rel32: false },
            ],
        );
        let vt_diff = add_anon_data(
            &mut decls,
            2,
            vec![0; 16],
            vec![
                forge_ir::DataReloc { offset: 0, target: IrSymbol::Func(f_a1), addend: 0, rel32: false },
                forge_ir::DataReloc { offset: 8, target: IrSymbol::Func(f_b2), addend: 0, rel32: false },
            ],
        );
        let _vt_weak = add_anon_data(
            &mut decls,
            3,
            vec![0; 16],
            vec![
                forge_ir::DataReloc { offset: 0, target: IrSymbol::Func(f_weak), addend: 0, rel32: false },
                forge_ir::DataReloc { offset: 8, target: IrSymbol::Func(f_b1), addend: 0, rel32: false },
            ],
        );

        // Data 4..6: nested descriptors referencing vtables.
        let desc1 = add_anon_data(
            &mut decls,
            4,
            vec![0x77; 8],
            vec![forge_ir::DataReloc { offset: 0, target: IrSymbol::Data(vt_a1), addend: 0, rel32: false }],
        );
        let desc2 = add_anon_data(
            &mut decls,
            5,
            vec![0x77; 8],
            vec![forge_ir::DataReloc { offset: 0, target: IrSymbol::Data(vt_a2), addend: 0, rel32: false }],
        );
        let desc3 = add_anon_data(
            &mut decls,
            6,
            vec![0x77; 8],
            vec![forge_ir::DataReloc { offset: 0, target: IrSymbol::Data(vt_diff), addend: 0, rel32: false }],
        );

        // Data 7..10: two isomorphic cyclic anonymous data pairs.
        let cyc_a1 = add_anon_data(&mut decls, 7, vec![0x11; 8], Vec::new());
        let cyc_b1 = add_anon_data(
            &mut decls,
            8,
            vec![0x22; 8],
            vec![forge_ir::DataReloc { offset: 0, target: IrSymbol::Data(cyc_a1), addend: 0, rel32: false }],
        );
        decls.datas[cyc_a1.index()].relocs.push(forge_ir::DataReloc { offset: 0, target: IrSymbol::Data(cyc_b1), addend: 0, rel32: false });
        let cyc_a2 = add_anon_data(&mut decls, 9, vec![0x11; 8], Vec::new());
        let cyc_b2 = add_anon_data(
            &mut decls,
            10,
            vec![0x22; 8],
            vec![forge_ir::DataReloc { offset: 0, target: IrSymbol::Data(cyc_a2), addend: 0, rel32: false }],
        );
        decls.datas[cyc_a2.index()].relocs.push(forge_ir::DataReloc { offset: 0, target: IrSymbol::Data(cyc_b2), addend: 0, rel32: false });

        // Data 11..12: non-anonymous exported data (must NOT fold).
        let pub_d1 = decls.declare_data("exported_const_1", Linkage::Export, DataKind::ReadOnly);
        decls.datas[pub_d1.index()].bytes = vec![0x99; 8];
        let pub_d2 = decls.declare_data("exported_const_2", Linkage::Export, DataKind::ReadOnly);
        decls.datas[pub_d2.index()].bytes = vec![0x99; 8];

        let funcs = vec![
            (f_a1, call_cf(ext1, 0)),
            (f_a2, call_cf(ext1, 0)),
            (f_b1, call_cf(ext1, 1)),
            (f_b2, call_cf(ext2, 1)),
            (f_weak, call_cf(ext1, 0)),
            (use_desc1, data_ref_cf(desc1, 0x01)),
            (use_desc2, data_ref_cf(desc2, 0x01)),
            (use_desc3, data_ref_cf(desc3, 0x01)),
            (use_pub1, data_ref_cf(pub_d1, 0x02)),
            (use_pub2, data_ref_cf(pub_d2, 0x02)),
        ];

        let (fcanon, dcanon) = assert_serial_parallel_parity(&decls, &funcs, &[], &[]);
        assert_eq!(
            fcanon,
            vec![
                0, 0, // f_a1, f_a2 fold
                2, 3, // f_b1, f_b2 split
                4, // f_weak does not fold
                5, 5, 7, // use_desc1/2 fold; use_desc3 splits
                8, 9, // use_pub1/2 split (non-anon targets)
            ]
        );
        assert_eq!(
            dcanon,
            vec![
                0, 0, // vt_a1, vt_a2 fold
                2, // vt_diff splits
                3, // vt_weak splits
                4, 4, 6, // desc1/2 fold; desc3 splits
                7, 8, 7, 8, // cyclic anon data pairs fold
                11, 12, // exported non-anon data never folds
            ]
        );
    }

    #[test]
    fn forced_hash_collision_bucket_stress_test() {
        let mut decls = ModuleDecls::default();
        let ext1 = decls.declare_func("ext1", empty_sig(), Linkage::Import);
        let ext2 = decls.declare_func("ext2", empty_sig(), Linkage::Import);

        let nf = 128usize;
        let mut funcs = Vec::with_capacity(nf);
        let mut tags = Vec::with_capacity(nf);

        // Interleave singletons, multi-member classes, tag variants, Weak
        // functions, empty-code functions, and mutually recursive pairs.
        let mut fids = Vec::with_capacity(nf);
        for k in 0..nf {
            let linkage = if k == 17 || k == 81 { Linkage::Weak } else { Linkage::Local };
            fids.push(decls.declare_func(&format!("cf_{k}"), empty_sig(), linkage));
        }

        for k in 0..nf {
            let (cf, tag) = match k {
                // Two isomorphic mutually recursive pairs (4<->5 and 68<->69).
                4 => (call_cf(fids[5], 1), 0),
                5 => (call_cf(fids[4], 2), 0),
                68 => (call_cf(fids[69], 1), 0),
                69 => (call_cf(fids[68], 2), 0),
                // Empty-code function.
                33 => (CompiledFunction::default(), 0),
                // Multiple distinct equivalence classes with interleaved indices.
                _ if k % 4 == 0 => {
                    let grp = (k / 4) % 6;
                    let target = if grp % 2 == 0 { ext1 } else { ext2 };
                    let tag = if grp == 0 && k >= 64 { 2 } else { 0 };
                    (call_cf(target, grp), tag)
                }
                // Distinct singletons with varying code lengths.
                _ => {
                    let mut code = vec![0x90; (k % 7) + 1];
                    code.extend_from_slice(&(k as u32).to_le_bytes());
                    code.push(0xC3);
                    (CompiledFunction { code, align: 8, unwind: UnwindInfo::CompactUnwind(k as u32), ..Default::default() }, 0)
                }
            };
            funcs.push((fids[k], cf));
            tags.push(tag);
        }

        // 64 data declarations mixing singletons, equivalent vtables, non-anon data,
        // and differing data_tags.
        let nd = 64usize;
        let mut data_tags = Vec::with_capacity(nd);
        for i in 0..nd {
            if i == 11 || i == 43 {
                let id = decls.declare_data(&format!("non_anon_{i}"), Linkage::Export, DataKind::ReadOnly);
                decls.datas[id.index()].bytes = vec![0x55; 8];
                data_tags.push(0);
            } else if i % 4 == 0 {
                let grp = (i / 4) % 4;
                let target_fn = fids[grp * 4];
                add_anon_data(
                    &mut decls,
                    i,
                    vec![grp as u8; 8],
                    vec![forge_ir::DataReloc { offset: 0, target: IrSymbol::Func(target_fn), addend: 0, rel32: false }],
                );
                data_tags.push(if grp == 1 && i >= 32 { 3 } else { 0 });
            } else {
                let mut bytes = vec![0xEE; (i % 5) + 4];
                bytes.extend_from_slice(&(i as u32).to_le_bytes());
                add_anon_data(&mut decls, i, bytes, Vec::new());
                data_tags.push(0);
            }
        }

        let (slot, f_ok, d_ok) = build_inputs(&decls, &funcs);
        let ctx = RelocCtx { slot: &slot, f_ok: &f_ok, d_ok: &d_ok, nf, exact_addresses: false };
        let serial = assert_serial_parallel_parity(&decls, &funcs, &tags, &data_tags);

        // Stress 1: universal single-bucket collision (every item shares the exact same fp).
        let f_fp_all: Vec<AtomicU64> = (0..nf).map(|_| AtomicU64::new(0xDEAD_BEEF_CAFE_BABE)).collect();
        let d_fp_all: Vec<AtomicU64> = (0..nd).map(|_| AtomicU64::new(0x1234_5678_9ABC_DEF0)).collect();
        let mut class_all: Vec<u32> = (0..(nf + nd) as u32).collect();
        assign_bucketed_func_classes(&funcs, ctx, &tags, &f_fp_all, &mut class_all[..nf]);
        assign_bucketed_data_classes(&decls, ctx, &data_tags, &d_fp_all, &mut class_all[nf..]);
        let collided_all = refine_from_initial_classes(&decls, &funcs, ctx, class_all.clone(), usize::MAX, 1)
            .expect("universal collision refine should converge");
        assert_eq!(collided_all, serial, "universal forced hash collision diverged from serial");
        let parallel_all = refine_from_initial_classes(&decls, &funcs, ctx, class_all, 1, 4);
        assert_eq!(parallel_all.as_ref(), Some(&serial), "the parallel rounds diverged from serial");

        // Stress 2: two colliding congruence-respecting buckets (parity of code/byte length).
        let f_fp_two: Vec<AtomicU64> = funcs.iter().map(|(_, cf)| AtomicU64::new((cf.code.len() & 1) as u64)).collect();
        let d_fp_two: Vec<AtomicU64> = decls.datas.iter().map(|d| AtomicU64::new((d.bytes.len() & 1) as u64)).collect();
        let mut class_two: Vec<u32> = (0..(nf + nd) as u32).collect();
        assign_bucketed_func_classes(&funcs, ctx, &tags, &f_fp_two, &mut class_two[..nf]);
        assign_bucketed_data_classes(&decls, ctx, &data_tags, &d_fp_two, &mut class_two[nf..]);
        let collided_two = refine_from_initial_classes(&decls, &funcs, ctx, class_two.clone(), usize::MAX, 1)
            .expect("two-bucket collision refine should converge");
        let parallel_two = refine_from_initial_classes(&decls, &funcs, ctx, class_two, 1, 4);
        assert_eq!(parallel_two.as_ref(), Some(&serial), "the parallel rounds diverged from serial");
        assert_eq!(collided_two, serial, "two-bucket forced hash collision diverged from serial");

        // Spot-check separation of non-equivalent items and folding of equivalent ones.
        let (fcanon, dcanon) = &collided_all;
        assert_ne!(fcanon[1], fcanon[2]);
        assert_eq!(fcanon[68], 4);
        assert_eq!(fcanon[69], 5);
        assert_eq!(fcanon[24], 0);
        assert_eq!(fcanon[72], 72); // grp = 0, tag = 2 -> separated from 0
        assert_eq!(fcanon[96], 72); // grp = 0, tag = 2 -> folds into 72
        assert_eq!(fcanon[17], 17); // Weak
        assert_eq!(fcanon[33], 33); // empty
        assert_eq!(dcanon[16], 0);
        assert_eq!(dcanon[36], 36); // grp = 1, dtag = 3 -> separated from 4
        assert_eq!(dcanon[52], 36); // grp = 1, dtag = 3 -> folds into 36
        assert_eq!(dcanon[11], 11); // non-anon
        assert_eq!(dcanon[43], 43); // non-anon
    }

    /// The names of `funcs` whose code is now a jump, with where it goes.
    fn jumps(d: &ModuleDecls, funcs: &[(FuncId, CompiledFunction)]) -> Vec<(String, String)> {
        funcs
            .iter()
            .filter(|(_, cf)| cf.code == 0x1400_0000u32.to_le_bytes())
            .map(|(id, cf)| {
                let [Reloc { offset: 0, kind: RelocKind::Arm64Call26, target: RelocTarget::Func(to), addend: 0 }] = cf.relocs[..] else { panic!("{:?}", cf.relocs) };
                assert_eq!((cf.align, cf.num_insts, &cf.unwind), (d.func(*id).align.max(4), 1, &UnwindInfo::CompactUnwind(0x0200_0000)));
                (d.func(*id).name.clone(), d.func(to).name.clone())
            })
            .collect()
    }

    const MAC: &str = "arm64-apple-macosx14.0.0";
    const LINUX: &str = "aarch64-unknown-linux-gnu";

    fn share(triple: &str, linkages: &[(&str, &str)], funcs: impl Fn(&ModuleDecls) -> Vec<(FuncId, CompiledFunction)>) -> Vec<(String, String)> {
        let ir: String = linkages.iter().map(|(n, l)| format!("func @{n}() {l} addr_significant {{\nblock0:\n  return\n}}\n")).collect();
        let m = forge_ir::parse::parse_module(&format!("decl @ext() import\ndecl @ext2() import\n{ir}")).unwrap();
        let mut funcs = funcs(&m.decls);
        share_bodies(&Triple::parse(triple).unwrap(), &m.decls, &mut funcs);
        jumps(&m.decls, &funcs)
    }

    fn pairs(want: &[(&str, &str)]) -> Vec<(String, String)> {
        want.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect()
    }

    #[test]
    fn import_zero_cannot_trade_places_with_a_local_call() {
        let ir = r#"
decl @e() import
func @l() local {
block0:
  return
}
func @a() hidden {
block0:
  return
}
func @b() hidden {
block0:
  return
}
data @__forge_alloc.el local rodata align 8 zero 16 reloc 0 @e reloc 8 @l
data @__forge_alloc.le local rodata align 8 zero 16 reloc 0 @l reloc 8 @e
"#;
        let m = forge_ir::parse::parse_module(ir).unwrap();
        let d = &m.decls;
        assert_eq!(d.func_by_name("e"), Some(FuncId(0)));
        let twice = |name, first, last| {
            let (id, mut cf) = calls(d, name, last, 1);
            cf.code[..4].copy_from_slice(&0x9400_0000u32.to_le_bytes());
            cf.relocs.insert(0, calls(d, name, first, 0).1.relocs[0]);
            (id, cf)
        };
        let funcs = vec![calls(d, "l", "e", 2), twice("a", "e", "l"), twice("b", "l", "e")];
        for triple in [MAC, LINUX] {
            let mut shared = funcs.clone();
            share_bodies(&Triple::parse(triple).unwrap(), d, &mut shared);
            assert!(jumps(d, &shared).is_empty(), "{triple}");
        }
        // The same permutation occurs in the two constant tables.
        assert_eq!(fold_identical(d, &funcs, true), (vec![0, 1, 2], vec![0, 1]));
    }

    #[test]
    fn replaceable_callees_keep_their_own_references() {
        for (triple, linkage, group) in [
            (MAC, Linkage::OnceOdrHidden, None),
            (LINUX, Linkage::WeakOdrHidden, Some("group")),
            (LINUX, Linkage::Hidden, Some("group")),
            (LINUX, Linkage::Export, None),
        ] {
            let ir: String = ["body", "other", "x", "y"]
                .iter()
                .map(|n| format!("func @{n}() hidden {{\nblock0:\n  return\n}}\n"))
                .collect();
            let mut m = forge_ir::parse::parse_module(&format!("decl @ext() import\n{ir}")).unwrap();
            let d = &mut m.decls;
            let other = d.func_by_name("other").unwrap();
            d.funcs[other.index()].linkage = linkage;
            d.funcs[other.index()].comdat = group.map(Into::into);
            let mut funcs = vec![calls(d, "other", "ext", 1), calls(d, "body", "ext", 1), calls(d, "x", "body", 3), calls(d, "y", "other", 3)];
            share_bodies(&Triple::parse(triple).unwrap(), d, &mut funcs);
            // The body of `other` can jump to `body`. Its caller must still
            // call `other`, which may resolve to a different definition.
            assert_eq!(jumps(d, &funcs), pairs(&[("other", "body")]), "{triple} {linkage:?}");
            assert_eq!(funcs[3].1.relocs[0].target, RelocTarget::Func(other));
        }
    }

    #[test]
    fn a_trampoline_keeps_the_alignment_of_its_function() {
        let mut m = forge_ir::parse::parse_module("decl @ext() import\nfunc @a() hidden {\nblock0:\n  return\n}\nfunc @b() hidden {\nblock0:\n  return\n}\n").unwrap();
        let d = &mut m.decls;
        for align in [16, 32, 64] {
            let mut funcs = vec![calls(d, "a", "ext", 1), calls(d, "b", "ext", 1)];
            for (id, cf) in &mut funcs {
                d.funcs[id.index()].align = align;
                cf.align = align;
            }
            share_bodies(&Triple::parse(MAC).unwrap(), d, &mut funcs);
            assert_eq!(jumps(d, &funcs), pairs(&[("b", "a")]));
        }
    }

    #[test]
    fn disabling_folding_also_disables_body_sharing() {
        if std::env::var_os("FORGE_NO_ICF").is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "fold::tests::disabling_folding_also_disables_body_sharing"])
                .env("FORGE_NO_ICF", "1")
                .output()
                .unwrap();
            assert!(out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"), "{out:?}");
            return;
        }
        let shared = share(MAC, &[("a", "local"), ("b", "local")], |d| vec![calls(d, "a", "ext", 1), calls(d, "b", "ext", 1)]);
        assert!(shared.is_empty(), "{shared:?}");
    }

    #[test]
    fn functions_with_the_same_code_jump_to_one_body() {
        let linkages = [("a", "local"), ("b", "export"), ("c", "hidden"), ("d", "local"), ("e", "local"), ("s", "local"), ("t", "local"), ("ca", "local"), ("cb", "local")];
        let funcs = |d: &ModuleDecls| {
            vec![
                calls(d, "a", "ext", 1),
                calls(d, "b", "ext", 1),
                calls(d, "c", "ext", 1),
                // Another callee, other code.
                calls(d, "d", "ext2", 1),
                calls(d, "e", "ext", 2),
                // Eight bytes: a jump saves too little.
                calls(d, "s", "ext", 0),
                calls(d, "t", "ext", 0),
                // The same code, once `a` and `b` are.
                calls(d, "ca", "a", 3),
                calls(d, "cb", "b", 3),
            ]
        };
        assert_eq!(share(MAC, &linkages, funcs), pairs(&[("b", "a"), ("c", "a"), ("cb", "ca")]));
        // On ELF a call to the exported symbol can still be preempted.
        assert_eq!(share(LINUX, &linkages, funcs), pairs(&[("b", "a"), ("c", "a")]));
        assert_eq!(share("x86_64-apple-macosx14.0.0", &linkages, funcs), pairs(&[]));
    }

    #[test]
    fn a_direct_call_goes_to_the_shared_body() {
        let m = forge_ir::parse::parse_module(&["a", "b", "x"].map(|n| format!("func @{n}() local addr_significant {{\nblock0:\n  return\n}}\n")).concat()).unwrap();
        let d = &m.decls;
        let mut funcs = vec![calls(d, "a", "x", 1), calls(d, "b", "x", 1), calls(d, "x", "b", 5)];
        share_bodies(&Triple::parse(MAC).unwrap(), d, &mut funcs);
        assert_eq!(funcs[2].1.relocs[0].target, RelocTarget::Func(funcs[0].0));
    }

    #[test]
    fn two_functions_that_take_two_addresses_stay_apart() {
        // `ca` gives out the address of `a`, and `cb` that of `b`.
        let linkages = [("a", "local"), ("b", "local"), ("ca", "local"), ("cb", "local")];
        let shared = share(MAC, &linkages, |d| {
            let mut funcs = vec![calls(d, "a", "ext", 1), calls(d, "b", "ext", 1), calls(d, "ca", "a", 3), calls(d, "cb", "b", 3)];
            for (_, cf) in &mut funcs[2..] {
                cf.relocs[0].kind = RelocKind::Arm64Page21;
            }
            funcs
        });
        assert_eq!(shared, pairs(&[("b", "a")]));
    }

    #[test]
    fn a_shared_body_is_one_nothing_replaces() {
        let two = |d: &ModuleDecls| vec![calls(d, "m", "ext", 1), calls(d, "k", "ext", 1)];
        for (m, k, mac, linux) in [
            // A weak copy jumps to a definition, and never the other way.
            ("once_odr_hidden", "local", Some(("m", "k")), Some(("m", "k"))),
            ("local", "once_odr_hidden", Some(("k", "m")), Some(("k", "m"))),
            // The linker chooses a copy of each name independently.
            ("once_odr_hidden", "once_odr_hidden", None, None),
            ("weak_odr_hidden", "once_odr_hidden", None, None),
            ("weak_odr_hidden", "weak_odr_hidden", None, None),
            ("weak_odr_hidden", "export", Some(("m", "k")), None),
            // The loader may choose another copy, or another definition.
            ("once_odr", "once_odr", None, None),
            ("weak", "local", None, None),
            ("export", "export", Some(("k", "m")), None),
            ("export", "hidden", Some(("k", "m")), Some(("m", "k"))),
        ] {
            for (triple, want) in [(MAC, mac), (LINUX, linux)] {
                let want: Vec<_> = want.into_iter().collect();
                assert_eq!(share(triple, &[("m", m), ("k", k)], two), pairs(&want), "{triple}: {m}, {k}");
            }
        }
    }

    /// Address-significant functions keep their own code, and what refers to
    /// two of them stays apart; the others still fold among themselves.
    #[test]
    fn address_significant_functions_never_fold() {
        let mut ir = String::from("decl @ext() import\n");
        for (name, attr) in [("a", " addr_significant"), ("b", " addr_significant"), ("u", ""), ("v", ""), ("ca", ""), ("cb", ""), ("cu", ""), ("cv", "")] {
            ir += &format!("func @{name}() local{attr} {{\nblock0:\n  return\n}}\n");
        }
        for (k, f) in ["a", "b", "u", "v"].iter().enumerate() {
            ir += &format!("data @__forge_alloc.{k} local rodata align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\" reloc 0 @{f}\n");
        }
        let m = forge_ir::parse::parse_module(&ir).unwrap();
        let d = &m.decls;
        let funcs = vec![
            calls(d, "a", "ext", 0),
            calls(d, "b", "ext", 0),
            calls(d, "u", "ext", 0),
            calls(d, "v", "ext", 0),
            calls(d, "ca", "a", 1),
            calls(d, "cb", "b", 1),
            calls(d, "cu", "u", 1),
            calls(d, "cv", "v", 1),
        ];
        let want = (vec![0, 1, 2, 2, 4, 5, 6, 6], vec![0, 1, 2, 2]);
        assert_eq!(fold_identical(d, &funcs, true), want);
        assert_eq!(fold_identical(d, &funcs, false).0, (0..8).collect::<Vec<u32>>());
        // The fallback for long chains of references agrees.
        let slot: Vec<u32> = (0..d.funcs.len()).map(|i| funcs.iter().position(|f| f.0.index() == i).map_or(u32::MAX, |k| k as u32)).collect();
        let f_ok: Vec<bool> = funcs.iter().map(|(id, _)| !d.func(*id).addr_significant).collect();
        assert_eq!(fixed_point(d, &funcs, &slot, &f_ok, &[true; 4], &[], &[]), want);
    }
    /// With `keep_functions` no function folds, while identical constants
    /// still do. Constants that name different functions stay apart, since
    /// those functions keep their own addresses.
    #[test]
    fn keep_functions_folds_only_constants() {
        let ir = r#"
func @a() local {
block0:
  return
}
func @b() local {
block0:
  return
}
data @__forge_alloc.s1 local rodata align 1 = "same"
data @__forge_alloc.s2 local rodata align 1 = "same"
data @__forge_alloc.va local rodata align 8 zero 8 reloc 0 @a
data @__forge_alloc.vb local rodata align 8 zero 8 reloc 0 @b
"#;
        let m = forge_ir::parse::parse_module(ir).unwrap();
        let d = &m.decls;
        let funcs = vec![calls(d, "a", "a", 0), calls(d, "b", "b", 0)];
        assert_eq!(fold_identical_tagged(d, &funcs, true, false, &[], &[]), (vec![0, 0], vec![0, 0, 2, 2]));
        assert_eq!(fold_identical_tagged(d, &funcs, true, true, &[], &[]), (vec![0, 1], vec![0, 0, 2, 3]));
        assert_eq!(fold_identical_tagged(d, &funcs, false, false, &[], &[]), (vec![0, 1], vec![0, 1, 2, 3]));
    }
}
