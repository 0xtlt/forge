//! Identical code folding, shared by the Mach-O, ELF, AMD64 COFF and
//! WebAssembly writers.

use forge_codegen::{Arch, BinaryFormat, CompiledFunction, Reloc, RelocKind, RelocTarget, Triple, UnwindInfo};
use forge_ir::{DataId, DataKind, FuncId, Linkage, ModuleDecls, Symbol as IrSymbol};
use rustc_hash::{FxHashMap, FxHasher};
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::hash::{BuildHasher, Hash, Hasher};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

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
    (&'a [u8], Vec<forge_codegen::Reloc>, &'a UnwindInfo, LsdaKey<'a>, u32, u32, (&'a [forge_codegen::JumpTable], &'a [forge_codegen::Constant]));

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
/// when their bytes, alignment and relocations are. Relocation targets are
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
    fold_identical_tagged(decls, funcs, enabled, false, &[])
}

/// [`fold_identical`] where functions also fold only when their `tags`
/// are equal (the WebAssembly function type, which the code does not
/// encode). An empty `tags` tags every function 0. With `keep_functions`,
/// only constants fold (see [`crate::ObjectOptions::keep_functions`]).
pub(crate) fn fold_identical_tagged(
    decls: &ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
    enabled: bool,
    keep_functions: bool,
    tags: &[u32],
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
    let tag = |k: usize| tags.get(k).copied().unwrap_or(0);
    refine(decls, funcs, &slot, &f_ok, &d_ok, &tag, false).unwrap_or_else(|| fixed_point(decls, funcs, &slot, &f_ok, &d_ok, &tag))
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
    let Some((class, _)) = refine(decls, funcs, &slot, &shared, &vec![false; decls.datas.len()], &|_| 0, true) else { return };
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

/// Folding by partition refinement: the functions (and constants) that
/// are the same but for what their relocations name start in one class,
/// and a class is split while two of its members name, at the same
/// place, targets of different classes. What is left in a class when
/// nothing splits is the same code once every class is one symbol,
/// whatever cycles the references make. `None` when that takes more
/// rounds than a chain of references in real code is long. With
/// `exact_addresses`, only what a function calls is compared by class, and
/// not a function whose address it takes.
fn refine(
    decls: &ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
    slot: &[u32],
    f_ok: &[bool],
    d_ok: &[bool],
    tag: &(dyn Fn(usize) -> u32 + Sync),
    exact_addresses: bool,
) -> Option<(Vec<u32>, Vec<u32>)> {
    const MAX_ROUNDS: usize = 64;
    let (nf, nd) = (funcs.len(), decls.datas.len());
    // Classes are named by their first member: functions then constants.
    let mut class: Vec<u32> = (0..(nf + nd) as u32).collect();
    // Start with one class per kind of foldable target. Keep the same
    // relocation key in every round, including exact targets such as an
    // import with ID zero. A class number is never a symbol identity.
    #[derive(PartialEq, Eq, Hash)]
    enum Target {
        Exact(RelocTarget),
        FunctionClass(u32),
        DataClass(u32),
    }
    let target = |t, direct, classes: Option<&[u32]>| {
        let class_of = |n: usize| classes.map_or(0, |c| c[n]);
        match t {
            RelocTarget::Func(f) if (!exact_addresses || direct) && f_ok.get(slot[f.index()] as usize) == Some(&true) => {
                Target::FunctionClass(class_of(slot[f.index()] as usize))
            }
            RelocTarget::Data(d) if !exact_addresses && d_ok[d.index()] => Target::DataClass(class_of(nf + d.index())),
            _ => Target::Exact(t),
        }
    };
    let code_reloc = |r: &Reloc, classes: Option<&[u32]>| {
        (r.offset, r.kind, r.addend, target(r.target, r.kind == RelocKind::Arm64Call26, classes))
    };
    let data_reloc = |r: &forge_ir::DataReloc, classes: Option<&[u32]>| {
        let t = match r.target {
            IrSymbol::Func(f) => RelocTarget::Func(f),
            IrSymbol::Data(d) => RelocTarget::Data(d),
        };
        (r.offset, r.rel32, r.addend, target(t, false, classes))
    };
    let func_init_key = |k: usize| {
        let cf = &funcs[k].1;
        let relocs = RelocList(cf.relocs.iter().map(|r| code_reloc(r, None)));
        // (An LSDA's type table names its types: `lsda_relocs`.)
        let lsda = (&cf.lsda[..], &cf.lsda_relocs[..], cf.personality);
        (&cf.code[..], relocs, &cf.unwind, lsda, cf.align, tag(k), (&cf.jump_tables[..], &cf.constants[..]))
    };
    let data_init_key = |i: usize| {
        let d = &decls.datas[i];
        let relocs = RelocList(d.relocs.iter().map(|r| data_reloc(r, None)));
        (&d.bytes[..], relocs, d.align)
    };

    // Initial function partition: parallelize per-function hashing and sharded
    // equality grouping when large; shard assignment depends solely on the
    // deterministic hash and each shard preserves ascending `k` order.
    type HashChunk = (Vec<(u32, u64)>, [u32; ICF_SHARDS]);
    let f_threads = crate::parallel_limit(nf, crate::PAR_THRESHOLD);
    if f_threads > 1 {
        let num_chunks = nf.div_ceil(ICF_CHUNK);
        let chunk_hashes: Vec<Mutex<HashChunk>> =
            (0..num_chunks).map(|_| Mutex::new((Vec::new(), [0u32; ICF_SHARDS]))).collect();
        let next_chunk = AtomicUsize::new(0);
        forge_ir::threads::run(f_threads.min(num_chunks), || {
            loop {
                let ci = next_chunk.fetch_add(1, Ordering::Relaxed);
                if ci >= num_chunks {
                    break;
                }
                let start = ci * ICF_CHUNK;
                let end = (start + ICF_CHUNK).min(nf);
                let mut local = Vec::with_capacity(end - start);
                let mut counts = [0u32; ICF_SHARDS];
                for (offset, &ok) in f_ok[start..end].iter().enumerate() {
                    if !ok {
                        continue;
                    }
                    let k = start + offset;
                    let h = fx_hash(&func_init_key(k));
                    counts[(h as usize) & (ICF_SHARDS - 1)] += 1;
                    local.push((k as u32, h));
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
            for (k, h) in local {
                shards[(h as usize) & (ICF_SHARDS - 1)].push((k, h));
            }
        }
        let shard_reps: Vec<Mutex<Vec<(u32, u32)>>> = (0..ICF_SHARDS).map(|_| Mutex::new(Vec::new())).collect();
        let next_shard = AtomicUsize::new(0);
        forge_ir::threads::run(f_threads.min(ICF_SHARDS), || {
            loop {
                let s = next_shard.fetch_add(1, Ordering::Relaxed);
                if s >= ICF_SHARDS {
                    break;
                }
                let items = &shards[s];
                if items.len() < 2 {
                    continue;
                }
                let mut seen: HashMap<HashedKey<_>, u32, IdentityBuildHasher> =
                    HashMap::with_capacity_and_hasher(items.len(), IdentityBuildHasher);
                let mut reps = Vec::new();
                for &(k, hash) in items {
                    let key = HashedKey { hash, key: func_init_key(k as usize) };
                    let rep = *seen.entry(key).or_insert(k);
                    if rep != k {
                        reps.push((k, rep));
                    }
                }
                if !reps.is_empty() {
                    *shard_reps[s].lock().unwrap() = reps;
                }
            }
        });
        for slot_m in shard_reps {
            for (k, rep) in slot_m.into_inner().unwrap() {
                class[k as usize] = rep;
            }
        }
    } else {
        let mut seen = FxHashMap::with_capacity_and_hasher(nf, Default::default());
        for k in 0..nf {
            if !f_ok[k] {
                continue;
            }
            class[k] = *seen.entry(func_init_key(k)).or_insert(k as u32);
        }
    }

    // Initial data partition (anonymous constants).
    let d_threads = crate::parallel_limit(nd, crate::PAR_THRESHOLD);
    if d_threads > 1 {
        let num_chunks = nd.div_ceil(ICF_CHUNK);
        let chunk_hashes: Vec<Mutex<HashChunk>> =
            (0..num_chunks).map(|_| Mutex::new((Vec::new(), [0u32; ICF_SHARDS]))).collect();
        let next_chunk = AtomicUsize::new(0);
        forge_ir::threads::run(d_threads.min(num_chunks), || {
            loop {
                let ci = next_chunk.fetch_add(1, Ordering::Relaxed);
                if ci >= num_chunks {
                    break;
                }
                let start = ci * ICF_CHUNK;
                let end = (start + ICF_CHUNK).min(nd);
                let mut local = Vec::with_capacity(end - start);
                let mut counts = [0u32; ICF_SHARDS];
                for (offset, &ok) in d_ok[start..end].iter().enumerate() {
                    if !ok {
                        continue;
                    }
                    let i = start + offset;
                    let h = fx_hash(&data_init_key(i));
                    counts[(h as usize) & (ICF_SHARDS - 1)] += 1;
                    local.push((i as u32, h));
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
            for (i, h) in local {
                shards[(h as usize) & (ICF_SHARDS - 1)].push((i, h));
            }
        }
        let shard_reps: Vec<Mutex<Vec<(u32, u32)>>> = (0..ICF_SHARDS).map(|_| Mutex::new(Vec::new())).collect();
        let next_shard = AtomicUsize::new(0);
        forge_ir::threads::run(d_threads.min(ICF_SHARDS), || {
            loop {
                let s = next_shard.fetch_add(1, Ordering::Relaxed);
                if s >= ICF_SHARDS {
                    break;
                }
                let items = &shards[s];
                if items.len() < 2 {
                    continue;
                }
                let mut seen: HashMap<HashedKey<_>, u32, IdentityBuildHasher> =
                    HashMap::with_capacity_and_hasher(items.len(), IdentityBuildHasher);
                let mut reps = Vec::new();
                for &(i, hash) in items {
                    let key = HashedKey { hash, key: data_init_key(i as usize) };
                    let id = (nf + i as usize) as u32;
                    let rep = *seen.entry(key).or_insert(id);
                    if rep != id {
                        reps.push((id, rep));
                    }
                }
                if !reps.is_empty() {
                    *shard_reps[s].lock().unwrap() = reps;
                }
            }
        });
        for slot_m in shard_reps {
            for (id, rep) in slot_m.into_inner().unwrap() {
                class[id as usize] = rep;
            }
        }
    } else {
        let mut seen = FxHashMap::with_capacity_and_hasher(nd, Default::default());
        for i in 0..nd {
            if !d_ok[i] {
                continue;
            }
            class[nf + i] = *seen.entry(data_init_key(i)).or_insert((nf + i) as u32);
        }
    }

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
        let r_threads = crate::parallel_limit(nc, crate::PAR_THRESHOLD);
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
                            let relocs = RelocList(funcs[n].1.relocs.iter().map(|r| code_reloc(r, Some(class_ref))));
                            fx_hash(&(class_ref[n], relocs))
                        } else {
                            let relocs = RelocList(decls.datas[n - nf].relocs.iter().map(|r| data_reloc(r, Some(class_ref))));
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
                            let relocs = RelocList(funcs[n].1.relocs.iter().map(|r| code_reloc(r, Some(class_ref))));
                            *code.entry(HashedKey { hash, key: (class_ref[n], relocs) }).or_insert(n as u32)
                        } else {
                            let relocs = RelocList(decls.datas[n - nf].relocs.iter().map(|r| data_reloc(r, Some(class_ref))));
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
                    let relocs = RelocList(funcs[n].1.relocs.iter().map(|r| code_reloc(r, Some(&class))));
                    *code.entry((class[n], relocs)).or_insert(n as u32)
                } else {
                    let relocs = RelocList(decls.datas[n - nf].relocs.iter().map(|r| data_reloc(r, Some(&class))));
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
    tag: &dyn Fn(usize) -> u32,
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
                match seen.entry((&cf.code[..], relocs, &cf.unwind, lsda, cf.align, tag(k), (&cf.jump_tables[..], &cf.constants[..]))) {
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
                match seen.entry((&d.bytes[..], relocs, d.align)) {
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
pub(crate) fn content_keys(decls: &ModuleDecls, dcanon: &[u32]) -> Vec<Option<u128>> {
    use std::hash::Hasher;
    #[derive(Clone, Copy)]
    enum State {
        New,
        Busy,
        Done(Option<u128>),
    }
    fn key(decls: &ModuleDecls, dcanon: &[u32], state: &mut [State], meta: &mut Vec<u8>, i: usize, depth: u32) -> Option<u128> {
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
            // costs more than hashing a few bytes).
            meta.extend_from_slice(&d.align.to_le_bytes());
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
                            let k = key(decls, dcanon, state, meta, t, depth + 1)?;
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
                        hdr[0..4].copy_from_slice(&d.align.to_le_bytes());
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
        .map(|i| if dcanon[i] == i as u32 { key(decls, dcanon, &mut state, &mut meta, i, 0) } else { None })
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
        let (fcanon, _) = fixed_point(d, &funcs, &slot, &vec![true; funcs.len()], &[], &|_| 0);
        assert_eq!(fcanon, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 6]);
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
        assert_eq!(fixed_point(d, &funcs, &slot, &f_ok, &[true; 4], &|_| 0), want);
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
        assert_eq!(fold_identical_tagged(d, &funcs, true, false, &[]), (vec![0, 0], vec![0, 0, 2, 2]));
        assert_eq!(fold_identical_tagged(d, &funcs, true, true, &[]), (vec![0, 1], vec![0, 0, 2, 3]));
        assert_eq!(fold_identical_tagged(d, &funcs, false, false, &[]), (vec![0, 1], vec![0, 1, 2, 3]));
    }
}
