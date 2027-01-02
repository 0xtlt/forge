//! Keep the numbers that metadata gives to a crate's definitions.
//!
//! A crate compiled against this one stores its items as raw numbers, and
//! rustc numbers definitions anew in every session: adding one function
//! shifts most of them, so no dependent could be kept. Here, a definition
//! seen in an earlier build keeps its number, a new one is numbered after
//! all known ones, and a removed one leaves its number unused.
//!
//! rustc sorts definitions by the number of their parents and then by path
//! hash when it encodes metadata (`LocalDefsRemapping::new`). For the time
//! of that sort, [`begin`] replaces the definition table by one in which
//! they are all children of the root, with names whose hashes grow from one
//! build's new definitions to the next's ([`Search`]). [`end`] restores the
//! real table, to which it adds the unused numbers.
//!
//! Locations refer to source files by number as well. rustc gives those out
//! as it first meets a file while it encodes metadata, so one more module
//! would shift all later ones. The files of known modules come first here,
//! in the order they had ([`modules`]).

use rustc_ast::attr::data_structures::CfgEntry;
use rustc_attr_ir::StrippedCfgItem;
use rustc_data_structures::fx::FxIndexMap;
use rustc_data_structures::sorted_map::SortedMap;
use rustc_data_structures::sync::{FreezeLock, par_for_each_in};
use rustc_data_structures::unhash::UnhashMap;
use rustc_hashes::Hash64;
use rustc_hir::def::DefKind;
use rustc_hir::def_id::{CRATE_DEF_ID, CrateNum, LOCAL_CRATE, LocalDefId, LocalDefIdSet};
use rustc_hir::definitions::{
    DefPathData, DefPathToIndexMap, Definitions, PerParentDisambiguatorState,
};
use rustc_middle::query::LocalCrate;
use rustc_middle::ty::TyCtxt;
use rustc_middle::util::Providers;
use rustc_span::def_id::{CRATE_MOD_ID, LocalModId};
use rustc_span::hygiene::{HygieneRemapper, LocalExpnIdRemapper, SyntaxContextRemapper};
use rustc_span::{BytePos, FileName, Ident, RemapPathScopeComponents, Span, Symbol};
use std::fmt::Write;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

/// The numbers of an earlier build, if any, and where to write this one's.
pub(super) const PATH: &str = "__FORGE_RELINK_NUMBERS";
const HEADER: &[u8; 8] = b"forgenm3";
/// Above this many names to try, every definition is numbered afresh. So it
/// is once most numbers are unused, as those take space in metadata.
const MAX_TRIES: u64 = 4_000_000;

static DEFAULT: OnceLock<Providers> = OnceLock::new();
static SAVED: Mutex<Option<Saved>> = Mutex::new(None);
/// Definitions from this number on are unused numbers.
static UNUSED: AtomicU32 = AtomicU32::new(u32::MAX);
static ACTIVE: Mutex<Option<Numbers>> = Mutex::new(None);

/// The numbers in this session's metadata, if they are stable.
pub(super) fn active() -> Option<Numbers> {
    ACTIVE.lock().unwrap().take()
}

/// Whether the definition table was left replaced. Nothing that follows can
/// be trusted then.
pub(crate) fn unfinished() -> bool {
    SAVED.lock().unwrap().is_some()
}

struct Saved {
    real: Definitions,
    unused: Vec<u64>,
    numbers: Numbers,
}

/// What metadata was written with.
pub(super) struct Numbers {
    /// Numbers of one lineage never get another meaning.
    pub(super) lineage: u64,
    /// Path hashes in the order of their numbers; `None` for an unused one.
    pub(super) hashes: Vec<Option<u64>>,
    /// The starts of the files to number first.
    files: Vec<Span>,
}

/// One definition that has a number: its path hash, the generation of
/// definitions it came with, and which of its names belongs there.
#[derive(Clone, Copy)]
struct Entry {
    hash: u64,
    generation: u32,
    name: u32,
}

/// The hashes which sort the definitions of a generation, counted from 1:
/// above those of all earlier ones, and with room for any number of later
/// ones above them.
fn hashes_of(generation: u32) -> Range<u64> {
    let start = |n: u64| u64::MAX - u64::MAX / n;
    start(generation.into())..start(u64::from(generation) + 1)
}

/// How many names have to be tried for a hash in there, on average.
fn tries(generation: u32) -> u64 {
    u64::from(generation) * (u64::from(generation) + 1)
}

/// Finds a name for a child of the root whose path hash lies in the range of
/// a generation.
struct Search {
    root: Hash64,
    name: String,
}

impl Search {
    fn name(&mut self, entry: &Entry) -> &str {
        self.name.clear();
        let _ = write!(self.name, "{:016x}.{:x}", entry.hash, entry.name);
        &self.name
    }

    fn hash(&mut self, entry: &Entry) -> u64 {
        let root = self.root;
        let data = DefPathData::TypeNs(rustc_span::sym::dummy);
        super::impls::path_hash(root, data, Some(self.name(entry)), 0)
    }

    fn entry(&mut self, hash: u64, generation: u32) -> Option<Entry> {
        let range = hashes_of(generation);
        (0..=u32::MAX)
            .map(|name| Entry {
                hash,
                generation,
                name,
            })
            .find(|entry| range.contains(&self.hash(entry)))
    }
}

pub(crate) fn provide(providers: &mut Providers) {
    if std::env::var_os(PATH).is_none() || DEFAULT.set(*providers).is_err() {
        return;
    }
    providers.queries.analysis = |tcx, key| {
        (DEFAULT.get().unwrap().queries.analysis)(tcx, key);
        crate::unit_report::relinking(|| begin(tcx));
    };
    providers.queries.resolver_for_lowering_raw = |tcx, key| {
        let found = (DEFAULT.get().unwrap().queries.resolver_for_lowering_raw)(tcx, key);
        if let Some(path) = wanted(tcx) {
            let seen = read(&path, tcx.stable_crate_id(LOCAL_CRATE).as_u64())
                .map(|known| known.entries.iter().map(|e| e.hash).collect())
                .unwrap_or_default();
            crate::unit_report::relinking(|| {
                super::impls::rename(tcx, &found.0.borrow(), &found.1.borrow(), &seen)
            });
        }
        found
    };
    // rustc asks for the first of these right after the sort, and for none
    // of them before it.
    providers.extern_queries.crate_host_hash = |tcx, key: CrateNum| {
        end(tcx);
        (DEFAULT.get().unwrap().extern_queries.crate_host_hash)(tcx, key)
    };
    // Nor does it encode a location before these items, which `cfg` removed:
    // they are only for hints about a missing name. So add one in each file,
    // with a name nobody can ask for.
    providers.queries.stripped_cfg_items = |tcx, key: LocalCrate| {
        end(tcx);
        let items = (DEFAULT.get().unwrap().queries.stripped_cfg_items)(tcx, key);
        let Some(numbers) = &*ACTIVE.lock().unwrap() else {
            return items;
        };
        let markers = numbers.files.iter().map(|&span| StrippedCfgItem {
            parent_scope: CRATE_DEF_ID.to_def_id(),
            ident: Ident::new(Symbol::intern("source file"), span),
            cfg: (CfgEntry::Bool(false, span), span),
        });
        let items: Vec<_> = markers.chain(items.iter().cloned()).collect();
        tcx.arena.alloc_from_iter(items)
    };
    providers.queries.def_kind = |tcx, key: LocalDefId| {
        if key.local_def_index.as_u32() >= UNUSED.load(Ordering::Relaxed) {
            return DefKind::GlobalAsm;
        }
        (DEFAULT.get().unwrap().queries.def_kind)(tcx, key)
    };
}

/// What an earlier build numbered.
#[derive(Default)]
struct Known {
    lineage: u64,
    /// In the order of their numbers.
    entries: Vec<Entry>,
    files: Vec<Vec<u8>>,
}

fn read(path: &std::path::Path, krate: u64) -> Option<Known> {
    let bytes = std::fs::read(path).ok()?;
    let (digest, rest) = bytes.strip_prefix(HEADER)?.split_first_chunk::<16>()?;
    if blake3::hash(rest).as_bytes()[..16] != *digest {
        return None;
    }
    let (lineage, rest) = rest
        .strip_prefix(&krate.to_le_bytes())?
        .split_first_chunk::<8>()?;
    let (count, rest) = rest.split_first_chunk::<8>()?;
    let size = usize::try_from(u64::from_le_bytes(*count))
        .ok()?
        .checked_mul(16)?;
    let (entries, files) = rest.split_at_checked(size)?;
    let entry = |e: &[u8; 16]| Entry {
        hash: u64::from_le_bytes(e[..8].try_into().unwrap()),
        generation: u32::from_le_bytes(e[8..12].try_into().unwrap()),
        name: u32::from_le_bytes(e[12..].try_into().unwrap()),
    };
    Some(Known {
        lineage: u64::from_le_bytes(*lineage),
        entries: entries.as_chunks::<16>().0.iter().map(entry).collect(),
        files: files
            .split_inclusive(|&b| b == 0)
            .map(|name| name.strip_suffix(&[0]).map(<[u8]>::to_vec))
            .collect::<Option<_>>()?,
    })
}

fn write(path: &std::path::Path, krate: u64, known: &Known) -> Option<()> {
    let mut rest = Vec::with_capacity(16 * (known.entries.len() + 2));
    rest.extend(krate.to_le_bytes());
    rest.extend(known.lineage.to_le_bytes());
    rest.extend((known.entries.len() as u64).to_le_bytes());
    for entry in &known.entries {
        rest.extend(entry.hash.to_le_bytes());
        rest.extend(entry.generation.to_le_bytes());
        rest.extend(entry.name.to_le_bytes());
    }
    for name in &known.files {
        rest.extend(name);
        rest.push(0);
    }
    let digest = blake3::hash(&rest);
    let bytes = [HEADER, &digest.as_bytes()[..16], &rest].concat();
    super::create(path, &bytes).ok()
}

/// The files with this crate's modules by name, and their starts: known ones
/// where they were, and a new one in the place of each that is gone. The same
/// modules again give the same order. A file that is only included, for which
/// there can be any reason, has no place here.
fn modules(tcx: TyCtxt<'_>, known: Vec<Vec<u8>>) -> FxIndexMap<Vec<u8>, Span> {
    let map = tcx.sess.source_map();
    let mut files = FxIndexMap::default();
    let mut add = |module: LocalModId| {
        let span = tcx.hir_get_module(module).0.spans.inner_span;
        let file = map.lookup_source_file(span.lo());
        if let FileName::Real(name) = &file.name
            && !file.is_imported()
        {
            let name = name.path(RemapPathScopeComponents::DEBUGINFO);
            // A location at the very start of the first file is none.
            let end = file.start_pos + BytePos(file.normalized_source_len.0.min(1));
            files.insert(
                name.as_os_str().as_encoded_bytes().to_owned(),
                Span::with_root_ctxt(file.start_pos, end),
            );
        }
    };
    add(CRATE_MOD_ID);
    tcx.hir_for_each_module(add);

    let places: FxIndexMap<Vec<u8>, ()> = known.into_iter().map(|name| (name, ())).collect();
    let (old, new): (Vec<_>, Vec<_>) = files
        .into_iter()
        .partition(|(name, _)| places.contains_key(name));
    let mut slots: Vec<Option<(Vec<u8>, Span)>> = vec![None; places.len()];
    for (name, span) in old {
        let place = places.get_index_of(&name).unwrap();
        slots[place] = Some((name, span));
    }
    let mut new = new.into_iter();
    for slot in &mut slots {
        *slot = slot.take().or_else(|| new.next());
    }
    let mut at = 0;
    while at < slots.len() {
        if slots[at].is_some() {
            at += 1;
        } else {
            slots.swap_remove(at);
        }
    }
    slots.into_iter().flatten().chain(new).collect()
}

/// Never the same twice: the same items numbered afresh could diverge.
fn new_lineage() -> u64 {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&std::process::id().to_le_bytes());
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
    hasher.update(&now.unwrap_or_default().as_nanos().to_le_bytes());
    hasher.update(&(std::ptr::from_ref(&hasher).addr() as u64).to_le_bytes());
    u64::from_le_bytes(hasher.finalize().as_bytes()[..8].try_into().unwrap())
}

/// Whether the metadata has the MIR of an item to evaluate and to compile:
/// `should_encode_mir` in `rustc_metadata`.
pub(super) fn encoded_mir(
    tcx: TyCtxt<'_>,
    reachable: &LocalDefIdSet,
    id: LocalDefId,
) -> (bool, bool) {
    if tcx.is_trivial_const(id) {
        return (false, false);
    }
    match tcx.def_kind(id) {
        DefKind::Ctor(..) | DefKind::AnonConst | DefKind::AssocConst | DefKind::Const => {
            (true, false)
        }
        DefKind::Closure if tcx.is_coroutine(id.to_def_id()) => (false, true),
        DefKind::SyntheticCoroutineBody => (false, true),
        DefKind::AssocFn | DefKind::Fn | DefKind::Closure => {
            let optimized = tcx.sess.opts.unstable_opts.always_encode_mir
                || (reachable.contains(&id)
                    && (tcx.generics_of(id).requires_monomorphization(tcx)
                        || tcx.cross_crate_inlinable(id)));
            let optimized = optimized
                && !matches!(
                    tcx.constness(id),
                    rustc_hir::Constness::Const { always: true }
                );
            (tcx.is_const_fn(id.to_def_id()), optimized)
        }
        _ => (false, false),
    }
}

/// Everything `encode_metadata` asks for before the sort, so that nothing
/// is computed while the definition table is replaced.
fn prefetch(tcx: TyCtxt<'_>) {
    if !tcx.sess.opts.jobs.frontend.is_parallel() {
        // These include what `locations` adds, which needs the table.
        let _ = tcx.exported_non_generic_symbols(LOCAL_CRATE);
        return;
    }
    if tcx.sess.opts.output_types.should_codegen() {
        let reachable = tcx.reachable_set(());
        par_for_each_in(tcx.mir_keys(()).as_slice(), |&id| {
            let (constant, optimized) = encoded_mir(tcx, reachable, id);
            if constant {
                tcx.ensure_done().mir_for_ctfe(id);
            }
            if optimized {
                tcx.ensure_done().optimized_mir(id);
            }
            if constant || optimized {
                tcx.ensure_done().promoted_mir(id);
            }
        });
    }
    let _ = tcx.exported_non_generic_symbols(LOCAL_CRATE);
    let _ = tcx.exported_generic_symbols(LOCAL_CRATE);
}

/// The entries of all definitions but the root, in this session's order.
/// `None` if that would take too long.
fn assign(
    search: &mut Search,
    hashes: &[u64],
    parents: &[u32],
    known: &[Entry],
) -> Option<Vec<Entry>> {
    let last = known.iter().map(|e| e.generation).max().unwrap_or(0);
    let known: UnhashMap<u64, Entry> = known.iter().map(|e| (e.hash, *e)).collect();
    let mut entries: Vec<Entry> = Vec::with_capacity(hashes.len());
    let mut left = MAX_TRIES.max(100 * hashes.len() as u64);
    for (hash, &parent) in hashes.iter().zip(parents).skip(1) {
        if let Some(entry) = known.get(hash) {
            entries.push(*entry);
            continue;
        }
        // A parent always precedes its children, here and in metadata.
        let above = (parent as usize)
            .checked_sub(1)
            .map_or(0, |parent| entries[parent].generation);
        let generation = last.max(above) + 1;
        left = left.checked_sub(tries(generation))?;
        entries.push(search.entry(*hash, generation)?);
    }
    Some(entries)
}

/// Where the numbers of this crate are, if it is to have stable ones.
fn wanted(tcx: TyCtxt<'_>) -> Option<PathBuf> {
    let path = std::env::var_os(PATH).map(PathBuf::from)?;
    (tcx.sess.opts.incremental.is_none()
        && tcx.crate_types() == [crate::CrateType::Rlib]
        && tcx.sess.dcx().has_errors_or_delayed_bugs().is_none())
    .then_some(path)
}

fn begin(tcx: TyCtxt<'_>) {
    let Some(path) = wanted(tcx) else {
        return;
    };
    if !tcx.untracked().definitions.is_frozen() {
        return;
    }
    prefetch(tcx);

    // `tcx.definitions` would wait for the analysis this is a part of.
    let real = tcx.untracked().definitions.freeze();
    let krate = tcx.stable_crate_id(LOCAL_CRATE);
    let hashes: Vec<u64> = real
        .enumerated_keys_and_path_hashes()
        .map(|(_, _, h)| h.local_hash().as_u64())
        .collect();
    let parents: Vec<u32> = real
        .enumerated_keys_and_path_hashes()
        .map(|(_, key, _)| key.parent.map_or(0, |p| p.as_u32()))
        .collect();
    let current: UnhashMap<u64, ()> = hashes.iter().map(|&h| (h, ())).collect();
    let removed = |e: &&Entry| !current.contains_key(&e.hash);
    let mut search = Search {
        root: Hash64::new(hashes[0]),
        name: String::new(),
    };
    let fresh = || Known {
        lineage: new_lineage(),
        ..Known::default()
    };
    let mut known = read(&path, krate.as_u64())
        .filter(|known| known.entries.iter().filter(removed).count() <= hashes.len())
        .unwrap_or_else(fresh);
    let mut entries = match assign(&mut search, &hashes, &parents, &known.entries) {
        Some(entries) => entries,
        None => {
            known = fresh();
            let Some(entries) = assign(&mut search, &hashes, &parents, &[]) else {
                return;
            };
            entries
        }
    };
    let unused: Vec<Entry> = known.entries.iter().filter(removed).copied().collect();
    entries.extend(&unused);

    let mut view = Definitions::new(krate);
    // Number everything after the root by the sort, not by creation order.
    // This also sets two process-wide marks, which must stay as they are.
    let contexts = SyntaxContextRemapper::with(|mut r| r.first_non_det_index_mut().take());
    let expansions = LocalExpnIdRemapper::with(|mut r| r.first_non_det_index_mut().take());
    view.commit_end_of_determinism();
    SyntaxContextRemapper::with(|mut r| *r.first_non_det_index_mut() = contexts);
    LocalExpnIdRemapper::with(|mut r| *r.first_non_det_index_mut() = expansions);
    index(&mut view).after_parallel_alloc = None;
    let mut names = PerParentDisambiguatorState::new(CRATE_DEF_ID);
    for entry in &entries {
        let name = DefPathData::TypeNs(Symbol::intern(search.name(entry)));
        view.create_def(CRATE_DEF_ID, name, &mut names);
    }
    let mut order: Vec<(u64, usize)> = view
        .enumerated_keys_and_path_hashes()
        .skip(1)
        .map(|(id, _, hash)| (hash.local_hash().as_u64(), id.as_usize()))
        .collect();
    order.sort_unstable();
    let sorted: Vec<Entry> = order.iter().map(|&(_, id)| entries[id - 1]).collect();
    // Whatever went wrong, no number may get another meaning.
    if !known
        .entries
        .iter()
        .map(|e| e.hash)
        .eq(sorted.iter().map(|e| e.hash).take(known.entries.len()))
    {
        return;
    }
    let (names, files) = modules(tcx, known.files).into_iter().unzip();
    known.files = names;
    known.entries = sorted;
    let numbers = Numbers {
        lineage: known.lineage,
        hashes: [Some(hashes[0])]
            .into_iter()
            .chain(order.iter().map(|&(_, id)| hashes.get(id).copied()))
            .collect(),
        files,
    };
    if write(&path, krate.as_u64(), &known).is_none() {
        return;
    }

    // SAFETY: analysis is over and metadata is encoded by this thread alone,
    // without computing anything before `end`.
    let real = unsafe { replace(&tcx.untracked().definitions, view) };
    *SAVED.lock().unwrap() = Some(Saved {
        real,
        unused: unused.iter().map(|e| e.hash).collect(),
        numbers,
    });
}

/// Restore the real table. Unused numbers become definitions of a kind for
/// which metadata holds nothing but the name.
fn end(tcx: TyCtxt<'_>) {
    let Some(Saved {
        mut real,
        unused,
        numbers,
    }) = SAVED.lock().unwrap().take()
    else {
        return;
    };
    UNUSED.store(real.num_definitions() as u32, Ordering::Relaxed);
    let mut names = PerParentDisambiguatorState::new(CRATE_DEF_ID);
    index(&mut real).after_parallel_alloc = None;
    for hash in unused {
        real.create_def(
            CRATE_DEF_ID,
            DefPathData::TypeNs(Symbol::intern(&format!("{hash:016x}"))),
            &mut names,
        );
    }
    // rustc writes the first map as it is, with the numbers of this session,
    // and translates only the second.
    let mut ids: Vec<(Hash64, LocalDefId)> = real
        .enumerated_keys_and_path_hashes()
        .map(|(id, _, hash)| {
            (
                hash.local_hash(),
                LocalDefId {
                    local_def_index: id,
                },
            )
        })
        .collect();
    ids.sort_unstable_by_key(|(hash, _)| *hash);
    *index(&mut real) = DefPathToIndexMap {
        before_parallel_alloc: Default::default(),
        after_parallel_alloc: Some(SortedMap::from_presorted_elements(ids)),
    };
    // SAFETY: see `begin`.
    unsafe { replace(&tcx.untracked().definitions, real) };
    *ACTIVE.lock().unwrap() = Some(numbers);
}

/// Where in an `Outer` this part of it is, not behind a pointer in it.
fn offset<Outer, Part>(outer: &Outer, part: &Part) -> usize {
    let at = std::ptr::from_ref(part).addr();
    let at = at.checked_sub(std::ptr::from_ref(outer).addr());
    at.filter(|at| at + size_of::<Part>() <= size_of::<Outer>())
        .expect("forge: rustc keeps its definitions in another way")
}

// rustc has no way to do what the next two do, or to have metadata sorted in
// another order. So this module is only built for the one compiler whose
// source they were checked against (`rustc-commit`).

/// The map from path hashes to numbers, which `Definitions` only lends out.
fn index(definitions: &mut Definitions) -> &mut DefPathToIndexMap {
    let at = offset(definitions, definitions.def_path_hash_to_def_index_map());
    // SAFETY: the map is a field of `definitions`, borrowed exclusively.
    unsafe {
        &mut *std::ptr::from_mut(definitions)
            .byte_add(at)
            .cast::<DefPathToIndexMap>()
    }
}

/// # Safety
/// No other thread may use the table, and no reference into it may be used
/// again.
unsafe fn replace(table: &FreezeLock<Definitions>, with: Definitions) -> Definitions {
    let at = offset::<_, Definitions>(table, &table.read());
    // Through the `UnsafeCell` of the lock, which `read` only lends out.
    let table = std::ptr::from_ref(table).cast_mut();
    unsafe { std::ptr::replace(table.byte_add(at).cast::<Definitions>(), with) }
}
