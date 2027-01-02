//! Keep the path hashes of the definitions in the last build, so that `impls`
//! can recognize them again. rustc chooses the actual
//! numbers in metadata; `map` records them by path hash. Most follow the order
//! of the sources. A dependent is only reused while they need as many bytes, so
//! the first 127, which need one, go to definitions that stand for nothing.
//!
//! Locations refer to source files by number as well. rustc gives those out
//! as it first meets a file while it encodes metadata, so one more module
//! would shift all later ones. The files of known modules come first here,
//! in the order they had ([`modules`]).

use rustc_ast::attr::data_structures::CfgEntry;
use rustc_attr_ir::StrippedCfgItem;
use rustc_data_structures::fx::FxIndexMap;
use rustc_hir::def::DefKind;
use rustc_hir::def_id::{CRATE_DEF_ID, LOCAL_CRATE, LocalDefId, LocalDefIdSet};
use rustc_hir::definitions::{DefPathData, PerParentDisambiguatorState};
use rustc_middle::query::LocalCrate;
use rustc_middle::ty::TyCtxt;
use rustc_middle::util::Providers;
use rustc_span::def_id::{CRATE_MOD_ID, LocalModId};
use rustc_span::{BytePos, FileName, Ident, RemapPathScopeComponents, Span, Symbol};
use std::hash::{BuildHasher, RandomState};
use std::ops::Range;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

pub(super) const PATH: &str = "__FORGE_RELINK_NUMBERS";
const HEADER: &[u8; 8] = b"forgenm4";

static DEFAULT: OnceLock<Providers> = OnceLock::new();
/// The definitions which stand for nothing.
static RESERVED: OnceLock<Range<u32>> = OnceLock::new();
static ACTIVE: Mutex<Option<(u64, Vec<Span>)>> = Mutex::new(None);

/// This session's lineage, if it has one.
pub(super) fn active() -> Option<u64> {
    ACTIVE.lock().unwrap().take().map(|(lineage, _)| lineage)
}

pub(crate) fn provide(providers: &mut Providers) {
    if std::env::var_os(PATH).is_none() || DEFAULT.set(*providers).is_err() {
        return;
    }
    providers.queries.analysis = |tcx, key| {
        (DEFAULT.get().unwrap().queries.analysis)(tcx, key);
        crate::unit_report::relinking(|| save(tcx));
    };
    providers.queries.resolver_for_lowering_raw = |tcx, key| {
        if wanted(tcx).is_some() {
            reserve(tcx);
        }
        let found = (DEFAULT.get().unwrap().queries.resolver_for_lowering_raw)(tcx, key);
        if let Some(path) = wanted(tcx) {
            let seen = read(&path, tcx.stable_crate_id(LOCAL_CRATE).as_u64())
                .map(|known| known.hashes.into_iter().collect())
                .unwrap_or_default();
            crate::unit_report::relinking(|| {
                super::impls::rename(tcx, &found.0.borrow(), &found.1.borrow(), &seen)
            });
        }
        found
    };
    // The first locations rustc encodes are items which `cfg` removed.
    // They are only for hints about a missing name. So add one in each file,
    // with a name nobody can ask for.
    providers.queries.stripped_cfg_items = |tcx, key: LocalCrate| {
        let items = (DEFAULT.get().unwrap().queries.stripped_cfg_items)(tcx, key);
        let Some((_, files)) = &*ACTIVE.lock().unwrap() else {
            return items;
        };
        let markers = files.iter().map(|&span| StrippedCfgItem {
            parent_scope: CRATE_DEF_ID.to_def_id(),
            ident: Ident::new(Symbol::intern("source file"), span),
            cfg: (CfgEntry::Bool(false, span), span),
        });
        let items: Vec<_> = markers.chain(items.iter().cloned()).collect();
        tcx.arena.alloc_from_iter(items)
    };
    // Metadata holds nothing but the name of one of these.
    providers.queries.def_kind = |tcx, key: LocalDefId| {
        let number = key.local_def_index.as_u32();
        if RESERVED.get().is_some_and(|ids| ids.contains(&number)) {
            return DefKind::GlobalAsm;
        }
        (DEFAULT.get().unwrap().queries.def_kind)(tcx, key)
    };
}

fn reserve(tcx: TyCtxt<'_>) {
    let mut table = tcx.untracked().definitions.write();
    let first = table.num_definitions() as u32;
    let mut names = PerParentDisambiguatorState::new(CRATE_DEF_ID);
    let name = DefPathData::TypeNs(Symbol::intern("reserved by forge"));
    for _ in first..128 {
        table.create_def(CRATE_DEF_ID, name, &mut names);
    }
    let _ = RESERVED.set(first..table.num_definitions() as u32);
}

struct Known {
    lineage: u64,
    hashes: Vec<u64>,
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
        .checked_mul(8)?;
    let (entries, files) = rest.split_at_checked(size)?;
    Some(Known {
        lineage: u64::from_le_bytes(*lineage),
        hashes: entries
            .as_chunks::<8>()
            .0
            .iter()
            .copied()
            .map(u64::from_le_bytes)
            .collect(),
        files: files
            .split_inclusive(|&b| b == 0)
            .map(|name| name.strip_suffix(&[0]).map(<[u8]>::to_vec))
            .collect::<Option<_>>()?,
    })
}

fn save(tcx: TyCtxt<'_>) -> Option<()> {
    let path = wanted(tcx)?;
    let krate = tcx.stable_crate_id(LOCAL_CRATE).as_u64();
    // `tcx.definitions` would wait for the analysis this is a part of.
    let real = tcx.untracked().definitions.get()?;
    let hashes: Vec<u64> = real
        .enumerated_keys_and_path_hashes()
        .map(|(_, _, hash)| hash.local_hash().as_u64())
        .collect();
    let known = read(&path, krate).unwrap_or_else(|| Known {
        lineage: RandomState::new().hash_one((std::process::id(), std::time::SystemTime::now())),
        hashes: Vec::new(),
        files: Vec::new(),
    });
    let files = modules(tcx, known.files);
    let mut rest = Vec::with_capacity(8 * (hashes.len() + 3));
    rest.extend(krate.to_le_bytes());
    rest.extend(known.lineage.to_le_bytes());
    rest.extend((hashes.len() as u64).to_le_bytes());
    for hash in hashes {
        rest.extend(hash.to_le_bytes());
    }
    for name in files.keys() {
        rest.extend(name);
        rest.push(0);
    }
    let digest = blake3::hash(&rest);
    let bytes = [HEADER, &digest.as_bytes()[..16], &rest].concat();
    super::create(&path, &bytes).ok()?;
    *ACTIVE.lock().unwrap() = Some((known.lineage, files.into_values().collect()));
    Some(())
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

fn wanted(tcx: TyCtxt<'_>) -> Option<PathBuf> {
    let path = std::env::var_os(PATH).map(PathBuf::from)?;
    (tcx.sess.opts.incremental.is_none()
        && tcx.crate_types() == [crate::CrateType::Rlib]
        && tcx.sess.dcx().has_errors_or_delayed_bugs().is_none())
    .then_some(path)
}
