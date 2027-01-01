//! Pinned to rustc_metadata/src/rmeta/{mod,encoder,table}. The encoder
//! writes MIR *before* definition spans. Keep the prefix up to MIR intact;
//! thereafter a changed LEB128 width can relocate every shorthand and table.
//! Drive the query hash from the actual nonempty slots, not a second
//! implementation of rustc's reachability and should_encode_* decisions.

use super::positions::{self, Positions};
use rustc_data_structures::fingerprint::Fingerprint;
use rustc_data_structures::fx::FxHashMap;
use rustc_data_structures::stable_hash::{StableHash, StableHasher};
use rustc_hir::def::{DefKind, Res};
use rustc_hir::def_id::{LOCAL_CRATE, LocalDefId, LocalDefIdSet, LocalModId};
use rustc_middle::ty::TyCtxt;
use rustc_session::config::OutputType;
use rustc_span::hygiene::{HygieneRemapper, LocalExpnIdRemapper};
use rustc_span::{ExpnId, LocalExpnId};

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let start = self.pos;
        self.pos = start.checked_add(n)?;
        self.data.get(start..self.pos)
    }

    fn number(&mut self) -> Option<usize> {
        let mut n = 0;
        for shift in (0..usize::BITS - 6).step_by(7) {
            let byte = self.take(1)?[0];
            n |= usize::from(byte & 127) << shift;
            if byte < 128 {
                return Some(n);
            }
        }
        None
    }

    fn string(&mut self) -> Option<&'a [u8]> {
        let n = self.number()?;
        let value = self.take(n)?;
        (self.take(1)? == [0xc1]).then_some(value)
    }

    fn symbol(&mut self) -> Option<()> {
        match self.take(1)?[0] {
            0 => self.string().map(drop),
            1 | 2 => self.number().map(drop),
            _ => None,
        }
    }

    fn array(&mut self, last: &mut usize, root: usize) -> Option<usize> {
        let n = self.number()?;
        if n != 0 {
            let distance = self.number()?;
            *last = if *last == 0 {
                root.checked_sub(distance)?
            } else {
                last.checked_add(distance)?
            };
        }
        Some(n)
    }

    fn table(&mut self, last: &mut usize) -> Option<Table<'a>> {
        let tag = self.number()?;
        let width = tag >> 1;
        let len = self.number()?;
        *last = last.checked_add(self.number()?)?;
        if len > self.data.len() || width > 16 {
            return None;
        }
        let mut r = Reader {
            data: self.data,
            pos: *last,
        };
        let mut count = len;
        let index = if tag & 1 != 0 {
            let blocks = r.take(12 * len.div_ceil(64))?;
            count = 0;
            for block in blocks.as_chunks::<12>().0 {
                if little(&block[8..])? != count {
                    return None;
                }
                count += little(&block[..8])?.count_ones() as usize;
            }
            blocks
        } else {
            &[]
        };
        let values = r.take(count.checked_mul(width)?)?;
        Some(Table {
            len,
            width,
            index,
            values,
        })
    }
}

struct Table<'a> {
    len: usize,
    width: usize,
    index: &'a [u8],
    values: &'a [u8],
}

impl Table<'_> {
    fn slots(&self, mut visit: impl FnMut(usize, &[u8]) -> Option<()>) -> Option<()> {
        let mut values = self.values;
        for i in 0..self.len {
            if !self.index.is_empty()
                && self.index[12 * (i / 64) + i % 64 / 8] & (1 << (i % 8)) == 0
            {
                continue;
            }
            let (value, rest) = values.split_at_checked(self.width)?;
            values = rest;
            if value.iter().any(|&b| b != 0) {
                visit(i, value)?;
            }
        }
        values.is_empty().then_some(())
    }
}

fn little(bytes: &[u8]) -> Option<usize> {
    let mut buf = [0; size_of::<usize>()];
    buf.get_mut(..bytes.len())?.copy_from_slice(bytes);
    Some(usize::from_le_bytes(buf))
}

fn field(h: &mut blake3::Hasher, bytes: &[u8]) {
    h.update(&(bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

// Exactly the values passed to table_writer in EncodeContext::encode_mir.
// StableHash follows AllocId to GlobalAlloc, including memory, initialization
// mask and provenance. CfgCache is neither serialized nor hashed.
fn mir_values(tcx: TyCtxt<'_>, slots: &[(usize, LocalDefId)]) -> Option<[u8; 16]> {
    tcx.with_stable_hashing_context(|mut hcx| {
        let mut cx = Positions::new(&mut hcx, tcx.sess.source_map());
        let mut h = StableHasher::new();
        for &(table, id) in slots {
            (table, id).stable_hash(&mut cx, &mut h);
            macro_rules! hash {
                ($expr:expr) => {
                    ($expr).stable_hash(&mut cx, &mut h)
                };
            }
            match table {
                42 => hash!(tcx.optimized_mir(id)),
                43 => hash!(tcx.mir_for_ctfe(id)),
                44 => hash!(tcx.trivial_const(id)?),
                45 => hash!(tcx.closure_saved_names_of_captured_variables(id)),
                46 => hash!(tcx.mir_coroutine_witnesses(id)?),
                47 => hash!(tcx.promoted_mir(id)),
                48 => hash!(tcx.thir_abstract_const(id).ok()??),
                52 => hash!(tcx.mir_const_qualif(id)),
                53 => hash!(rustc_metadata::rendered_const(
                    tcx,
                    tcx.hir_maybe_body_owned_by(id)?,
                    id
                )),
                _ => return None,
            }
        }
        cx.finish(h)
    })
}

// encode_hygiene interleaves SyntaxContextKey, ExpnData and ExpnHash
// records. Keys contain only IDs and transparency. ExpnHash is derived
// from ExpnData, including parent-relative offsets. Use it to find the
// original expansion, not as evidence that two expansions differ.
fn hygiene(
    tcx: TyCtxt<'_>,
    data: &[u8],
    tables: &[Table<'_>; 3],
    end: usize,
    out: &mut blake3::Hasher,
) -> Option<usize> {
    let mut entries = vec![(end, 3, 0)];
    for (kind, table) in tables.iter().enumerate() {
        out.update(&table.len.to_le_bytes());
        table.slots(|i, value| {
            entries.push((little(value)?, kind, i));
            Some(())
        })?;
    }
    entries.sort_unstable();
    let mut by_hash = FxHashMap::default();
    let count = LocalExpnIdRemapper::with(|r| r.len());
    for id in (0..count).map(LocalExpnId::from_usize) {
        let hash = id.to_expn_id().expn_hash();
        if hash.is_root() && id.as_u32() != 0 {
            continue; // Expansion ID reserved but never filled.
        }
        let key = (hash.stable_crate_id().as_u64(), hash.local_hash().as_u64());
        if by_hash.insert(key, id).is_some() {
            return None;
        }
    }
    let mut ids = FxHashMap::default();
    tables[2].slots(|i, value| {
        let at = little(value)?;
        let hash = Fingerprint::from_le_bytes(data.get(at..at + 16)?.try_into().ok()?);
        let (a, b) = hash.split();
        ids.insert(i, *by_hash.get(&(a.as_u64(), b.as_u64()))?);
        Some(())
    })?;
    let digest = tcx.with_stable_hashing_context(|mut hcx| {
        let mut cx = Positions::new(&mut hcx, tcx.sess.source_map());
        let mut h = StableHasher::new();
        for pair in entries.windows(2) {
            let (start, kind, index) = pair[0];
            let bytes = data.get(start..pair[1].0)?;
            if bytes.is_empty() {
                return None;
            }
            (kind, index).stable_hash(&mut cx, &mut h);
            match kind {
                0 => bytes.stable_hash(&mut cx, &mut h),
                1 => {
                    let id = ids.remove(&index)?;
                    let mut expn = id.expn_data();
                    // Avoid hashing the parent's derived ExpnHash. Keep
                    // its actual edge in the same graph as all span marks.
                    (id.as_u32(), positions::expansion(expn.parent)).stable_hash(&mut cx, &mut h);
                    expn.parent = ExpnId::root();
                    expn.stable_hash(&mut cx, &mut h);
                }
                2 if bytes.len() == 16 => {}
                _ => return None,
            }
        }
        cx.finish(h)
    })?;
    out.update(&digest);
    ids.is_empty().then_some(entries[0].0)
}

// Header and dependencies, exported MIR, definitions, exported symbols,
// hygiene and file names, source guard, fresh dependencies. Order also
// identifies a miss.
pub(super) fn interface(tcx: TyCtxt<'_>) -> Option<[[u8; 32]; 7]> {
    if tcx.sess.opts.unstable_opts.incremental_ignore_spans {
        return None;
    }
    let path = tcx.output_filenames(()).path(OutputType::Metadata);
    let data = &std::fs::read(path.as_path()).ok()?[..];
    let mut r = Reader { data, pos: 40 };
    if data.get(..8)? != b"rust\0\0\0\x0c"
        || r.string()? != b"rustc 1.102.0-nightly (8eb778d04 2026-11-12)"
    {
        return None;
    }
    let root = little(data.get(8..16)?)?;
    r.pos = root;
    if r.number()? != 0 {
        return None;
    }
    r.string()?;
    match r.number()? {
        0 => {
            r.string()?;
        }
        1 | 2 => {
            r.number()?;
        }
        _ => return None,
    }
    if r.take(2)? != [0, 0] {
        return None;
    }
    r.take(8)?;
    if r.number()? == 1 {
        r.take(1)?;
    }
    r.take(6)?;
    let mut header = blake3::Hasher::new();
    field(&mut header, data.get(root..r.pos)?);
    let mut last = 0;
    let mut stripped = None;
    let mut indexes = [0; 3];
    let mut deps = None;
    for i in 0..16 {
        let n = r.array(&mut last, root)?;
        header.update(&n.to_le_bytes());
        if n != 0 {
            if i >= 13 {
                indexes[i - 13] = last;
            } else {
                header.update(&last.to_le_bytes());
            }
        }
        if i == 1 && n != 0 {
            deps = Some((last, n));
        } else if i == 7 && n != 0 {
            stripped = Some(last);
        } else if (8..=12).contains(&i) && n != 0 {
            // Only discount stripped-cfg positions if the def-key table
            // immediately follows them. Native libraries etc. stay raw.
            stripped = None;
        }
    }
    let allocs = r.array(&mut last, root)?;
    let alloc_index = last;
    if r.number()? != 0 {
        return None;
    } // proc macros
    let tables = (0..82)
        .map(|_| r.table(&mut last))
        .collect::<Option<Vec<_>>>()?;
    // Def keys are emitted immediately after foreign modules. From here
    // onward make references relative to the first key: a diagnostic span
    // in stripped_cfg_items can grow by a byte at a LEB128 boundary.
    let mut keys = usize::MAX;
    tables[67].slots(|_, value| {
        keys = keys.min(little(value)?);
        Some(())
    })?;
    for offset in indexes.into_iter().filter(|i| *i != 0) {
        header.update(&offset.checked_sub(keys)?.to_le_bytes());
    }
    let by_hash: FxHashMap<_, _> = tcx
        .iter_local_def_id()
        .map(|id| {
            (
                tcx.def_path_hash(id.to_def_id()).local_hash().as_u64() as usize,
                id,
            )
        })
        .collect();
    let mut ids = Vec::new();
    tables[4].slots(|idx, value| {
        if idx != ids.len() {
            return None;
        }
        ids.push(*by_hash.get(&little(value)?)?);
        Some(())
    })?;
    if ids.len() != tables[4].len {
        return None;
    }
    let mut mir = usize::MAX;
    let mut defs = usize::MAX;
    let mut encoded = LocalDefIdSet::default();
    let mut mir_slots = Vec::new();
    let mut definitions = blake3::Hasher::new();
    let mut hasher = StableHasher::new();
    let mut success = None;
    tcx.with_stable_hashing_context(|mut hcx| {
        hcx.while_hashing_spans(false, |hcx| {
            if stripped.is_some() {
                tcx.stripped_cfg_items(LOCAL_CRATE).stable_hash(hcx, &mut hasher);
            }
            success = tables.iter().enumerate().try_for_each(|(table, t)| {
                definitions.update(&t.len.to_le_bytes());
                t.slots(|index, value| {
                    let id = *ids.get(index)?;
                    let did = id.to_def_id();
                    let variant = || tcx.expect_variant_res(Res::Def(tcx.def_kind(id), did));
                    definitions.update(&index.to_le_bytes());
                    macro_rules! hash {
                        ($expr:expr) => { ($expr).stable_hash(hcx, &mut hasher) };
                    }
                    match table {
                        // Non-lazy fields including flags, visibility kinds,
                        // def-path hashes, impl parents and coroutine IDs.
                        1..=4 | 15..=20 | 25 | 49 | 56 | 57 | 60 => { field(&mut definitions, value); return Some(()); }
                        // Impl information and def keys precede MIR.
                        39 | 51 | 67 => {
                            definitions.update(&little(value)?.checked_sub(keys)?.to_le_bytes());
                            return Some(());
                        }
                        // Offsets depend on encoded span widths, not just
                        // values. Compare the slots and their values instead.
                        42..=48 | 52 | 53 => {
                            mir = mir.min(little(value)?);
                            if matches!(table, 42 | 43) { encoded.insert(id); }
                            mir_slots.push((table, id));
                            return Some(());
                        }
                        0 => hash!(tcx.intrinsic(did)),
                        5 => hash!(tcx.explicit_item_bounds(did)),
                        6 => hash!(tcx.explicit_item_self_bounds(did)),
                        7 => hash!(tcx.inferred_outlives_of(did)),
                        8 => hash!(tcx.explicit_super_clauses_of(did)),
                        9 => hash!(tcx.explicit_implied_clauses_of(did)),
                        10 => hash!(tcx.explicit_implied_const_bounds(did)),
                        11 => hash!(tcx.crate_inherent_impls(()).0.inherent_impls.get(&id)?),
                        12 => hash!(tcx.associated_item(did).opt_name()),
                        13 | 23 => hash!(tcx.module_children_local(id)),
                        14 => hash!(tcx.resolutions(()).ambig_module_children.get(&id)),
                        21 => hash!(tcx.opt_rpitit_info(did)),
                        22 => hash!(tcx.hir_attrs(tcx.local_def_id_to_hir_id(id))),
                        24 => match tcx.def_kind(id) {
                            DefKind::Trait | DefKind::Impl { .. } => hash!(tcx.associated_item_def_ids(did)),
                            _ => hash!(variant().fields),
                        },
                        26 => hash!(tcx.local_visibility(id)),
                        27 => positions::context(tcx.def_span(id).ctxt(), hcx, &mut hasher),
                        28 => positions::context(tcx.def_ident_span(did)?.ctxt(), hcx, &mut hasher),
                        29 => hash!(tcx.lookup_stability(did)),
                        30 => hash!(tcx.lookup_const_stability(did)),
                        31 => hash!(tcx.lookup_default_body_stability(did)),
                        32 => hash!(tcx.lookup_deprecation(did)),
                        33 => hash!(tcx.explicit_clauses_of(did)),
                        34 => hash!(tcx.generics_of(did)),
                        35 => hash!(tcx.type_of(did)),
                        36 => hash!(tcx.variances_of(did)),
                        37 if matches!(tcx.def_kind(id), DefKind::Variant | DefKind::Struct) =>
                            hash!(tcx.fn_sig(variant().ctor?.1)),
                        37 => hash!(tcx.fn_sig(did)),
                        38 => hash!(tcx.codegen_fn_attrs(did)),
                        40 => hash!(tcx.const_param_default(did)),
                        41 => hash!(tcx.object_lifetime_default(did)),
                        50 => hash!(tcx.const_conditions(did)),
                        54 => hash!(tcx.rendered_precise_capturing_args(did)),
                        55 => hash!(tcx.fn_arg_idents(did)),
                        58 => hash!(tcx.adt_destructor(id)),
                        59 => hash!(tcx.adt_async_destructor(id)),
                        61 => hash!(tcx.eval_static_initializer(did).ok()?),
                        62 => hash!(tcx.trait_def(did)),
                        63 => hash!(positions::expansion(tcx.expn_that_defined(did))),
                        64 => {
                            let rustc_hir::Node::Field(f) = tcx.hir_node_by_def_id(id) else { return None };
                            hash!(f.default?.def_id);
                        }
                        65 => hash!(tcx.params_in_repr(did)),
                        66 => hash!(tcx.adt_def(did).repr()),
                        68 => hash!(variant()),
                        69 => hash!(tcx.associated_item(did).container),
                        70 => {
                            let (_, mac, _) = tcx.hir_expect_item(id).expect_macro();
                            let mut valid = None;
                            hcx.while_hashing_spans(true, |hcx| {
                                let mut cx = Positions::new(hcx, tcx.sess.source_map());
                                // A private macros 2.0 item is reachable
                                // through the hygiene of a public one.
                                cx.exported_tokens = tcx.local_visibility(id).is_public() || !mac.macro_rules;
                                let mut h = StableHasher::new();
                                mac.stable_hash(&mut cx, &mut h);
                                valid = cx.finish(h);
                            });
                            definitions.update(&valid?);
                        }
                        71 => hash!(tcx.deduced_param_attrs(did)),
                        72 => hash!(tcx.collect_return_position_impl_trait_in_trait_tys(did).ok()?),
                        73 => hash!(tcx.resolutions(()).doc_link_resolutions.get(&LocalModId::new_unchecked(id))?),
                        74 => hash!(tcx.resolutions(()).doc_link_traits_in_scope.get(&LocalModId::new_unchecked(id))?),
                        75 => hash!(tcx.assumed_wf_types_for_rpitit(did)),
                        76 => hash!(tcx.opaque_ty_origin(did)),
                        77 => hash!(tcx.anon_const_kind(did)),
                        78 => hash!(tcx.const_of_item(did)),
                        79 => hash!(tcx.associated_types_for_impl_traits_in_trait_or_impl(did)),
                        80 => hash!(tcx.args_known_to_outlive_alias_params(did)),
                        81 => {
                            let rustc_hir::Node::Field(f) = tcx.hir_node_by_def_id(id) else { return None };
                            hash!(f.mut_restriction);
                        }
                        _ => return None,
                    }
                    let at = if matches!(table, 5..=11 | 13 | 14 | 22..=24 | 36 | 54 | 55 | 71 | 74 | 75) {
                        let mut pair = [0u8; 16];
                        for (i, &b) in value.iter().enumerate() { pair[i / 2 + 8 * (i % 2)] = b; }
                        let count = little(&pair[8..])?;
                        definitions.update(&count.to_le_bytes());
                        if count == 0 { return Some(()); }
                        little(&pair[..8])?
                    } else { little(value)? };
                    defs = defs.min(at);
                    Some(())
                })
            });
        });
    });
    success?;
    let hash: Fingerprint = hasher.finish();
    definitions.update(&hash.to_le_bytes());
    let mir = mir.min(defs);
    // Verification compiles against fresh dependencies. Keep what that
    // changes, their hashes and the positions of their items, out of the
    // other parts.
    let mut fresh = blake3::Hasher::new();
    let mut from = 40;
    if let Some((pos, count)) = deps {
        let mut r = Reader { data, pos };
        for _ in 0..count {
            r.symbol()?;
            field(&mut header, data.get(from..r.pos)?);
            fresh.update(r.take(16)?);
            from = r.pos;
            match r.number()? {
                0 => {}
                1 => {
                    r.take(16)?;
                }
                _ => return None,
            }
            r.take(2)?;
        }
    }
    field(&mut header, data.get(from..stripped.unwrap_or(keys))?);
    // rustc encodes the root module's children twice and only refers to the
    // second copy. Without MIR the first one, with the positions of glob
    // re-exports, ends up in this range. The tables cover its definitions.
    let keys_and_impls = if mir_slots.is_empty() {
        &mut fresh
    } else {
        &mut header
    };
    field(keys_and_impls, data.get(keys..mir)?);
    let mut bodies = blake3::Hasher::new();
    field(&mut bodies, &mir_values(tcx, &mir_slots)?);
    // Keep the allocation graph as an extra guard against alias changes:
    // stable hashing dereferences allocation IDs rather than hashing identity.
    if allocs != 0 {
        let mut offsets = Reader {
            data,
            pos: alloc_index,
        };
        for _ in 0..allocs {
            let pos = offsets.number()?;
            bodies.update(&alloc_index.checked_sub(pos)?.to_le_bytes());
        }
        let first = Reader {
            data,
            pos: alloc_index,
        }
        .number()?;
        field(&mut bodies, data.get(first..alloc_index)?);
    }
    let mut exports = StableHasher::new();
    tcx.with_stable_hashing_context(|mut hcx| {
        tcx.exported_non_generic_symbols(LOCAL_CRATE)
            .stable_hash(&mut hcx, &mut exports);
        tcx.exported_generic_symbols(LOCAL_CRATE)
            .stable_hash(&mut hcx, &mut exports);
    });
    let exports: Fingerprint = exports.finish();
    let mut auxiliary = blake3::Hasher::new();
    let mut first = None;
    for i in 0..5 {
        let count = r.array(&mut last, root)?;
        auxiliary.update(&count.to_le_bytes());
        if count != 0 {
            let pos = *first.get_or_insert(last);
            if i >= 3 {
                field(&mut auxiliary, data.get(pos..last)?);
                first = None;
            }
        }
    }
    let contexts = r.table(&mut last)?;
    let end_hygiene = last;
    let tables = [contexts, r.table(&mut last)?, r.table(&mut last)?];
    let start = hygiene(tcx, data, &tables, end_hygiene, &mut auxiliary)?;
    if let Some(first) = first {
        field(&mut auxiliary, data.get(first..start)?);
    }
    let map = last.checked_add(r.number()?)?;
    last = map;
    let files = r.table(&mut last)?;
    // Incremental rustc can reuse an old metadata work product after a
    // column hash collision. Never certify its old line tables with this
    // session's locations. Compare within a compile, not across edits.
    let mut sources = FxHashMap::default();
    for source in tcx.sess.source_map().files().iter() {
        if !source.is_imported()
            && let rustc_span::FileName::Real(name) = &source.name
        {
            let path = name.path(rustc_span::RemapPathScopeComponents::DEBUGINFO);
            let key = path.as_os_str().as_encoded_bytes().to_owned();
            if sources.insert(key, source.src_hash).is_some() {
                return None;
            }
        }
    }
    let mut end = usize::MAX;
    files.slots(|idx, value| {
        let at = little(value)?;
        end = end.min(at);
        let mut file = Reader { data, pos: at };
        if file.take(2)? != [0, 0] {
            return None;
        }
        let expected = sources.remove(file.string()?)?;
        file.string()?;
        file.string()?;
        file.take(1)?;
        auxiliary.update(&idx.to_le_bytes());
        field(&mut auxiliary, data.get(at..file.pos)?);
        if file.number()? != expected.kind as usize
            || file.number()? != 32
            || !file.take(32)?.starts_with(expected.hash_bytes())
        {
            return None;
        }
        Some(())
    })?;
    field(&mut auxiliary, data.get(map..end)?);
    field(
        &mut auxiliary,
        data.get(last + files.index.len() + files.values.len()..root)?,
    );
    field(&mut auxiliary, data.get(r.pos..)?);
    Some([
        *header.finalize().as_bytes(),
        *bodies.finalize().as_bytes(),
        *definitions.finalize().as_bytes(),
        *blake3::hash(&exports.to_le_bytes()).as_bytes(),
        *auxiliary.finalize().as_bytes(),
        super::source_guard(tcx, &encoded)?,
        *fresh.finalize().as_bytes(),
    ])
}
