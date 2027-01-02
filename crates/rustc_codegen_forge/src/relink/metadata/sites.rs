//! Find every number of a foreign item or macro call in a fresh rmeta. Use
//! rustc's encoders on the same values, at the positions given by its tables.
//! Walk in file order: types and predicates can refer back to their first
//! encoding. Check the bytes as we go. Spans and symbols have their own
//! shorthands but no such numbers, so just read those.

use super::{Reader, Table, little};
use rustc_attr_ir::{Attribute, AttributeKind, EncodeCrossCrate};
use rustc_data_structures::fx::FxHashMap;
use rustc_hir::def::{DefKind, Res};
use rustc_hir::def_id::{
    CRATE_DEF_ID, CrateNum, DefId, DefIndex, DefPathHash, LOCAL_CRATE, LocalDefId,
};
use rustc_middle::mir::interpret::{AllocId, specialized_encode_alloc_id};
use rustc_middle::ty::codec::TyEncoder;
use rustc_middle::ty::fast_reject::{TreatParams, simplify_type};
use rustc_middle::ty::{PredicateKind, Ty, TyCtxt};
use rustc_serialize::{Encodable, Encoder, leb128};
use rustc_span::hygiene::{ExpnIndex, HygieneRemapper, LocalExpnId, LocalExpnIdRemapper};
use rustc_span::{ByteSymbol, ExpnId, Span, SpanEncoder, Symbol, SyntaxContext};

/// The crate, the hash by which its map knows the item or macro call, where
/// its number is, and the number.
pub(in crate::relink) type Site = (CrateNum, u64, usize, u32);

struct Trace<'a, 'tcx> {
    tcx: TyCtxt<'tcx>,
    r: Reader<'a>,
    numbers: Vec<u32>,
    sites: Vec<Site>,
    allocs: FxHashMap<usize, AllocId>,
    types: FxHashMap<Ty<'tcx>, usize>,
    predicates: FxHashMap<PredicateKind<'tcx>, usize>,
    valid: bool,
}

/// `LazyArray` interleaves its position and length, low bytes first.
fn pair(value: &[u8]) -> Option<(usize, usize)> {
    let mut bytes = [[0; 8]; 2];
    for (i, &byte) in value.iter().enumerate() {
        bytes[i % 2][i / 2] = byte;
    }
    Some((little(&bytes[0])?, little(&bytes[1])?))
}

pub(super) fn find(
    tcx: TyCtxt<'_>,
    data: &[u8],
    ids: &[LocalDefId],
    tables: &[Table<'_>],
    arrays: &[(usize, usize); 22],
    [contexts, expansions, hashes]: [&Table<'_>; 3],
) -> Option<Vec<Site>> {
    let mut numbers = vec![0; ids.len()];
    for (i, id) in ids.iter().enumerate() {
        *numbers.get_mut(id.local_def_index.as_usize())? = i.try_into().ok()?;
    }
    let mut trace = Trace {
        tcx,
        r: Reader { data, pos: 0 },
        numbers,
        sites: Vec::new(),
        allocs: FxHashMap::default(),
        types: FxHashMap::default(),
        predicates: FxHashMap::default(),
        valid: true,
    };
    trace.array(arrays[11], tcx.native_libraries(LOCAL_CRATE))?;
    trace.array(arrays[12], tcx.foreign_modules(LOCAL_CRATE).values())?;

    // All other root arrays before the impls contain only local indices.
    // After the last key and the traits come impls, MIR and the first
    // encoding of the root's children (rustc writes those twice).
    trace.r.pos = little(tables[67].get(ids.len() - 1)?)?;
    tcx.def_key(ids.last()?.to_def_id()).encode(&mut trace);
    for _ in 0..arrays[13].1 {
        trace.r.number()?;
    }
    let mut entries = Vec::new();
    for (table, values) in tables.iter().enumerate() {
        values.slots(|i, value| {
            let pos = match table {
                5..=10 | 13 | 14 | 22 | 71 | 74 | 75 => pair(value)?.0,
                21
                | 33..=35
                | 37..=48
                | 50..=53
                | 58
                | 59
                | 61..=63
                | 69
                | 72
                | 73
                | 76..=79
                | 81 => little(value)?,
                // Fixed-size raw ids. Coroutine bodies are local. Decline
                // specialization across crates, which needn't be.
                49 | 57 | 60 => return (pair(value)?.1 == 1).then_some(()),
                // Flags, spans, names, primitive values, local indices
                // (including the discriminant and ctor of a variant).
                0..=4 | 11 | 12 | 15..=20 | 23..=32 | 36 | 54..=56 | 64..=68 | 70 | 80 => {
                    return Some(());
                }
                _ => return None,
            };
            entries.push((pos, table, i));
            Some(())
        })?;
    }
    entries.sort_unstable();
    let mut entries = entries.into_iter().peekable();
    // Trait headers and CoerceUnsized information precede the impl lists.
    while let Some((pos, table, i)) = entries.next_if(|v| matches!(v.1, 39 | 51)) {
        trace.r.pos = pos;
        trace.entry(table, ids[i])?;
    }
    trace.impls(arrays[14], ids)?;
    let mir = |table| matches!(table, 42..=48 | 52 | 53 | 71);
    while let Some((pos, table, i)) = entries.next_if(|v| mir(v.1)) {
        trace.r.pos = pos;
        trace.entry(table, ids[i])?;
        // encode_mir writes witnesses once after capture names, then
        // again after promoted MIR. Only the second position survives.
        if table == 45 && tables[46].get(i).is_some() {
            trace.entry(46, ids[i])?;
        }
    }
    for child in tcx.module_children_local(CRATE_DEF_ID) {
        if child.reexport_chain.is_empty() {
            child.res.def_id().expect_local().encode(&mut trace);
        }
    }
    trace.entry(13, CRATE_DEF_ID)?;
    trace.entry(14, CRATE_DEF_ID)?;
    for (pos, table, i) in entries {
        trace.r.pos = pos;
        trace.entry(table, ids[i])?;
    }

    let (pos, count) = arrays[16];
    let mut index = Reader { data, pos };
    for i in 0..count {
        trace.r.pos = index.number()?;
        let id = *trace.allocs.get(&i)?;
        specialized_encode_alloc_id(&mut trace, tcx, id);
    }
    trace.array(arrays[20], tcx.exported_non_generic_symbols(LOCAL_CRATE))?;
    trace.array(arrays[21], tcx.exported_generic_symbols(LOCAL_CRATE))?;

    // A syntax context is its parent, a macro call and how names resolve.
    contexts.slots(|_, value| {
        trace.r.pos = little(value)?;
        trace.r.number()?;
        let krate = CrateNum::from_usize(trace.r.number()?);
        if krate != LOCAL_CRATE {
            let at = trace.r.pos;
            let local_id = ExpnIndex::from_usize(trace.r.number()?);
            trace.r.pos = at;
            trace.expansion(ExpnId { krate, local_id });
        }
        Some(())
    })?;
    // The data of a macro call can name a macro and its parent module in
    // another crate.
    // More expansion ids may have been allocated since the encoder sorted
    // them. Identify each one by the hash rustc actually wrote.
    let end = LocalExpnIdRemapper::with(|r| r.len()) as u32;
    let mut by_hash = FxHashMap::default();
    for id in (0..end).map(LocalExpnId::from_u32) {
        let hash = id.to_expn_id().expn_hash();
        if hash.is_root() && id.as_u32() != 0 {
            continue;
        }
        let key = (hash.stable_crate_id().as_u64(), hash.local_hash().as_u64());
        if by_hash.insert(key, id).is_some() {
            return None;
        }
    }
    expansions.slots(|i, value| {
        let mut hash = Reader {
            data,
            pos: little(hashes.get(i)?)?,
        };
        let key = (little(hash.take(8)?)? as u64, little(hash.take(8)?)? as u64);
        trace.r.pos = little(value)?;
        by_hash.remove(&key)?.expn_data().encode(&mut trace);
        Some(())
    })?;
    (trace.valid && trace.allocs.len() == count).then_some(trace.sites)
}

impl<'a, 'tcx> Trace<'a, 'tcx> {
    fn array<T: Encodable<Self>>(
        &mut self,
        (pos, len): (usize, usize),
        values: impl IntoIterator<Item = T>,
    ) -> Option<()> {
        self.r.pos = pos;
        let n = values.into_iter().map(|value| value.encode(self)).count();
        (n == len).then_some(())
    }

    fn expansion(&mut self, id: ExpnId) {
        let hash = id.expn_hash().local_hash().as_u64();
        let number = id.local_id.as_u32();
        self.sites.push((id.krate, hash, self.r.pos, number));
        self.emit_u32(number);
    }

    // `TraitImpls` has a raw trait id and a lazy list of local impl ids
    // paired with simplified self types, which can also name foreign types.
    fn impls(&mut self, (pos, count): (usize, usize), ids: &[LocalDefId]) -> Option<()> {
        if count == 0 {
            return Some(());
        }
        let mut header = Reader {
            data: self.r.data,
            pos,
        };
        let mut last = None;
        for _ in 0..count {
            let trait_at = header.pos;
            header.number()?;
            header.number()?;
            let n = header.number()?;
            if n == 0 {
                return None;
            }
            let distance = header.number()?;
            let start = match last {
                None => pos.checked_sub(distance)?,
                Some(prev) => usize::checked_add(prev, distance)?,
            };
            last = Some(start);
            self.r.pos = start;
            for i in 0..n {
                let id = *ids.get(self.r.number()?)?;
                let reference = self
                    .tcx
                    .impl_trait_header(id)
                    .trait_ref
                    .instantiate_identity()
                    .skip_norm_wip();
                if i == 0 {
                    let saved = self.r.pos;
                    self.r.pos = trait_at;
                    reference.def_id.encode(self);
                    self.r.pos = saved;
                }
                simplify_type(
                    self.tcx,
                    reference.self_ty(),
                    TreatParams::InstantiateWithInfer,
                )
                .encode(self);
            }
        }
        self.r.pos = header.pos;
        Some(())
    }

    fn entry(&mut self, table: usize, id: LocalDefId) -> Option<()> {
        let tcx = self.tcx;
        let did = id.to_def_id();
        macro_rules! array {
            ($values:expr) => {
                for value in $values {
                    value.encode(self);
                }
            };
        }
        match table {
            5 => array!(tcx.explicit_item_bounds(id).skip_binder()),
            6 => array!(tcx.explicit_item_self_bounds(id).skip_binder()),
            7 => array!(tcx.inferred_outlives_of(id)),
            8 => array!(tcx.explicit_super_clauses_of(id).skip_binder()),
            9 => array!(tcx.explicit_implied_clauses_of(id).skip_binder()),
            10 => array!(tcx.explicit_implied_const_bounds(id).skip_binder()),
            13 => array!(
                tcx.module_children_local(id)
                    .iter()
                    .filter(|c| !c.reexport_chain.is_empty())
            ),
            14 => array!(
                tcx.resolutions(())
                    .ambig_module_children
                    .get(&id)
                    .into_iter()
                    .flatten()
            ),
            21 => tcx.opt_rpitit_info(did)?.encode(self),
            22 => {
                for attr in tcx.hir_attrs(tcx.local_def_id_to_hir_id(id)) {
                    if match attr {
                        Attribute::Parsed(AttributeKind::DocComment { .. }) => {
                            tcx.effective_visibilities(()).is_exported(id)
                        }
                        Attribute::Parsed(AttributeKind::Doc(_)) => true,
                        Attribute::Parsed(p) => p.encode_cross_crate() == EncodeCrossCrate::Yes,
                        Attribute::Tool(_) | Attribute::DeriveHelper(_) => true,
                    } {
                        attr.encode(self);
                    }
                }
            }
            33 => tcx.explicit_clauses_of(id).encode(self),
            34 => tcx.generics_of(id).encode(self),
            35 => tcx.type_of(id).encode(self),
            37 if matches!(tcx.def_kind(id), DefKind::Variant | DefKind::Struct) => {
                let variant = tcx.expect_variant_res(Res::Def(tcx.def_kind(id), did));
                tcx.fn_sig(variant.ctor?.1).encode(self);
            }
            37 => tcx.fn_sig(id).encode(self),
            38 => tcx.codegen_fn_attrs(id).encode(self),
            39 => tcx.impl_trait_header(id).encode(self),
            40 => tcx.const_param_default(id).encode(self),
            41 => tcx.object_lifetime_default(id).encode(self),
            42 => tcx.optimized_mir(id).encode(self),
            43 => tcx.mir_for_ctfe(id).encode(self),
            44 => tcx.trivial_const(id)?.encode(self),
            45 => tcx
                .closure_saved_names_of_captured_variables(id)
                .encode(self),
            46 => tcx.mir_coroutine_witnesses(id)?.encode(self),
            47 => tcx.promoted_mir(id).encode(self),
            48 => tcx.thir_abstract_const(id).ok()??.encode(self),
            50 => tcx.const_conditions(id).encode(self),
            51 => tcx.coerce_unsized_info(id).ok()?.encode(self),
            52 => tcx.mir_const_qualif(id).encode(self),
            53 => {
                self.r.string()?;
            }
            58 => tcx.adt_destructor(id)?.encode(self),
            59 => tcx.adt_async_destructor(id)?.encode(self),
            61 => tcx.eval_static_initializer(id).ok()?.encode(self),
            62 => tcx.trait_def(id).encode(self),
            63 => tcx.expn_that_defined(did).encode(self),
            69 => tcx.associated_item(id).container.encode(self),
            71 => array!(tcx.deduced_param_attrs(id)),
            72 => tcx
                .collect_return_position_impl_trait_in_trait_tys(did)
                .ok()?
                .encode(self),
            73 => tcx
                .resolutions(())
                .doc_link_resolutions
                .iter()
                .find(|(m, _)| m.to_local_def_id() == id)?
                .1
                .encode(self),
            74 => array!(
                tcx.resolutions(())
                    .doc_link_traits_in_scope
                    .iter()
                    .find(|(m, _)| m.to_local_def_id() == id)?
                    .1
            ),
            75 => array!(tcx.assumed_wf_types_for_rpitit(id)),
            76 => tcx.opaque_ty_origin(id).encode(self),
            77 => tcx.anon_const_kind(id).encode(self),
            78 => tcx.const_of_item(id).encode(self),
            79 => tcx
                .associated_types_for_impl_traits_in_trait_or_impl(id)
                .encode(self),
            81 => {
                let parent = tcx.parent(did);
                let variant = tcx.expect_variant_res(Res::Def(tcx.def_kind(parent), parent));
                variant
                    .fields
                    .iter()
                    .find(|f| f.did == did)?
                    .mut_restriction
                    .encode(self);
            }
            _ => return None,
        }
        self.valid.then_some(())
    }
}

macro_rules! integer {
    ($($name:ident $ty:ident $write:ident),*) => {
        $(fn $name(&mut self, v: $ty) {
            let mut buf = [0; leb128::max_leb128_len::<$ty>()];
            let n = leb128::$write(&mut buf, v);
            self.emit_raw_bytes(&buf[..n]);
        })*
    }
}

impl Encoder for Trace<'_, '_> {
    const DETERMINISTIC_HASH_MAP_ENCODE: bool = true;
    integer!(
        emit_usize usize write_usize_leb128, emit_u128 u128 write_u128_leb128,
        emit_u64 u64 write_u64_leb128, emit_u32 u32 write_u32_leb128,
        emit_isize isize write_isize_leb128, emit_i128 i128 write_i128_leb128,
        emit_i64 i64 write_i64_leb128, emit_i32 i32 write_i32_leb128
    );
    fn emit_u8(&mut self, v: u8) {
        self.emit_raw_bytes(&[v]);
    }
    fn emit_u16(&mut self, v: u16) {
        self.emit_raw_bytes(&v.to_le_bytes());
    }
    fn emit_i16(&mut self, v: i16) {
        self.emit_raw_bytes(&v.to_le_bytes());
    }
    fn emit_raw_bytes(&mut self, bytes: &[u8]) {
        self.valid &= self.r.take(bytes.len()) == Some(bytes);
    }
}

impl Reader<'_> {
    fn span(&mut self) -> Option<()> {
        let tag = self.take(1)?[0];
        let kind = tag & 3;
        if kind == 3 {
            self.take(usize::from(tag >> 3))?;
            return Some(());
        }
        if tag & 4 == 0 {
            self.number()?;
        }
        if kind != 2 {
            self.number()?;
            if tag >> 3 == 31 {
                self.number()?;
            }
            self.number()?;
            if kind == 1 {
                self.number()?;
            }
        }
        Some(())
    }

    fn symbol(&mut self) -> Option<()> {
        match self.take(1)?[0] {
            0 => self.string().map(drop),
            1 | 2 => self.number().map(drop),
            _ => None,
        }
    }
}

impl SpanEncoder for Trace<'_, '_> {
    fn def_path_hasher(&self) -> impl Fn(DefId) -> DefPathHash {
        self.tcx.prelocked_def_path_hasher()
    }
    fn encode_span(&mut self, _: Span) {
        self.valid &= self.r.span().is_some();
    }
    fn encode_symbol(&mut self, _: Symbol) {
        self.valid &= self.r.symbol().is_some();
    }
    fn encode_byte_symbol(&mut self, _: ByteSymbol) {
        self.valid &= self.r.symbol().is_some();
    }
    fn encode_expn_id(&mut self, id: ExpnId) {
        id.krate.encode(self);
        if id.krate == LOCAL_CRATE {
            self.valid &= self.r.number().is_some();
        } else {
            self.expansion(id);
        }
    }
    fn encode_syntax_context(&mut self, _: SyntaxContext) {
        self.valid &= self.r.number().is_some();
    }
    fn encode_crate_num(&mut self, krate: CrateNum) {
        self.emit_u32(krate.as_u32());
    }
    fn encode_def_index(&mut self, _: DefIndex) {
        self.valid = false;
    }
    fn encode_local_def_id(&mut self, id: LocalDefId) {
        self.emit_u32(self.numbers[id.local_def_index.as_usize()]);
    }
    fn encode_def_key(&mut self, parent: Option<DefIndex>, data: impl Encodable<Self>) {
        parent
            .map(|local_def_index| LocalDefId { local_def_index })
            .encode(self);
        data.encode(self);
    }
    fn encode_def_id(&mut self, id: DefId) {
        id.krate.encode(self);
        if let Some(local) = id.as_local() {
            self.encode_local_def_id(local);
        } else {
            let hash = self.tcx.def_path_hash(id).local_hash().as_u64();
            let number = id.index.as_u32();
            self.sites.push((id.krate, hash, self.r.pos, number));
            self.emit_u32(number);
        }
    }
}

impl<'tcx> TyEncoder<'tcx> for Trace<'_, 'tcx> {
    const CLEAR_CROSS_CRATE: bool = true;
    fn position(&self) -> usize {
        self.r.pos
    }
    fn type_shorthands(&mut self) -> &mut FxHashMap<Ty<'tcx>, usize> {
        &mut self.types
    }
    fn predicate_shorthands(&mut self) -> &mut FxHashMap<PredicateKind<'tcx>, usize> {
        &mut self.predicates
    }
    fn encode_alloc_id(&mut self, id: &AllocId) {
        if let Some(i) = self.r.number() {
            self.valid &= *self.allocs.entry(i).or_insert(*id) == *id;
        } else {
            self.valid = false;
        }
    }
}
