//! Hash what another crate can observe, in an order private items don't
//! influence. Every value goes through rustc's own derived encoders, so a
//! new field or variant can't be missed. Only identities are replaced: a
//! definition becomes its path hash, an allocation the hash of its contents,
//! and an expansion or span a number given on first use. Encoding a local
//! definition makes it observed too. What nothing public leads to never
//! enters the hash.

use rustc_data_structures::fx::{FxHashMap, FxIndexSet};
use rustc_hir::def_id::{CrateNum, DefId, DefIndex, DefPathHash, LOCAL_CRATE, LocalDefId};
use rustc_middle::mir::interpret::{AllocId, specialized_encode_alloc_id};
use rustc_middle::ty::codec::TyEncoder;
use rustc_middle::ty::{PredicateKind, Ty, TyCtxt};
use rustc_serialize::{Encodable, Encoder};
use rustc_span::{
    BytePos, ByteSymbol, ExpnId, ExternalSource, Span, SpanData, SpanEncoder, Symbol, SyntaxContext,
};

/// One independent stream. Numbers and shorthands never cross streams, so
/// each has its own meaning and its own digest.
#[derive(Default)]
struct Output<'tcx> {
    hasher: blake3::Hasher,
    buffer: Vec<u8>,
    len: usize,
    types: FxHashMap<Ty<'tcx>, usize>,
    predicates: FxHashMap<PredicateKind<'tcx>, usize>,
    expansions: FxIndexSet<ExpnId>,
    contexts: FxIndexSet<SyntaxContext>,
    spans: FxIndexSet<(BytePos, BytePos, SyntaxContext)>,
    allocs: FxHashMap<AllocId, [u8; 32]>,
    /// How many expansions have their contents encoded.
    drained: usize,
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Stream {
    /// Types, signatures, attributes. Locations only matter to diagnostics.
    Definitions,
    /// Definitions which only exported MIR leads to, and constants.
    BodyDefinitions,
    /// MIR and macros, with the locations that end up in other crates.
    Bodies,
    /// One generic instance at a time.
    Instance,
}

pub(super) struct Observer<'tcx> {
    pub(super) tcx: TyCtxt<'tcx>,
    outputs: [Output<'tcx>; 4],
    stream: Stream,
    pub(super) observed: FxIndexSet<LocalDefId>,
    hidden: bool,
    /// A downstream proc macro can inspect a transcribed token's
    /// byte_range(), source_text() and parent(), not just line/column.
    pub(super) exported_tokens: bool,
    /// Where each source file is in the metadata, by its first position. The
    /// metadata of a dependent can hold that and the number of an expansion.
    pub(super) numbered: Option<FxHashMap<BytePos, u32>>,
    pub(super) valid: bool,
}

impl<'tcx> Observer<'tcx> {
    pub(super) fn new(tcx: TyCtxt<'tcx>) -> Self {
        Self {
            tcx,
            outputs: Default::default(),
            stream: Stream::Definitions,
            observed: FxIndexSet::default(),
            hidden: false,
            exported_tokens: false,
            numbered: None,
            valid: true,
        }
    }

    fn output(&mut self) -> &mut Output<'tcx> {
        &mut self.outputs[self.stream as usize]
    }

    pub(super) fn select(&mut self, stream: Stream) {
        self.stream = stream;
    }

    /// Encode what the expansions mentioned so far contain. That can mention
    /// more of them.
    pub(super) fn drain(&mut self) {
        loop {
            let output = self.output();
            let Some(&id) = output.expansions.get_index(output.drained) else {
                return;
            };
            output.drained += 1;
            id.expn_data().encode(self);
        }
    }

    pub(super) fn digest(&mut self, stream: Stream) -> [u8; 32] {
        let output = std::mem::take(&mut self.outputs[stream as usize]);
        let mut hasher = output.hasher;
        hasher.update(&output.buffer);
        *hasher.finalize().as_bytes()
    }

    /// The digest of a value no dependent can name is `None`: it mentions a
    /// local definition that hasn't been observed.
    pub(super) fn instance(&mut self, value: &impl Encodable<Self>) -> Option<[u8; 32]> {
        self.select(Stream::Instance);
        self.hidden = false;
        value.encode(self);
        self.drain();
        let digest = self.digest(Stream::Instance);
        (!self.hidden).then_some(digest)
    }

    fn location(&mut self, original: Span) -> Option<()> {
        let span = original.data_untracked();
        let file = self.tcx.sess.source_map().lookup_source_file(span.lo);
        if !file.contains(span.hi) {
            return None;
        }
        file.stable_id.encode(self);
        self.emit_u32((span.hi - span.lo).0);
        if self.exported_tokens {
            self.emit_u32(file.relative_position(span.lo).0);
            file.src_hash.encode(self);
            if let Some(files) = &self.numbered {
                let index = files.get(&file.start_pos).copied();
                index.encode(self);
            }
        }
        for endpoint in [span.lo, span.hi] {
            let pos = file.relative_position(endpoint);
            let line = file.lookup_line(pos)?;
            let start = file.lines()[line];
            let bytes = pos.0.checked_sub(start.0)?;
            let mut chars = bytes;
            let multi = &file.multibyte_chars;
            let from = multi.partition_point(|c| c.pos < start);
            for c in multi[from..].iter().take_while(|c| c.pos < pos) {
                if c.pos.0 + u32::from(c.bytes) > pos.0 {
                    return None;
                }
                chars -= u32::from(c.bytes) - 1;
            }
            self.emit_usize(line);
            self.emit_u32(bytes);
            self.emit_u32(chars);
        }
        Some(())
    }
}

macro_rules! fixed_width {
    ($($name:ident $ty:ty),*) => {
        $(fn $name(&mut self, v: $ty) {
            self.emit_raw_bytes(&v.to_le_bytes());
        })*
    };
}

impl Encoder for Observer<'_> {
    const DETERMINISTIC_HASH_MAP_ENCODE: bool = true;

    // A type shorthand is told apart from a discriminant by the high bit of
    // its first byte.
    fn emit_usize(&mut self, mut v: usize) {
        let mut buf = [0; 10];
        let mut n = 0;
        loop {
            buf[n] = (v & 127) as u8 | (u8::from(v > 127) << 7);
            n += 1;
            v >>= 7;
            if v == 0 {
                break;
            }
        }
        self.emit_raw_bytes(&buf[..n]);
    }

    fixed_width!(
        emit_u128 u128, emit_u64 u64, emit_u32 u32, emit_u16 u16, emit_u8 u8,
        emit_isize isize, emit_i128 i128, emit_i64 i64, emit_i32 i32, emit_i16 i16
    );

    fn emit_raw_bytes(&mut self, bytes: &[u8]) {
        let output = self.output();
        output.len += bytes.len();
        output.buffer.extend_from_slice(bytes);
        if output.buffer.len() >= 1 << 16 {
            output.hasher.update(&output.buffer);
            output.buffer.clear();
        }
    }
}

impl Observer<'_> {
    /// Metadata stores a location in another crate as a file number and an
    /// offset there. The expansion of a macro has read that macro, tokens and
    /// all; the bounds of a type are copied from it without a trace.
    fn borrowed(&self, span: SpanData) {
        let of_macro = !span.ctxt.is_root() && span.ctxt.outer_expn().krate == LOCAL_CRATE;
        if !of_macro {
            let file = self.tcx.sess.source_map().lookup_source_file(span.lo);
            if let ExternalSource::Foreign { metadata_index, .. } = *file.external_src.borrow() {
                super::reads::file(file.cnum, metadata_index);
            }
        }
    }
}

impl<'tcx> SpanEncoder for Observer<'tcx> {
    fn def_path_hasher(&self) -> impl Fn(DefId) -> DefPathHash {
        self.tcx.prelocked_def_path_hasher()
    }

    fn encode_span(&mut self, original: Span) {
        let span = original.data_untracked();
        if self.numbered.is_some() && !span.is_dummy() {
            self.borrowed(span);
        }
        let located = self.stream == Stream::Bodies;
        if located && !self.exported_tokens {
            let key = (span.lo, span.hi, span.ctxt);
            let (index, new) = self.output().spans.insert_full(key);
            self.emit_usize(index);
            if !new {
                return;
            }
        }
        span.ctxt.encode(self);
        if !located {
            return;
        }
        if self.exported_tokens {
            original.parent_callsite().encode(self);
        }
        self.emit_bool(span.is_dummy());
        if !span.is_dummy() && self.location(original).is_none() {
            self.valid = false;
        }
    }

    fn encode_symbol(&mut self, symbol: Symbol) {
        self.emit_str(symbol.as_str());
    }

    fn encode_byte_symbol(&mut self, symbol: ByteSymbol) {
        self.emit_byte_str(symbol.as_byte_str());
    }

    fn encode_expn_id(&mut self, id: ExpnId) {
        let (index, _) = self.output().expansions.insert_full(id);
        self.emit_usize(index);
        if self.numbered.is_some() && self.exported_tokens && id.krate == LOCAL_CRATE {
            self.emit_u32(id.local_id.as_u32());
        }
    }

    fn encode_syntax_context(&mut self, context: SyntaxContext) {
        let (index, new) = self.output().contexts.insert_full(context);
        self.emit_usize(index);
        if new {
            context.marks().encode(self);
        }
    }

    fn encode_crate_num(&mut self, krate: CrateNum) {
        self.emit_u64(self.tcx.stable_crate_id(krate).as_u64());
    }

    // Meaningless without its crate. Nothing in the audited tables has one.
    fn encode_def_index(&mut self, _: DefIndex) {
        self.valid = false;
    }

    fn encode_def_id(&mut self, id: DefId) {
        if let Some(local) = id.as_local() {
            if self.stream == Stream::Instance {
                self.hidden |= !self.observed.contains(&local);
            } else {
                self.observed.insert(local);
            }
        }
        let hash = self.tcx.def_path_hash(id);
        self.emit_raw_bytes(&hash.0.to_le_bytes());
    }
}

impl<'tcx> TyEncoder<'tcx> for Observer<'tcx> {
    const CLEAR_CROSS_CRATE: bool = true;

    fn position(&self) -> usize {
        self.outputs[self.stream as usize].len
    }

    fn type_shorthands(&mut self) -> &mut FxHashMap<Ty<'tcx>, usize> {
        &mut self.output().types
    }

    fn predicate_shorthands(&mut self) -> &mut FxHashMap<PredicateKind<'tcx>, usize> {
        &mut self.output().predicates
    }

    // An incremental build gives equal memory one id or several, depending
    // on which MIR it reads back from disk. So only the contents count, in a
    // stream of their own. rustc rules out allocations containing themselves.
    fn encode_alloc_id(&mut self, id: &AllocId) {
        let digest = match self.output().allocs.get(id) {
            Some(&digest) => digest,
            None => {
                let outer = std::mem::take(self.output());
                specialized_encode_alloc_id(self, self.tcx, *id);
                self.drain();
                let digest = self.digest(self.stream);
                *self.output() = outer;
                self.output().allocs.insert(*id, digest);
                digest
            }
        };
        self.emit_raw_bytes(&digest);
    }
}
