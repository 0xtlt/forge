//! rustc_middle::ich hashes some spans relative to their parent. Otherwise
//! it packs 24-bit lines and 8-bit *byte* columns. Neither suffices for
//! downstream Location::caller(). Use rustc's derived StableHash for MIR
//! and expansion data, replacing only the handling of source locations.
//! Only use on the audited tables: rustc memoizes interned RawList hashes
//! by pointer and controls, not context type. MIR's interned projections
//! and type data are span-free; in particular, `line_spans` is a slice.

use rustc_data_structures::fingerprint::Fingerprint;
use rustc_data_structures::stable_hash::{
    RawDefId, RawSpan, StableHash, StableHashControls, StableHashCtxt, StableHasher,
};
use rustc_span::source_map::SourceMap;
use rustc_span::{ExpnId, Span, SyntaxContext};

// Local ExpnHash itself includes parent-relative byte offsets. Preserve
// the full mark chain, keyed to the expansion records checked in metadata.
pub(super) fn expansion(id: ExpnId) -> (u32, u32) {
    (id.krate.as_u32(), id.local_id.as_u32())
}

pub(super) fn context(ctxt: SyntaxContext, hcx: &mut impl StableHashCtxt, h: &mut StableHasher) {
    let marks = ctxt.marks();
    marks.len().stable_hash(hcx, h);
    for (id, transparency) in marks {
        (expansion(id), transparency).stable_hash(hcx, h);
    }
}

pub(super) struct Positions<'a, H> {
    inner: &'a mut H,
    map: &'a SourceMap,
    valid: bool,
    pub(super) exported_tokens: bool,
}

impl<'a, H: StableHashCtxt> Positions<'a, H> {
    pub(super) fn new(inner: &'a mut H, map: &'a SourceMap) -> Self {
        Self {
            inner,
            map,
            valid: true,
            exported_tokens: false,
        }
    }

    pub(super) fn finish(self, values: StableHasher) -> Option<[u8; 16]> {
        let values: Fingerprint = values.finish();
        self.valid.then(|| values.to_le_bytes())
    }

    fn observe(&mut self, original: Span, h: &mut StableHasher) -> Option<()> {
        let span = original.data_untracked();
        context(span.ctxt, self.inner, h);
        (span.parent, span.is_dummy()).stable_hash(self.inner, h);
        if self.exported_tokens {
            original.parent_callsite().stable_hash(self, h);
        }
        if span.is_dummy() {
            return Some(());
        }
        let file = self.map.lookup_source_file(span.lo);
        if !file.contains(span.hi) {
            return None;
        }
        file.stable_id.stable_hash(self.inner, h);
        (span.hi - span.lo).0.stable_hash(self.inner, h);
        // A downstream proc macro can inspect a transcribed token's
        // byte_range(), source_text() and parent(), not just line/column.
        if self.exported_tokens {
            (file.relative_position(span.lo).0, file.src_hash).stable_hash(self.inner, h);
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
            (line, bytes, chars).stable_hash(self.inner, h);
        }
        Some(())
    }
}

impl<H: StableHashCtxt> StableHashCtxt for Positions<'_, H> {
    fn stable_hash_span(&mut self, raw: RawSpan, hasher: &mut StableHasher) {
        if self.observe(Span::from_raw_span(raw), hasher).is_none() {
            self.valid = false;
        }
    }

    fn def_path_hash(&self, id: RawDefId) -> Fingerprint {
        self.inner.def_path_hash(id)
    }

    fn stable_hash_controls(&self) -> StableHashControls {
        self.inner.stable_hash_controls()
    }

    fn assert_default_stable_hash_controls(&self, msg: &str) {
        self.inner.assert_default_stable_hash_controls(msg);
    }
}
