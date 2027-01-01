//! Supplement the pinned metadata reader with positions that escape rustc's
//! span-insensitive query hashes (including panic locations in exported MIR).

mod metadata;

extern crate rustc_lexer;

use rustc_hir::def::DefKind;
use rustc_middle::ty::{InstanceKind, TyCtxt};
use rustc_span::BytePos;
use std::io::Write;
use std::path::Path;

pub(crate) fn record(tcx: TyCtxt<'_>, path: &Path) {
    // A bundled native archive is an additional, untracked input to an
    // rlib. Never save it as the product of the Rust sources alone.
    if tcx.crate_types() != [crate::CrateType::Rlib]
        || tcx
            .native_libraries(rustc_hir::def_id::LOCAL_CRATE)
            .iter()
            .any(|lib| matches!(lib.kind, crate::NativeLibKind::Static { .. }))
    {
        return;
    }
    if let Some(proof) = metadata::interface(tcx)
        && let Ok(mut file) = std::fs::File::create_new(path)
    {
        let _ = file.write_all(proof.as_flattened());
    }
}

// rustc records the stripped item's name, not the body span. Walk tokens
// so that braces in strings and comments don't hide a following live item.
fn stripped_module(tcx: TyCtxt<'_>, span: rustc_span::Span) -> Option<(BytePos, BytePos)> {
    use rustc_lexer::{FrontmatterAllowed, TokenKind, tokenize};
    if span.from_expansion() || span.is_dummy() {
        return None;
    }
    let file = tcx.sess.source_map().lookup_source_file(span.lo());
    let src = file.src.as_ref()?;
    let before = src.get(..file.relative_position(span.lo()).0 as usize)?;
    if !before.trim_end().ends_with("mod") {
        return None;
    }
    let after = src.get(file.relative_position(span.hi()).0 as usize..)?;
    let mut depth = 0;
    let mut pos = span.hi();
    let mut start = pos;
    for token in tokenize(after, FrontmatterAllowed::No) {
        pos = pos + BytePos(token.len);
        match token.kind {
            TokenKind::Whitespace => continue,
            TokenKind::OpenBrace => {
                if depth == 0 {
                    start = pos;
                }
                depth += 1;
            }
            _ if depth == 0 => return None,
            TokenKind::CloseBrace => {
                depth -= 1;
                if depth == 0 {
                    return Some((start, pos - BytePos(1)));
                }
            }
            _ => {}
        }
    }
    None
}

fn source_guard(tcx: TyCtxt<'_>, encoded: &rustc_hir::def_id::LocalDefIdSet) -> Option<[u8; 32]> {
    let mut holes = Vec::new();
    let mut protected = Vec::new();
    for item in tcx.stripped_cfg_items(rustc_hir::def_id::LOCAL_CRATE) {
        holes.extend(stripped_module(tcx, item.ident.span));
    }
    for id in tcx.hir_body_owners() {
        let span = tcx.hir_body_owned_by(id).value.span;
        if encoded.contains(&id) {
            protected.push(span.source_callsite());
        } else if matches!(tcx.def_kind(id), DefKind::Fn | DefKind::AssocFn)
            && !span.from_expansion()
        {
            holes.push((span.lo(), span.hi()));
        }
    }
    for id in tcx.iter_local_def_id() {
        match tcx.def_kind(id) {
            DefKind::Macro(_) => protected.push(tcx.def_span(id).source_callsite()),
            // Taking a function pointer can generate a downstream shim whose
            // call site (and thus Location::caller()) is the definition.
            DefKind::Fn | DefKind::AssocFn
                if InstanceKind::Item(id.to_def_id()).requires_caller_location(tcx) =>
            {
                protected.push(tcx.def_span(id).source_callsite());
            }
            _ => {}
        }
    }
    holes.sort_unstable();
    // Nested items are independently checked by the definition tables.
    // Don't hash an ordinary enclosing body just because it has a helper.
    let mut until = BytePos(0);
    holes.retain(|&(lo, hi)| {
        if lo < until {
            return false;
        }
        until = hi;
        true
    });
    let mut files = Vec::new();
    for file in tcx
        .sess
        .source_map()
        .files()
        .iter()
        .filter(|f| !f.is_imported())
    {
        // TokenStream::from_str uses a scratch parser buffer, then assigns
        // call-site spans. Its generated definitions and MIR are checked
        // above; metadata::interface rejects any non-real exported file.
        if matches!(file.name, rustc_span::FileName::ProcMacroSourceCode(_)) {
            continue;
        }
        let mut h = blake3::Hasher::new();
        let mut field = |bytes: &[u8]| {
            h.update(&(bytes.len() as u64).to_le_bytes());
            h.update(bytes);
        };
        field(format!("{:?}", file.name).as_bytes());
        if let Some(src) = &file.src {
            // A byte offset in unchanged MIR can still denote a different
            // line/column. Preserve the layout through every body that can
            // escape, not just the layout *inside* it.
            let end = protected
                .iter()
                .filter(|s| file.contains(s.lo()))
                .map(|s| s.hi())
                .max();
            let mut at = 0;
            for &(lo, hi) in holes.iter().filter(|(lo, _)| file.contains(*lo)) {
                if !file.contains(hi) {
                    return None;
                }
                let start = file.relative_position(lo).0 as usize;
                field(src.get(at..start)?.as_bytes());
                at = file.relative_position(hi).0 as usize;
                if let Some(end) = end.filter(|&pos| pos > lo) {
                    // A local macro or nested item can end *inside* the
                    // ordinary body. Later edits do not move that item.
                    let through = file.relative_position(end.min(hi)).0 as usize;
                    let mut layout = src.get(start..through)?.as_bytes().to_vec();
                    for b in &mut layout {
                        if b.is_ascii() && !b.is_ascii_control() {
                            *b = b' ';
                        }
                    }
                    field(&layout);
                } else {
                    field(&[]);
                }
            }
            field(src.get(at..)?.as_bytes());
        } else {
            field(format!("{:?}", file.src_hash).as_bytes());
        }
        files.push(*h.finalize().as_bytes());
    }
    files.sort_unstable();
    Some(*blake3::hash(files.as_flattened()).as_bytes())
}
