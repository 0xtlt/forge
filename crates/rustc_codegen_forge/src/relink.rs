//! A guard on what the wrapper may discount in rustc's source map. This is
//! supplementary: the wrapper compares the encoded interface, including MIR,
//! inferred attributes, dependency hashes and the exported symbol tables.

use rustc_hir::def::DefKind;
use rustc_middle::ty::{InstanceKind, TyCtxt};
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
    if let Some(hash) = source_guard(tcx)
        && let Ok(mut file) = std::fs::File::create_new(path)
    {
        let _ = file.write_all(hash.as_bytes());
    }
}

fn source_guard(tcx: TyCtxt<'_>) -> Option<blake3::Hash> {
    let mut holes = Vec::new();
    let mut protected = Vec::new();
    for id in tcx.hir_body_owners() {
        let span = tcx.hir_body_owned_by(id).value.span;
        if matches!(tcx.def_kind(id), DefKind::Fn | DefKind::AssocFn)
            && !span.from_expansion()
            && !tcx.is_const_fn(id)
            && !tcx.generics_of(id).requires_monomorphization(tcx)
            && !tcx.cross_crate_inlinable(id)
            && !tcx.sess.opts.unstable_opts.always_encode_mir
        {
            holes.push((span.lo(), span.hi()));
        } else {
            protected.push(span.source_callsite());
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
    // Nested function definitions also have bodies. Keep the surrounding
    // text in the guard in this case, including nested item declarations.
    let holes: Vec<_> = holes
        .iter()
        .copied()
        .enumerate()
        .filter_map(|(i, range)| {
            holes
                .get(i + 1)
                .is_none_or(|next| next.0 >= range.1)
                .then_some(range)
        })
        .collect();
    let mut files = Vec::new();
    for file in tcx
        .sess
        .source_map()
        .files()
        .iter()
        .filter(|f| !f.is_imported())
    {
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
                if end.is_some_and(|pos| pos > lo) {
                    let mut layout = src.get(start..at)?.as_bytes().to_vec();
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
    Some(blake3::hash(files.as_flattened()))
}
