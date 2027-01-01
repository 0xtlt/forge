//! Prove that an edit left everything other crates can observe unchanged,
//! so that a build can keep their objects and the metadata they compiled
//! against. rustc's own hash covers every private item and location.

mod encoder;
mod metadata;
mod observed;

use rustc_middle::ty::TyCtxt;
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
        let _ = file.write_all(&proof);
    }
}
