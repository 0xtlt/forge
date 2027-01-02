//! Prove that an edit left everything other crates can observe unchanged,
//! so that a build can keep their objects and the metadata they compiled
//! against. rustc's own hash covers every private item and location.

mod encoder;
mod impls;
pub(crate) mod locations;
mod map;
mod metadata;
pub(crate) mod numbers;
mod observed;
pub(crate) mod reads;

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
    let Some((proof, map)) = metadata::interface(tcx) else {
        return;
    };
    if create(path, &proof).is_ok()
        && let Some(map) = map
    {
        let _ = create(&path.with_extension("map"), &map);
    }
}

/// Write a new file in the place of `path`, never through a link there.
fn create(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    match std::fs::remove_file(path) {
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => Err(error),
        _ => std::fs::File::create_new(path)?.write_all(bytes),
    }
}
