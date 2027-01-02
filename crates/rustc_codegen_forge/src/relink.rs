//! Prove that an edit left everything other crates can observe unchanged,
//! so that a build can keep their objects and the metadata they compiled
//! against. rustc's own hash covers every private item and location.

#![forbid(unsafe_code)]

mod encoder;
mod impls;
pub(crate) mod locations;
mod map;
mod metadata;
pub(crate) mod numbers;
mod observed;
pub(crate) mod reads;

use rustc_hir::def_id::{CrateNum, DefId, LOCAL_CRATE};
use rustc_middle::ty::TyCtxt;
use rustc_span::hygiene::{ExpnId, LocalExpnId};
use std::collections::BTreeSet;
use std::io::Write;
use std::path::Path;

pub(crate) fn record(tcx: TyCtxt<'_>, path: &Path) {
    // For the tests of what `forge` does then.
    if std::env::var("FORGE_TEST_RELINK_PANIC")
        .is_ok_and(|name| name == tcx.crate_name(LOCAL_CRATE).as_str())
    {
        panic!("FORGE_TEST_RELINK_PANIC: asked to panic");
    }
    // A bundled native archive is an additional, untracked input to an
    // rlib. Never save it as the product of the Rust sources alone.
    if tcx.crate_types() != [crate::CrateType::Rlib]
        || tcx
            .native_libraries(LOCAL_CRATE)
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

/// The file of a crate, for a line of the report.
fn crate_file(tcx: TyCtxt<'_>, krate: CrateNum) -> Option<String> {
    let source = tcx.used_crate_source(krate);
    let path = source
        .rmeta
        .as_ref()
        .or(source.rlib.as_ref())
        .or(source.dylib.as_ref())?;
    path.to_str()
        .filter(|path| !path.contains(['\n', '\r', '\t']))
        .map(str::to_owned)
}

/// Which macros of other crates, the innermost first, had `id` expanded: by
/// writing that call, or a macro of this crate which does. Each is preceded by
/// its crate's file. Those of the standard library pass on what they are given.
fn foreign_callers(tcx: TyCtxt<'_>, id: LocalExpnId) -> Option<Vec<String>> {
    let mut callers = Vec::new();
    let mut above = vec![id.expn_data().parent];
    let mut seen = BTreeSet::new();
    while let Some(id) = above.pop() {
        // This crate expanded it all.
        let id = if id == ExpnId::root() {
            continue;
        } else {
            id.as_local()?
        };
        if !seen.insert(id.as_u32()) {
            continue;
        }
        let data = id.expn_data();
        above.push(data.parent);
        match data.macro_def_id {
            Some(def) if def.is_local() => above.push(tcx.expn_that_defined(def)),
            Some(def) => {
                let file = crate_file(tcx, def.krate)?;
                if !Path::new(&file).starts_with(tcx.sess.opts.sysroot.path()) {
                    callers.extend([file, tcx.opt_item_name(def)?.to_string()]);
                }
            }
            None => {}
        }
    }
    Some(callers)
}

/// One of a proc macro which is not only this crate's own, for the report: the
/// dylib, the macro and its [`foreign_callers`]. Nothing if that is unknown.
#[allow(clippy::option_option)]
pub(crate) fn foreign_call(tcx: TyCtxt<'_>, id: LocalExpnId, def: DefId) -> Option<Option<String>> {
    if def.is_local() || tcx.used_crate_source(def.krate).dylib.is_none() {
        return Some(None);
    }
    let callers = foreign_callers(tcx, id)?;
    if callers.is_empty() {
        return Some(None);
    }
    let call = [
        crate_file(tcx, def.krate)?,
        tcx.opt_item_name(def)?.to_string(),
    ];
    Some(Some(
        call.iter()
            .chain(&callers)
            .flat_map(|field| ["\t", field])
            .collect(),
    ))
}
