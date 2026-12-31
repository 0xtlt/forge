//! Cargo tracks an rlib, but not the modules beside it. Record the modules
//! the library actually wrote in an otherwise unused archive member. The
//! symbol index alone is enough to tell a lost module from a native-only
//! dependency, including libraries made by older compilers.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use rustc_hash::{FxHashMap, FxHashSet};
use rustc_hir::def_id::{CrateNum, LOCAL_CRATE};
use rustc_middle::ty::TyCtxt;

use super::{Format, archive_id, c_ir, header_of, par_map, sidecar, verify_wire_deferred};

const PREFIX: &str = "__forge_lto_module_";

struct Output {
    id: u64,
    rust: Option<blake3::Hash>,
    native: Option<blake3::Hash>,
}

// The C module is written on rustc's main thread, the Rust module on the
// codegen worker. Only the rlib needs the record, once both have finished.
static OUTPUT: Mutex<Option<Output>> = Mutex::new(None);

pub(crate) fn begin(tcx: TyCtxt<'_>) {
    // A mixed build would also add the member to the staticlib or cdylib.
    if tcx.crate_types() == [crate::CrateType::Rlib] && tcx.sess.opts.output_types.should_link() {
        *OUTPUT.lock().unwrap() = Some(Output {
            id: tcx.stable_crate_id(LOCAL_CRATE).as_u64(),
            rust: None,
            native: None,
        });
    }
}

pub(super) fn active() -> bool {
    OUTPUT.lock().unwrap().is_some()
}

/// The digest already computed over the bytes published by the library
/// writer or verified by the library cache. A deferred Rust module has its
/// own identity and no native code to fall back to.
pub(super) fn written(path: &Path, bytes: &[u8], digest: [u8; 32]) {
    let mut slot = OUTPUT.lock().unwrap();
    let Some(out) = slot.as_mut() else { return };
    if c_ir::is_c(path) {
        out.native = Some(digest.into());
    } else if header_of(bytes).is_some_and(|h| h.deferred.is_none()) {
        out.rust = Some(digest.into());
    }
}

#[cfg(feature = "backend")]
pub(crate) fn symbol() -> Option<String> {
    let out = OUTPUT.lock().unwrap().take()?;
    if out.rust.is_none() && out.native.is_none() {
        return None;
    }
    let field = |hash: Option<blake3::Hash>| hash.map_or_else(String::new, |h| h.to_string());
    Some(format!("{PREFIX}{:x}_{}_{}", out.id, field(out.rust), field(out.native)))
}

fn expected(rlib: &Path, id: u64) -> Option<(Option<blake3::Hash>, Option<blake3::Hash>)> {
    use object::read::{ReadCache, archive::ArchiveFile};
    let file = ReadCache::new(std::fs::File::open(rlib).ok()?);
    let archive = ArchiveFile::parse(&file).ok()?;
    let prefix = format!("{PREFIX}{id:x}_");
    let prefix = prefix.as_bytes();
    archive.symbols().ok()??.flatten().find_map(|symbol| {
        let name = symbol.name();
        // Mach-O decorates the exported symbol with one more underscore.
        let record = name.strip_prefix(prefix).or_else(|| name.strip_prefix(b"_")?.strip_prefix(prefix))?;
        let (rust, native) = std::str::from_utf8(record).ok()?.split_once('_')?;
        let parse = |s: &str| if s.is_empty() { Some(None) } else { blake3::Hash::from_hex(s).ok().map(Some) };
        Some((parse(rust)?, parse(native)?))
    })
}

#[derive(Clone, Copy)]
enum Identity {
    File(blake3::Hash),
    Deferred(&'static str),
}

/// Hand the exact bytes checked against the archive to the prefetcher.
/// A path can be replaced while another crate is compiling. Never scan a
/// different generation or hash the checked bytes again for the cache.
struct Verified {
    identity: Identity,
    bytes: Mutex<Option<Vec<u8>>>,
}

static VERIFIED: OnceLock<FxHashMap<PathBuf, Verified>> = OnceLock::new();

pub(super) fn available(path: &Path) -> bool {
    VERIFIED.get().is_some_and(|files| files.contains_key(path)) || path.is_file()
}

pub(super) fn key(path: &Path) -> Option<String> {
    Some(match VERIFIED.get()?.get(path)?.identity {
        Identity::File(hash) => hash.to_string(),
        Identity::Deferred(id) => format!("deferred-{id}"),
    })
}

pub(super) fn read(path: &Path) -> std::io::Result<(Vec<u8>, bool)> {
    match VERIFIED.get().and_then(|files| files.get(path)) {
        Some(verified) => Ok((verified.read(path)?, matches!(verified.identity, Identity::Deferred(_)))),
        None => Ok((std::fs::read(path)?, false)),
    }
}

impl Verified {
    fn read(&self, path: &Path) -> std::io::Result<Vec<u8>> {
        if let Some(bytes) = self.bytes.lock().unwrap().take() {
            return Ok(bytes);
        }
        // A retry after a failed scan must still match the archive.
        let bytes = std::fs::read(path)?;
        if !self.identity.matches(path, &bytes) {
            return Err(std::io::Error::other("module no longer matches its library"));
        }
        Ok(bytes)
    }
}

/// A cached object or a pruned snapshot can skip the scan altogether.
/// Release its buffered modules before invoking the system linker.
pub(crate) fn release() {
    if let Some(files) = VERIFIED.get() {
        for file in files.values() {
            file.bytes.lock().unwrap().take();
        }
    }
}

impl Identity {
    fn matches(self, path: &Path, bytes: &[u8]) -> bool {
        match self {
            Self::File(hash) => blake3::hash(bytes) == hash,
            Self::Deferred(id) => {
                header_of(bytes).is_some_and(|h| h.format == Format::Wire && h.deferred == Some(id))
                    && verify_wire_deferred(path, bytes).is_ok()
            }
        }
    }
}

fn check(path: &Path, identity: Identity) -> Result<Option<Verified>, String> {
    let bytes = std::fs::read(path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound { "is missing".to_owned() } else { format!("cannot be read ({e})") }
    })?;
    // Older formats and text modules measure the decoded body. Only the
    // scanner can provide their cache key, never the header alone.
    if let Identity::Deferred(id) = identity
        && header_of(&bytes).is_some_and(|h| h.format != Format::Wire && h.deferred == Some(id))
    {
        return Ok(None);
    }
    if !identity.matches(path, &bytes) {
        return Err("is corrupt or belongs to a different build".into());
    }
    Ok(Some(Verified { identity, bytes: Mutex::new(Some(bytes)) }))
}

/// Check before considering a cached link. A damaged dependency in auto
/// mode follows the same native boundary scan as a library without IR.
pub(super) fn verify(
    tcx: TyCtxt<'_>,
    rlibs: Vec<(CrateNum, PathBuf, u64)>,
    include_native: bool,
) -> FxHashSet<CrateNum> {
    let mut opaque = FxHashSet::default();
    let mut files = FxHashMap::default();
    let checked = par_map(rlibs, |_, (cnum, rlib, id)| {
        let (rust, native) = expected(&rlib, id).unwrap_or_default();
        let mut modules = Vec::new();
        let path = sidecar(&rlib);
        let deferred = archive_id(&path).filter(|id| !id.is_empty()).map(Identity::Deferred);
        if let Some(identity) = deferred.or_else(|| rust.map(Identity::File)) {
            let result = check(&path, identity);
            modules.push((path, result));
        }
        if include_native && let Some(hash) = native {
            let path = c_ir::beside(&rlib);
            let result = check(&path, Identity::File(hash));
            modules.push((path, result));
        }
        (cnum, modules)
    });
    for result in checked {
        let Some((cnum, modules)) = result else { tcx.dcx().fatal("FORGE_LTO: checking a library module panicked") };
        let usable = modules.iter().all(|(_, module)| module.is_ok());
        for (path, module) in modules {
            match module {
                Ok(None) => {}
                Ok(Some(verified)) => {
                    if usable {
                        files.insert(path, verified);
                    }
                }
                Err(why) => {
                    if archive_id(&path).is_some() {
                        super::lost_deferred(tcx, cnum, &path, &why);
                    }
                    let msg = format!(
                        "FORGE_LTO: the whole-program module of crate `{}` {why}: {}. Rebuild the dependency or set FORGE_LTO=0",
                        tcx.crate_name(cnum), path.display(),
                    );
                    if !super::lenient() {
                        tcx.dcx().fatal(msg);
                    }
                    // A deferred rlib is a stub. Without its C module the
                    // boundary scan cannot keep the rest of the link in LTO.
                    let fallback = if archive_id(&sidecar(&path)).is_some() {
                        "Skipping whole-program LTO for this link"
                    } else {
                        "Using native code for this crate"
                    };
                    tcx.dcx().warn(format!("{msg}. {fallback}"));
                    opaque.insert(cnum);
                }
            }
        }
    }
    let _ = VERIFIED.set(files);
    opaque
}

#[test]
fn prefetch_uses_the_checked_generation_and_revalidates_retries() {
    let dir = std::env::temp_dir().join(format!("forge-record-generation-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("libdep.forge-lto");
    std::fs::write(&path, b"first").unwrap();
    let checked = check(&path, Identity::File(blake3::hash(b"first"))).unwrap().unwrap();
    std::fs::write(&path, b"later").unwrap();
    assert_eq!(checked.read(&path).unwrap(), b"first");
    assert!(checked.read(&path).is_err());
    std::fs::write(&path, b"first").unwrap();
    assert_eq!(checked.read(&path).unwrap(), b"first");
    std::fs::remove_dir_all(dir).unwrap();
}
