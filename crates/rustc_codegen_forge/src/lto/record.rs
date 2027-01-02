//! Cargo tracks an rlib, but not the modules beside it. Record the modules
//! the library actually wrote in an otherwise unused archive member. The
//! symbol index alone is enough to tell a lost module from a native-only
//! dependency, including libraries made by older compilers.
//!
//! Where LLVM would put bitcode in the rlib (cargo builds the dependencies
//! of a `lto = true` profile with `-C linker-plugin-lto`), the member also
//! holds a copy of the modules. A compiler cache or a build system only
//! keeps the outputs rustc declares, so the files beside the rlib may be
//! gone by the time the dependent links.

use std::io::{BufRead, Read};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use rustc_hash::{FxHashMap, FxHashSet};
use rustc_hir::def_id::{CrateNum, LOCAL_CRATE};
use rustc_middle::ty::TyCtxt;

use super::{Format, archive_id, bitcode_requested, c_ir, header_of, par_map, sidecar, verify_wire_deferred};

const PREFIX: &str = "__forge_lto_module_";

/// Starts the copy of the modules in the member. Two little-endian `u64`
/// lengths follow (the Rust module's, the C module's), then both modules.
const COPY_MAGIC: &[u8; 16] = b"forge lto copy 1";

struct Output {
    id: u64,
    /// Whether the member holds the modules, not only their digests.
    copy: bool,
    rust: Option<(PathBuf, blake3::Hash)>,
    native: Option<(PathBuf, blake3::Hash)>,
}

// The C module is written on rustc's main thread, the Rust module on the
// codegen worker. Only the rlib needs the record, once both have finished.
static OUTPUT: Mutex<Option<Output>> = Mutex::new(None);

pub(crate) fn begin(tcx: TyCtxt<'_>) {
    // A mixed build would also add the member to the staticlib or cdylib.
    if tcx.crate_types() == [crate::CrateType::Rlib] && tcx.sess.opts.output_types.should_link() {
        *OUTPUT.lock().unwrap() = Some(Output {
            id: tcx.stable_crate_id(LOCAL_CRATE).as_u64(),
            copy: bitcode_requested(tcx.sess),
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
        out.native = Some((path.to_owned(), digest.into()));
    } else if header_of(bytes).is_some_and(|h| h.deferred.is_none()) {
        out.rust = Some((path.to_owned(), digest.into()));
    }
}

/// The symbol and the contents of this library's record, if it wrote a module.
#[cfg(feature = "backend")]
pub(crate) fn take() -> Option<(String, Result<Vec<u8>, String>)> {
    let out = OUTPUT.lock().unwrap().take()?;
    if out.rust.is_none() && out.native.is_none() {
        return None;
    }
    let field = |module: &Option<(PathBuf, blake3::Hash)>| module.as_ref().map_or_else(String::new, |(_, h)| h.to_string());
    let symbol = format!("{PREFIX}{:x}_{}_{}", out.id, field(&out.rust), field(&out.native));
    Some((symbol, if out.copy { copy_of(&out) } else { Ok(vec![0]) }))
}

#[cfg(feature = "backend")]
fn copy_of(out: &Output) -> Result<Vec<u8>, String> {
    let read = |module: &Option<(PathBuf, blake3::Hash)>| match module {
        Some((path, digest)) => {
            let bytes = std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
            if blake3::hash(&bytes) != *digest {
                return Err(format!("{} changed before it could be embedded in the rlib", path.display()));
            }
            Ok(bytes)
        }
        None => Ok(Vec::new()),
    };
    let (rust, native) = (read(&out.rust)?, read(&out.native)?);
    let lengths = [rust.len() as u64, native.len() as u64].map(u64::to_le_bytes);
    Ok([&COPY_MAGIC[..], &lengths[0], &lengths[1], &rust, &native].concat())
}

/// An rlib and the stable id of its crate, which its record names.
struct Library {
    rlib: PathBuf,
    id: u64,
}

struct Digests {
    rust: Option<blake3::Hash>,
    native: Option<blake3::Hash>,
}

impl Library {
    /// Calls `f` with the digests from the first valid record for this crate
    /// and a function that reads the member that defines it.
    fn record<T>(&self, f: impl FnOnce(Digests, &dyn Fn() -> Option<Vec<u8>>) -> Option<T>) -> Option<T> {
        use object::read::{ReadCache, archive::ArchiveFile};
        let file = ReadCache::new(std::fs::File::open(&self.rlib).ok()?);
        let archive = ArchiveFile::parse(&file).ok()?;
        let prefix = format!("{PREFIX}{:x}_", self.id);
        let prefix = prefix.as_bytes();
        let (record, offset) = archive.symbols().ok()??.flatten().find_map(|symbol| {
            let name = symbol.name();
            // Mach-O decorates the exported symbol with one more underscore.
            let record = name.strip_prefix(prefix).or_else(|| name.strip_prefix(b"_")?.strip_prefix(prefix))?;
            let (rust, native) = std::str::from_utf8(record).ok()?.split_once('_')?;
            let parse = |s: &str| if s.is_empty() { Some(None) } else { blake3::Hash::from_hex(s).ok().map(Some) };
            let digests = Digests { rust: parse(rust)?, native: parse(native)? };
            Some((digests, symbol.offset()))
        })?;
        f(record, &|| Some(archive.member(offset).ok()?.data(&file).ok()?.to_vec()))
    }

    /// The rlib's own copy of the module that belongs at `path`. Found by its
    /// magic, whatever the object format: the caller checks the contents.
    fn copy(&self, path: &Path) -> Option<Vec<u8>> {
        let member = self.record(|_, member| member())?;
        let at = memchr::memmem::find(&member, COPY_MAGIC)? + COPY_MAGIC.len();
        let (rust, rest) = member[at..].split_first_chunk::<8>()?;
        let (native, rest) = rest.split_first_chunk::<8>()?;
        let (rust, rest) = rest.split_at_checked(usize::try_from(u64::from_le_bytes(*rust)).ok()?)?;
        let native = rest.get(..usize::try_from(u64::from_le_bytes(*native)).ok()?)?;
        Some(if c_ir::is_c(path) { native } else { rust }.to_vec())
    }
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
    library: Library,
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

/// The header line of the module at `path`.
pub(super) fn first_line(path: &Path) -> std::io::Result<String> {
    let line = |module: &mut dyn Read| {
        let mut line = String::new();
        std::io::BufReader::new(module).take(1024).read_line(&mut line).map(|_| line)
    };
    match VERIFIED.get().and_then(|files| files.get(path)) {
        Some(verified) => match &*verified.bytes.lock().unwrap() {
            Some(bytes) => line(&mut &bytes[..]),
            None => line(&mut &verified.load(path)?[..]),
        },
        None => line(&mut std::fs::File::open(path)?),
    }
}

impl Verified {
    fn read(&self, path: &Path) -> std::io::Result<Vec<u8>> {
        if let Some(bytes) = self.bytes.lock().unwrap().take() {
            return Ok(bytes);
        }
        self.load(path)
    }

    /// A retry after a failed scan must still match the archive.
    fn load(&self, path: &Path) -> std::io::Result<Vec<u8>> {
        load(path, self.identity, &self.library).map_err(|why| std::io::Error::other(format!("module {why}")))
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

/// The module at `path` if it is the one the library wrote, or else the copy
/// in the rlib.
fn load(path: &Path, identity: Identity, library: &Library) -> Result<Vec<u8>, String> {
    let why = match std::fs::read(path) {
        Ok(bytes) if identity.matches(path, &bytes) => return Ok(bytes),
        Ok(_) => "is corrupt or belongs to a different build".to_owned(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => "is missing".to_owned(),
        Err(e) => format!("cannot be read ({e})"),
    };
    library.copy(path).filter(|bytes| identity.matches(path, bytes)).ok_or(why)
}

fn check(path: &Path, identity: Identity, library: Library) -> Result<Option<Verified>, String> {
    // Older formats and text modules measure the decoded body. Only the
    // scanner can provide their cache key, never the header alone.
    if let Identity::Deferred(id) = identity
        && first_line(path).is_ok_and(|line| {
            header_of(line.as_bytes()).is_some_and(|h| h.format != Format::Wire && h.deferred == Some(id))
        })
    {
        return Ok(None);
    }
    let bytes = load(path, identity, &library)?;
    Ok(Some(Verified { library, identity, bytes: Mutex::new(Some(bytes)) }))
}

/// Check before considering a cached link. A damaged dependency in auto
/// mode follows the same native boundary scan as a library without IR.
/// Return those dependencies and the C module, if any, for each Rust module.
pub(super) fn verify(
    tcx: TyCtxt<'_>,
    rlibs: Vec<(CrateNum, PathBuf, u64)>,
    include_native: bool,
) -> (FxHashSet<CrateNum>, FxHashMap<PathBuf, PathBuf>) {
    let mut opaque = FxHashSet::default();
    let mut native = FxHashMap::default();
    let mut files = FxHashMap::default();
    let checked = par_map(rlibs, |_, (cnum, rlib, id)| {
        let library = || Library { rlib: rlib.clone(), id };
        let record = library().record(|digests, _| Some(digests));
        let rust = record.as_ref().and_then(|r| r.rust);
        let mut modules = Vec::new();
        let path = sidecar(&rlib);
        let deferred = archive_id(&path).filter(|id| !id.is_empty()).map(Identity::Deferred);
        if let Some(identity) = deferred.or_else(|| rust.map(Identity::File)) {
            let result = check(&path, identity, library());
            modules.push((path, result));
        }
        if include_native {
            let path = c_ir::beside(&rlib);
            // Only libraries without a record discover C IR by filename.
            // An empty digest means this build left all of its C native.
            match record {
                Some(Digests { native: Some(hash), .. }) => {
                    let result = check(&path, Identity::File(hash), library());
                    modules.push((path, result));
                }
                None if path.is_file() => modules.push((path, Ok(None))),
                _ => {}
            }
        }
        (cnum, modules)
    });
    for result in checked {
        let Some((cnum, modules)) = result else { tcx.dcx().fatal("FORGE_LTO: checking a library module panicked") };
        let usable = modules.iter().all(|(_, module)| module.is_ok());
        for (path, module) in modules {
            if usable && c_ir::is_c(&path) {
                native.insert(sidecar(&path), path.clone());
            }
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
    (opaque, native)
}

#[cfg(feature = "backend")]
#[test]
fn embedding_rejects_a_replaced_sidecar() {
    let path = std::env::temp_dir().join(format!("forge-record-copy-{}.forge-lto", std::process::id()));
    let out = Output { id: 0, copy: true, rust: Some((path.clone(), blake3::hash(b"first"))), native: None };
    std::fs::write(&path, b"later").unwrap();
    let err = copy_of(&out).unwrap_err();
    std::fs::remove_file(path).unwrap();
    assert!(err.contains("changed"), "{err}");
}

#[test]
fn prefetch_uses_the_checked_generation_and_revalidates_retries() {
    let dir = std::env::temp_dir().join(format!("forge-record-generation-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("libdep.forge-lto");
    std::fs::write(&path, b"first").unwrap();
    let library = Library { rlib: dir.join("libdep.rlib"), id: 0 };
    let checked = check(&path, Identity::File(blake3::hash(b"first")), library).unwrap().unwrap();
    std::fs::write(&path, b"later").unwrap();
    assert_eq!(checked.read(&path).unwrap(), b"first");
    assert!(checked.read(&path).is_err());
    std::fs::write(&path, b"first").unwrap();
    assert_eq!(checked.read(&path).unwrap(), b"first");
    std::fs::remove_dir_all(dir).unwrap();
}
