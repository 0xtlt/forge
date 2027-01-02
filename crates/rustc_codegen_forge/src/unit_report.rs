//! What one rustc process tells the `forge` wrapper that started it.
//!
//! The wrapper names a file that does not exist yet (`__FORGE_UNIT_REPORT`)
//! and a value only that invocation knows (`__FORGE_UNIT_TOKEN`). The
//! plugin appends lines to the file; the wrapper reads it once rustc has
//! exited and removes it. It includes:
//!
//! * The dylib guard. A crate that can see an impure proc-macro (one that
//!   writes files or talks to the network) is only stored whole when no
//!   such macro can have run. That is so when rustc loaded no host dylib at
//!   all. Every proc-macro rustc loads, and every dylib it as much as looks
//!   at, goes through [`GuardedLoader::get_dylib_metadata`] before rustc
//!   opens it.
//!   The guard is armed when rustc asks for the loader: the file is created
//!   (never reused) with `armed <token>`. The first dylib query sets a flag
//!   that nothing clears, before rustc gets the answer, and appends a
//!   `dylib` line naming the file. Only when the loader is dropped, after
//!   the last crate was loaded, and with no query seen, is `clean <token>`
//!   appended.
//!
//!   rustc also loads the proc-macros of every dependency whose metadata it
//!   reads, and `libstd`'s dylib for whatever links, and runs no macro by
//!   that. So [`expanded`] says which proc-macro dylibs the crate expanded a
//!   macro of (`expanded <token>`, then their paths), and the wrapper stores
//!   the crate if it knows them all to be pure. A missing line or a wrong
//!   token means the guard proved nothing.
//!
//! * `relinking <token>` and `relinked <token>` around what is done only for
//!   relinking, and `called <token>` for macros which another crate's called.
//!
//! * The identity of rustc's locked working session before finalization.
//!
//! * Reused backend outputs (`reuse library <store|local> <module>`), so a
//!   build can say how many crates skipped the optimizer and the code
//!   generator without counting them as units taken from the store.
use std::collections::BTreeSet;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use rustc_data_structures::owned_slice::OwnedSlice;
use rustc_hir::def_id::{CrateNum, LOCAL_CRATE};
use rustc_metadata::creader::{MetadataLoader, MetadataLoaderDyn};
use rustc_middle::ty::TyCtxt;
use rustc_span::LocalExpnId;
use rustc_span::hygiene::{ExpnKind, MacroKind};
use rustc_target::spec::Target;

/// The report file and the token of this invocation, when the wrapper
/// asked for a report.
struct Report {
    path: PathBuf,
    token: String,
    /// One writer at a time: codegen threads note reuse concurrently.
    lock: Mutex<()>,
}

fn report() -> Option<&'static Report> {
    static REPORT: OnceLock<Option<Report>> = OnceLock::new();
    REPORT
        .get_or_init(|| {
            let path = std::env::var_os("__FORGE_UNIT_REPORT").filter(|p| !p.is_empty())?;
            let token = std::env::var("__FORGE_UNIT_TOKEN").ok().filter(|t| valid_token(t))?;
            Some(Report { path: PathBuf::from(path), token, lock: Mutex::new(()) })
        })
        .as_ref()
}

/// A token is what the wrapper makes: hex digits, and enough of them.
fn valid_token(token: &str) -> bool {
    (16..=64).contains(&token.len()) && token.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Set by the first dylib query of this process. Never cleared.
static DYLIB_QUERIED: AtomicBool = AtomicBool::new(false);
/// Set once this process created the report file with its token.
static ARMED: AtomicBool = AtomicBool::new(false);
/// Set once `clean` was written, so it is written at most once.
static FINISHED: AtomicBool = AtomicBool::new(false);

/// Appends `line` to an existing report file. Lines are short, and one
/// `write` per line keeps them whole.
fn append(report: &Report, line: &str) -> bool {
    let _guard = report.lock.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(mut file) = File::options().append(true).open(&report.path) else { return false };
    file.write_all(line.as_bytes()).is_ok()
}

/// Arms the guard: creates the report file, which must not exist yet,
/// readable and writable by its owner only on Unix.
fn arm(report: &Report) {
    if ARMED.load(Ordering::SeqCst) || DYLIB_QUERIED.load(Ordering::SeqCst) {
        return;
    }
    let mut options = File::options();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let Ok(mut file) = options.open(&report.path) else { return };
    if file.write_all(format!("armed {}\n", report.token).as_bytes()).is_ok() {
        ARMED.store(true, Ordering::SeqCst);
    }
}

/// Records, before rustc reads it, that a dylib is being looked at.
fn note_dylib(path: &Path) {
    // First the flag: even if the line cannot be written, no `clean` can
    // follow in this process. The first query is the one worth naming.
    if DYLIB_QUERIED.swap(true, Ordering::SeqCst) {
        return;
    }
    if let Some(report) = report() {
        let shown = path.to_string_lossy().replace(['\n', '\r', '\t'], " ");
        let _ = append(report, &format!("dylib\t{shown}\n"));
    }
}

/// Writes `clean <token>` if the guard was armed by this process and no
/// dylib was ever queried.
fn finish(report: &Report) {
    if !ARMED.load(Ordering::SeqCst) || DYLIB_QUERIED.load(Ordering::SeqCst) || FINISHED.swap(true, Ordering::SeqCst) {
        return;
    }
    let _ = append(report, &format!("clean {}\n", report.token));
}

/// Names the proc-macro dylibs this crate expanded a macro of. Called after
/// metadata encoding, once every macro is expanded and no error was found.
/// Writes nothing when that cannot be told.
pub(crate) fn expanded(tcx: TyCtxt<'_>) {
    if let Some(report) = report()
        && ARMED.load(Ordering::SeqCst)
        && let Some((dylibs, calls)) = expanded_dylibs(tcx)
    {
        let token = &report.token;
        let calls: String = calls.iter().map(|call| format!("called {token}{call}\n")).collect();
        let paths: String = dylibs.iter().flat_map(|path| ["\t", path]).collect();
        let _ = append(report, &format!("{calls}expanded {token}{paths}\n"));
    }
}

/// rustc gives every macro call of the crate an expansion id before it runs
/// the macro, whether the call was written there or is itself the output of
/// a macro, and keeps it when the output is thrown away. The data of the id
/// names the macro's definition, and so its crate.
///
/// Then, for relinking, the calls which are not (only) this crate's own: the
/// dylib, the macro and who made them (`relink::foreign_call`).
fn expanded_dylibs(tcx: TyCtxt<'_>) -> Option<(BTreeSet<String>, BTreeSet<String>)> {
    // With these a proc-macro has a second dylib, which is the one that runs.
    if tcx.sess.opts.unstable_opts.dual_proc_macros {
        return None;
    }
    // Ids are given out in order, from the root's 0. A new one is past them
    // all, and too late to show anywhere: the metadata is already encoded.
    let end = LocalExpnId::fresh_empty().as_u32();
    let mut crates = BTreeSet::new();
    #[cfg_attr(not(forge_relink), expect(unused_mut))]
    let mut calls = BTreeSet::new();
    let relink = std::env::var_os("__FORGE_RELINK_PROOF").is_some();
    for id in (1..end).map(LocalExpnId::from_u32) {
        // Nobody knows what an id without data stands for.
        if id.to_expn_id().expn_hash().is_root() {
            return None;
        }
        let data = id.expn_data();
        if let Some(def) = data.macro_def_id {
            crates.insert(def.krate.as_u32());
            #[cfg(forge_relink)]
            if relink {
                calls.extend(crate::relink::foreign_call(tcx, id, def)?);
            }
        } else if relink && let ExpnKind::Macro(kind, _) = data.kind {
            // In rustc_resolve::macros, a successfully resolved attribute
            // is either Def(Macro, id) or NonMacroAttr. The latter includes
            // inert derive helpers and tool attributes, not macro calls.
            if kind == MacroKind::Attr && data.def_site.is_dummy() && data.parent_module.is_none() {
                continue;
            }
            return None;
        }
    }
    let mut dylibs = BTreeSet::new();
    for krate in crates.into_iter().map(CrateNum::from_u32).filter(|&krate| krate != LOCAL_CRATE) {
        // A proc-macro crate is a dylib and nothing else: what has an rlib,
        // or only metadata, is a library with `macro_rules`.
        let source = tcx.used_crate_source(krate);
        match (&source.dylib, &source.rlib, &source.rmeta) {
            (_, Some(_), _) | (None, None, Some(_)) => {}
            (Some(dylib), None, _) => {
                let path = dylib.to_str().filter(|path| !path.contains(['\n', '\r', '\t']))?;
                dylibs.insert(path.to_owned());
            }
            (None, None, None) => return None,
        }
    }
    Some((dylibs, calls))
}

/// rustc renames this directory on success. Report its identity while rustc
/// still owns the working lock, without putting an absolute path in the file.
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub(crate) fn incremental(path: &Path) {
    use std::os::unix::fs::MetadataExt;
    if let Some(report) = report()
        && ARMED.load(Ordering::SeqCst)
        && let Ok(md) = path.symlink_metadata()
        && md.is_dir()
        && let Some(krate) = path.parent().and_then(Path::file_name).and_then(|n| n.to_str())
        && let Some(prefix) = path.file_name().and_then(|n| n.to_str()).and_then(|s| s.strip_suffix("-working"))
        && !krate.contains(char::is_whitespace) && !prefix.contains(char::is_whitespace)
    {
        let _ = append(report, &format!("incremental {} {} {} {krate} {prefix}\n", report.token, md.dev(), md.ino()));
    }
}

/// A module's optimized object and IR came from the backend's own
/// records instead of the optimizer (`source`: `store` when the IR came
/// from the store's blobs, `local` from a self-contained local record).
pub(crate) fn library_reused(module: &str, source: &str) {
    let Some(report) = report() else { return };
    let module = module.replace(['\n', '\r', '\t', ' '], "_");
    let _ = append(report, &format!("reuse library {source} {module}\n"));
}

/// Around what is only done for relinking. If rustc dies in between, `forge`
/// runs it again without that, and blames nothing else.
#[cfg(forge_relink)]
pub(crate) fn relinking<T>(work: impl FnOnce() -> T) -> T {
    let note = |what| report().map(|report| append(report, &format!("{what} {}\n", report.token)));
    let _ = note("relinking");
    let done = work();
    let _ = note("relinked");
    done
}

/// The metadata loader rustc gets from this backend: the default one,
/// with every dylib query noted first.
pub(crate) struct GuardedLoader {
    inner: Box<MetadataLoaderDyn>,
}

impl GuardedLoader {
    /// Arm for Forge compiles and guarded LLVM checks. A codegen retry
    /// cannot authorize storing the unit.
    pub(crate) fn new(inner: Box<MetadataLoaderDyn>, arm_guard: bool) -> GuardedLoader {
        if arm_guard && let Some(report) = report() {
            arm(report);
        }
        GuardedLoader { inner }
    }
}

impl MetadataLoader for GuardedLoader {
    fn get_rlib_metadata(&self, target: &Target, filename: &Path) -> Result<OwnedSlice, String> {
        self.inner.get_rlib_metadata(target, filename)
    }

    fn get_dylib_metadata(&self, target: &Target, filename: &Path) -> Result<OwnedSlice, String> {
        note_dylib(filename);
        self.inner.get_dylib_metadata(target, filename)
    }
}

impl Drop for GuardedLoader {
    /// rustc drops its crate store, and this loader with it, once no crate
    /// can be loaded anymore.
    fn drop(&mut self) {
        if let Some(report) = report() {
            finish(report);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_are_wrapper_made_hex() {
        assert!(valid_token(&"ab".repeat(16)));
        assert!(!valid_token("short"));
        assert!(!valid_token(&"zz".repeat(16)));
        assert!(!valid_token(&"a".repeat(65)));
    }

    /// One process, one sequence: arm, a query, and no `clean` after it,
    /// even when the loader is dropped.
    #[test]
    fn a_dylib_query_forbids_a_later_clean() {
        let dir = std::env::temp_dir().join(format!("forge-unit-report-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let report = Report { path: dir.join("unit.report"), token: "cd".repeat(16), lock: Mutex::new(()) };
        // A file that is already there is never armed.
        std::fs::write(&report.path, "stale\n").unwrap();
        arm(&report);
        assert!(!ARMED.load(Ordering::SeqCst));
        std::fs::remove_file(&report.path).unwrap();
        arm(&report);
        assert!(ARMED.load(Ordering::SeqCst));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&report.path).unwrap().permissions().mode() & 0o777, 0o600);
        }
        DYLIB_QUERIED.store(true, Ordering::SeqCst);
        assert!(append(&report, "dylib\t/x/libm.dylib\n"));
        finish(&report);
        assert!(!FINISHED.load(Ordering::SeqCst));
        let text = std::fs::read_to_string(&report.path).unwrap();
        assert_eq!(text, format!("armed {}\ndylib\t/x/libm.dylib\n", report.token));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
