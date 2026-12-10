//! `forge target gc`: prune stale artifacts from a Cargo target directory.
//!
//! A target directory is a cache: profile directories of earlier builds,
//! artifacts of dependencies that were upgraded, and incremental sessions pile
//! up until someone runs `cargo clean`, which throws everything away. This
//! collects what has not been touched for a while, or what no longer fits a
//! size budget, oldest first.
//!
//! `[target] max_size` in `$FORGE_HOME/config.toml` opts into collecting the
//! project's target directory in the background after a build, as
//! `store.max_size` does for the shared store (see `store.rs`).
//!
//! Nothing is removed while a build can be writing: Cargo holds an advisory
//! lock on `<profile>/.cargo-lock` for the whole build, and a collection takes
//! every one of those locks under the target directory, or leaves it alone.

use std::collections::HashSet;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// The least time between two automatic collections of a target directory.
pub const AUTO_GC_INTERVAL: Duration = Duration::from_secs(5 * 60);

/// What `forge target gc` keeps without `--all` or `--max-size`: the same 30
/// days `forge store gc` keeps.
pub const DEFAULT_MAX_AGE: Duration = Duration::from_secs(30 * 86400);

/// When the last automatic collection of a target directory started.
const GC_STAMP: &str = ".forge-gc.auto";
/// One collection of a target directory at a time.
const GC_LOCK: &str = ".forge-gc.lock";
/// Cargo's advisory lock, one per profile directory.
const CARGO_LOCK: &str = ".cargo-lock";
/// Cargo's marker: the directory is a cache, not user data.
const CACHE_TAG: &str = "CACHEDIR.TAG";

/// What a collection keeps and removes.
#[derive(Clone, Debug, Default)]
pub struct GcPolicy {
    /// Remove files untouched for at least this long.
    pub older_than: Option<Duration>,
    /// Keep the files under this many bytes, evicting the least recently
    /// modified first.
    pub max_bytes: Option<u64>,
    /// Remove everything a collection may remove.
    pub all: bool,
    /// Report what would be removed without removing it.
    pub dry_run: bool,
}

/// What a collection removed (or, in a dry run, would remove).
#[derive(Debug, Default, PartialEq, Eq)]
pub struct GcReport {
    pub files_removed: u64,
    pub bytes_freed: u64,
    pub files_kept: u64,
    pub bytes_kept: u64,
    /// Files that could not be removed, one line each.
    pub problems: Vec<String>,
}

/// Outcome of [`gc`].
#[derive(Debug)]
pub enum GcOutcome {
    Collected(GcReport),
    /// A build, or another collection, holds a lock under the target directory.
    Busy,
}

/// What an automatic collection did.
#[derive(Debug, PartialEq, Eq)]
pub enum AutoGc {
    /// One started less than [`AUTO_GC_INTERVAL`] ago.
    NotDue,
    /// The target directory is within `[target] max_size`.
    WithinBudget,
    /// A build was running, or another collection: the next build tries again.
    Busy,
    /// Brought down to 90% of `[target] max_size`.
    Collected(GcReport),
}

/// A file a collection may remove.
struct Entry {
    path: PathBuf,
    len: u64,
    modified: SystemTime,
}

/// Removes the files `policy` selects from `root`, oldest first, and the
/// directories they leave empty. `Err` when the target directory cannot be
/// listed; [`GcOutcome::Busy`] while a build (or another collection) holds one
/// of its locks.
pub fn gc(root: &Path, policy: &GcPolicy) -> io::Result<GcOutcome> {
    if !root.is_dir() {
        return Err(io::Error::new(io::ErrorKind::NotFound, format!("{} is not a directory", root.display())));
    }
    let Some(_gc_lock) = lock(&root.join(GC_LOCK), true)? else { return Ok(GcOutcome::Busy) };
    let Some(_cargo_locks) = lock_cargo(root)? else { return Ok(GcOutcome::Busy) };
    let (entries, dirs) = walk(root)?;
    let total: u64 = entries.iter().map(|e| e.len).sum();
    let mut report = GcReport::default();
    let mut chosen = select(&entries, policy);
    chosen.sort_by(|&a, &b| entries[a].modified.cmp(&entries[b].modified));
    for i in chosen {
        let entry = &entries[i];
        match if policy.dry_run { Ok(()) } else { fs::remove_file(&entry.path) } {
            Ok(()) => {
                report.files_removed += 1;
                report.bytes_freed += entry.len;
            }
            // Removed by a concurrent `cargo clean`: gone either way.
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                report.files_removed += 1;
                report.bytes_freed += entry.len;
            }
            Err(err) => report.problems.push(format!("{}: {err}", entry.path.display())),
        }
    }
    if !policy.dry_run {
        remove_empty_dirs(root, &dirs);
    }
    report.files_kept = entries.len() as u64 - report.files_removed;
    report.bytes_kept = total - report.bytes_freed;
    Ok(GcOutcome::Collected(report))
}

/// The indices of the entries `policy` selects: by age, then the least
/// recently modified until the rest fits `max_bytes`.
fn select(entries: &[Entry], policy: &GcPolicy) -> Vec<usize> {
    let now = SystemTime::now();
    let mut chosen: HashSet<usize> = entries
        .iter()
        .enumerate()
        .filter(|(_, e)| {
            policy.all
                || policy
                    .older_than
                    .is_some_and(|limit| now.duration_since(e.modified).unwrap_or(Duration::ZERO) >= limit)
        })
        .map(|(i, _)| i)
        .collect();
    if let Some(max) = policy.max_bytes {
        let mut projected: u64 =
            entries.iter().enumerate().filter(|(i, _)| !chosen.contains(i)).map(|(_, e)| e.len).sum();
        if projected > max {
            let mut order: Vec<usize> = (0..entries.len()).collect();
            order.sort_by(|&a, &b| {
                entries[a].modified.cmp(&entries[b].modified).then_with(|| entries[a].path.cmp(&entries[b].path))
            });
            for i in order {
                if projected <= max {
                    break;
                }
                if chosen.insert(i) {
                    projected = projected.saturating_sub(entries[i].len);
                }
            }
        }
    }
    chosen.into_iter().collect()
}

/// Every file under `root` a collection may remove, and every directory it
/// visited (for removing the empty ones afterwards). Symbolic links are files
/// here, never followed into directories.
fn walk(root: &Path) -> io::Result<(Vec<Entry>, Vec<PathBuf>)> {
    let (mut entries, mut dirs) = (Vec::new(), Vec::new());
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        dirs.push(dir.clone());
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let path = entry.path();
            let md = match fs::symlink_metadata(&path) {
                Ok(md) => md,
                // Removed meanwhile (a concurrent `cargo clean`).
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(e) => return Err(e),
            };
            if md.is_dir() {
                stack.push(path);
                continue;
            }
            let name = entry.file_name();
            let protected = [GC_STAMP, GC_LOCK, CARGO_LOCK, CACHE_TAG]
                .iter()
                .any(|kept| name == std::ffi::OsStr::new(kept));
            if protected || !(md.is_file() || md.file_type().is_symlink()) {
                continue;
            }
            entries.push(Entry { path, len: md.len(), modified: md.modified().unwrap_or(UNIX_EPOCH) });
        }
    }
    Ok((entries, dirs))
}

/// Removes every directory in `dirs` (but `root`) that is empty by now, the
/// deepest first. `remove_dir` fails on a non-empty one, which is the point.
fn remove_empty_dirs(root: &Path, dirs: &[PathBuf]) {
    let mut dirs: Vec<&PathBuf> = dirs.iter().filter(|dir| dir.as_path() != root).collect();
    dirs.sort_by_key(|dir| std::cmp::Reverse(dir.components().count()));
    for dir in dirs {
        let _ = fs::remove_dir(dir);
    }
}

/// Opens `path` (creating it when `create`) and takes an exclusive advisory
/// lock on it, or returns `None` while another process holds it. Keeping the
/// returned file keeps the lock.
fn lock(path: &Path, create: bool) -> io::Result<Option<fs::File>> {
    let file = match fs::OpenOptions::new().read(true).write(true).create(create).open(path) {
        Ok(file) => file,
        Err(e) if !create && e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    match file.try_lock() {
        Ok(()) => Ok(Some(file)),
        Err(fs::TryLockError::WouldBlock) => Ok(None),
        Err(fs::TryLockError::Error(e)) => Err(e),
    }
}

/// Takes Cargo's advisory lock in every profile directory under `root`, or
/// closes them and returns `None` while a build holds one.
fn lock_cargo(root: &Path) -> io::Result<Option<Vec<fs::File>>> {
    let mut locks = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let path = entry.path();
            let Ok(md) = fs::symlink_metadata(&path) else { continue };
            if md.is_dir() {
                stack.push(path);
            } else if entry.file_name() == std::ffi::OsStr::new(CARGO_LOCK) {
                let file = match fs::OpenOptions::new().read(true).write(true).open(&path) {
                    Ok(file) => file,
                    Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                    Err(e) => return Err(e),
                };
                match file.try_lock() {
                    Ok(()) => locks.push(file),
                    Err(fs::TryLockError::WouldBlock) => return Ok(None),
                    Err(fs::TryLockError::Error(e)) => return Err(e),
                }
            }
        }
    }
    Ok(Some(locks))
}

/// When the last automatic collection of `root` started (`GC_STAMP`).
fn auto_gc_time(root: &Path) -> Option<SystemTime> {
    fs::symlink_metadata(root.join(GC_STAMP)).and_then(|md| md.modified()).ok()
}

/// Whether no automatic collection of `root` started within
/// [`AUTO_GC_INTERVAL`] (by the time of `GC_STAMP`). A time ahead of the clock
/// does not count. Never for a target directory that does not exist yet.
pub fn auto_gc_due(root: &Path) -> bool {
    if !root.is_dir() {
        return false;
    }
    auto_gc_time(root).and_then(|t| SystemTime::now().duration_since(t).ok()).is_none_or(|age| age >= AUTO_GC_INTERVAL)
}

/// Opens `GC_STAMP`, creating it if missing; `true` when this call did.
fn open_stamp(root: &Path) -> io::Result<(fs::File, bool)> {
    let path = root.join(GC_STAMP);
    match fs::OpenOptions::new().read(true).write(true).create_new(true).open(&path) {
        Ok(file) => Ok((file, true)),
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
            Ok((fs::OpenOptions::new().read(true).write(true).open(&path)?, false))
        }
        Err(e) => Err(e),
    }
}

/// What a build starts in the background with `[target] max_size` set: at most
/// once per [`AUTO_GC_INTERVAL`], and when the target directory is above `max`,
/// collects it down to 90% of it without waiting for a build. A build that
/// holds a lock makes it due again for the next one.
pub fn auto_gc(root: &Path, max: u64) -> io::Result<AutoGc> {
    if !root.is_dir() {
        return Ok(AutoGc::WithinBudget);
    }
    if !auto_gc_due(root) {
        return Ok(AutoGc::NotDue);
    }
    // Held to the end: of two builds that found it due together, one collects
    // and owns the time; the other leaves it alone.
    let (stamp, created) = open_stamp(root)?;
    match stamp.try_lock() {
        Ok(()) => {}
        Err(fs::TryLockError::WouldBlock) => return Ok(AutoGc::NotDue),
        Err(fs::TryLockError::Error(e)) => return Err(e),
    }
    if !created && !auto_gc_due(root) {
        return Ok(AutoGc::NotDue);
    }
    // Stamped before the walk: builds that finish meanwhile start none.
    stamp.set_modified(SystemTime::now())?;
    let policy = GcPolicy { max_bytes: Some(crate::store::auto_gc_target(max)), ..GcPolicy::default() };
    match gc(root, &policy)? {
        GcOutcome::Busy => {
            // Due again, with a time every filesystem can record.
            stamp.set_modified(SystemTime::now().checked_sub(AUTO_GC_INTERVAL).unwrap_or(UNIX_EPOCH))?;
            Ok(AutoGc::Busy)
        }
        GcOutcome::Collected(report) if report.files_removed == 0 => Ok(AutoGc::WithinBudget),
        GcOutcome::Collected(report) => Ok(AutoGc::Collected(report)),
    }
}

/// `[target] max_size` from `$FORGE_HOME/config.toml`, if the file is there
/// and trusted: after a build, a target directory above it is collected in the
/// background (see [`auto_gc`]).
pub fn load_target_max_size() -> Result<Option<u64>, String> {
    let home = crate::store::forge_home();
    let Some((text, _)) = crate::store::load_trusted_config_strict(&home)? else { return Ok(None) };
    parse_target_max_size(&text)
}

/// `[target] max_size` in `text`: a size above 0, spelled as `store.max_size`
/// is (`"8G"`, `"500M"`, or a number of bytes).
pub fn parse_target_max_size(text: &str) -> Result<Option<u64>, String> {
    let doc = toml_edit::Document::parse(text).map_err(|e| format!("invalid TOML: {e}"))?;
    let Some(item) = doc.get("target") else { return Ok(None) };
    let Some(table) = item.as_table_like() else { return Err("`[target]` must be a table".to_string()) };
    let Some(item) = table.get("max_size") else { return Ok(None) };
    let bytes = match (item.as_str(), item.as_integer()) {
        (Some(text), _) => crate::store::parse_size(text),
        (_, Some(n)) => u64::try_from(n).ok(),
        _ => None,
    };
    match bytes {
        Some(bytes) if bytes > 0 => Ok(Some(bytes)),
        _ => Err("`target.max_size` must be a size above 0 such as \"8G\", \"500M\" or a number of bytes".to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::test_dir;

    /// A file of `bytes` bytes, last modified `age` ago.
    fn aged(dir: &Path, name: &str, bytes: usize, age: Duration) -> PathBuf {
        let path = dir.join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, vec![b'x'; bytes]).unwrap();
        let then = SystemTime::now().checked_sub(age).unwrap();
        fs::File::options().write(true).open(&path).unwrap().set_modified(then).unwrap();
        path
    }

    fn total(dir: &Path) -> u64 {
        walk(dir).unwrap().0.iter().map(|e| e.len).sum()
    }

    #[test]
    fn age_policy_removes_only_old_files_and_the_dirs_they_leave_empty() {
        let dir = test_dir("target-gc-age");
        let old = aged(&dir, "debug/deps/old.rlib", 100, Duration::from_secs(40 * 86400));
        let nested = aged(&dir, "debug/build/pkg-1/out/old", 50, Duration::from_secs(40 * 86400));
        let new = aged(&dir, "debug/deps/new.rlib", 200, Duration::from_secs(86400));
        let policy = GcPolicy { older_than: Some(DEFAULT_MAX_AGE), ..GcPolicy::default() };
        let GcOutcome::Collected(report) = gc(&dir, &policy).unwrap() else { panic!("busy") };
        assert!(!old.exists() && !nested.exists(), "old files stay");
        assert!(new.exists(), "a new file was removed");
        assert!(!dir.join("debug/build").exists(), "emptied directories stay");
        assert_eq!(report.files_removed, 2);
        assert_eq!(report.bytes_freed, 150);
        assert_eq!(report.files_kept, 1);
        assert_eq!(report.bytes_kept, 200);
    }

    #[test]
    fn markers_and_locks_are_never_removed() {
        let dir = test_dir("target-gc-markers");
        let old = Duration::from_secs(40 * 86400);
        let kept = [
            aged(&dir, CACHE_TAG, 10, old),
            aged(&dir, "debug/.cargo-lock", 0, old),
            aged(&dir, GC_STAMP, 0, old),
            aged(&dir, GC_LOCK, 0, old),
        ];
        let gone = aged(&dir, "debug/deps/old.rlib", 10, old);
        let policy = GcPolicy { all: true, ..GcPolicy::default() };
        let GcOutcome::Collected(report) = gc(&dir, &policy).unwrap() else { panic!("busy") };
        assert!(kept.iter().all(|path| path.exists()), "a marker was removed");
        assert!(!gone.exists());
        assert_eq!(report.files_removed, 1);
    }

    #[test]
    fn max_size_evicts_the_oldest_first() {
        let dir = test_dir("target-gc-max-size");
        let a = aged(&dir, "a", 100, Duration::from_secs(40 * 86400));
        let b = aged(&dir, "b", 100, Duration::from_secs(20 * 86400));
        let c = aged(&dir, "c", 100, Duration::from_secs(10 * 86400));
        let d = aged(&dir, "d", 100, Duration::from_secs(86400));
        let policy = GcPolicy { max_bytes: Some(250), ..GcPolicy::default() };
        let GcOutcome::Collected(report) = gc(&dir, &policy).unwrap() else { panic!("busy") };
        assert!(!a.exists() && !b.exists(), "the oldest files stay");
        assert!(c.exists() && d.exists(), "a newer file was removed");
        assert_eq!(report.bytes_freed, 200);
        assert!(total(&dir) <= 250);
    }

    #[test]
    fn age_and_max_size_select_together() {
        let dir = test_dir("target-gc-both");
        let old_small = aged(&dir, "old-small", 10, Duration::from_secs(40 * 86400));
        let new_big = aged(&dir, "new-big", 1000, Duration::from_secs(86400));
        let new_small = aged(&dir, "new-small", 10, Duration::from_secs(86400));
        let policy = GcPolicy { older_than: Some(DEFAULT_MAX_AGE), max_bytes: Some(500), ..GcPolicy::default() };
        gc(&dir, &policy).unwrap();
        assert!(!old_small.exists(), "an old file stays");
        assert!(!new_big.exists(), "the budget did not evict the biggest remaining file");
        assert!(new_small.exists());
    }

    #[test]
    fn a_dry_run_removes_nothing() {
        let dir = test_dir("target-gc-dry-run");
        let a = aged(&dir, "a", 10, Duration::from_secs(40 * 86400));
        let b = aged(&dir, "b", 10, Duration::from_secs(40 * 86400));
        let policy = GcPolicy { all: true, dry_run: true, ..GcPolicy::default() };
        let GcOutcome::Collected(report) = gc(&dir, &policy).unwrap() else { panic!("busy") };
        assert!(a.exists() && b.exists());
        assert_eq!(report.files_removed, 2);
        assert_eq!(report.bytes_freed, 20);
    }

    #[test]
    fn a_busy_cargo_lock_leaves_the_directory_alone() {
        let dir = test_dir("target-gc-busy");
        let file = aged(&dir, "debug/deps/old.rlib", 10, Duration::from_secs(40 * 86400));
        let lock_path = dir.join("debug").join(CARGO_LOCK);
        fs::write(&lock_path, b"").unwrap();
        let held = fs::File::options().read(true).write(true).open(&lock_path).unwrap();
        held.lock().unwrap();
        let policy = GcPolicy { all: true, ..GcPolicy::default() };
        assert!(matches!(gc(&dir, &policy).unwrap(), GcOutcome::Busy));
        assert!(file.exists(), "pruned under a running build");
        drop(held);
        assert!(matches!(gc(&dir, &policy).unwrap(), GcOutcome::Collected(_)));
        assert!(!file.exists());
    }

    #[test]
    fn auto_gc_collects_to_ninety_percent_then_waits_its_interval() {
        let dir = test_dir("target-gc-auto");
        for i in 0..10 {
            aged(&dir, &format!("debug/deps/f{i}"), 100, Duration::from_secs((10 - i) * 86400));
        }
        let max = 500;
        assert!(matches!(auto_gc(&dir, max).unwrap(), AutoGc::Collected(_)));
        let left = total(&dir);
        assert!(left <= crate::store::auto_gc_target(max), "left {left}");
        assert!(left > 0);
        assert_eq!(auto_gc(&dir, max).unwrap(), AutoGc::NotDue, "a second collection within the interval");
        let stamp = dir.join(GC_STAMP);
        let old = SystemTime::now().checked_sub(AUTO_GC_INTERVAL * 2).unwrap();
        fs::File::options().write(true).open(&stamp).unwrap().set_modified(old).unwrap();
        assert_eq!(auto_gc(&dir, max).unwrap(), AutoGc::WithinBudget);
    }

    #[test]
    fn auto_gc_leaves_a_missing_target_directory_alone() {
        let dir = test_dir("target-gc-auto-missing").join("absent");
        assert_eq!(auto_gc(&dir, 1).unwrap(), AutoGc::WithinBudget);
        assert!(!dir.exists(), "a collection created the target directory");
    }

    #[test]
    fn target_max_size_is_read_from_the_target_table() {
        assert_eq!(parse_target_max_size("[target]\nmax_size = \"1M\"\n"), Ok(Some(1_000_000)));
        assert_eq!(parse_target_max_size("[target]\nmax_size = 500\n"), Ok(Some(500)));
        assert_eq!(parse_target_max_size("[store]\nmax_size = \"1G\"\n"), Ok(None));
        assert_eq!(parse_target_max_size(""), Ok(None));
        assert!(parse_target_max_size("[target]\nmax_size = 0\n").is_err());
        assert!(parse_target_max_size("[target]\nmax_size = \"many\"\n").is_err());
        assert!(parse_target_max_size("target = 1\n").is_err());
    }
}
