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
//! Removal is by build unit, never by file: a fingerprint directory, the
//! `deps/` outputs sharing its hash, its `build/` directory and its
//! incremental sessions go together, so Cargo never sees half a unit. A unit
//! is evicted by Cargo's own metadata (its fingerprint, or the mtime of the
//! `.d` dep-info Cargo writes with the unit), not by the mtime of a `.rlib`
//! that a rebuild may have just refreshed.
//!
//! Only Cargo's layout is touched: profile directories (the ones holding
//! `.cargo-lock`), and inside them `deps/`, `build/`, `.fingerprint/`,
//! `incremental/`, `examples/` and artifact/`.d` pairs at the profile root.
//! Cargo's root-level `tmp/`, `doc/`, `package/` and `.rustc_info.json` are
//! collected too. Anything else under the target directory is left alone, and
//! a directory that is not a Cargo target directory is refused.
//!
//! Nothing is removed while a build can be writing: Cargo holds an advisory
//! lock on `<profile>/.cargo-lock` for the whole build. A collection scans
//! without it, then takes it per profile only around the removals, and skips
//! a unit whose Cargo metadata changed while it waited.

use std::collections::{HashMap, HashSet};
use std::ffi::OsStr;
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
/// Cargo's rustc probe cache, at the target directory root.
const RUSTC_INFO: &str = ".rustc_info.json";
/// Extensions Cargo gives its outputs, stripped to find a unit's name.
const ARTIFACT_EXTENSIONS: [&str; 14] =
    ["d", "rlib", "rmeta", "so", "dylib", "a", "lib", "dll", "pdb", "exp", "o", "obj", "exe", "wasm"];
/// Cargo's scratch, documentation and `cargo package` output, at the root.
const ROOT_DIRS: [&str; 3] = ["tmp", "doc", "package"];

/// What a collection keeps and removes.
#[derive(Clone, Debug, Default)]
pub struct GcPolicy {
    /// Remove units last built at least this long ago.
    pub older_than: Option<Duration>,
    /// Keep the units under this many bytes, evicting the least recently
    /// built first.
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
    /// A build held a profile lock: some selected units were left alone.
    pub busy: bool,
    /// Units that could not be removed, one line each.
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

/// One build unit: everything Cargo wrote for one compilation of one target,
/// removed together or not at all.
struct Unit {
    /// Files owned by the unit, with their lengths.
    files: Vec<(PathBuf, u64)>,
    /// Directories owned by the unit, removed whole.
    dirs: Vec<PathBuf>,
    bytes: u64,
    file_count: u64,
    /// Cargo's record of when it last built the unit: a fingerprint file, or
    /// the `.d` dep-info it writes with the unit. Never a `.rlib` mtime.
    modified: SystemTime,
    /// The path `modified` came from, re-read under the profile lock.
    signal: PathBuf,
    /// The profile directory whose `.cargo-lock` guards this unit; `None`
    /// for Cargo's root-level `tmp/`, `doc/` and `package/`.
    profile: Option<PathBuf>,
    /// Stable name for ordering units of the same age.
    name: PathBuf,
}

/// A unit being collected.
struct UnitBuilder {
    files: Vec<(PathBuf, u64)>,
    dirs: Vec<PathBuf>,
    bytes: u64,
    file_count: u64,
    fingerprint: Option<SystemTime>,
    fingerprint_signal: Option<PathBuf>,
    dep_info: Option<SystemTime>,
    dep_info_signal: Option<PathBuf>,
    newest: SystemTime,
    newest_signal: PathBuf,
}

impl UnitBuilder {
    fn new(signal: PathBuf) -> UnitBuilder {
        UnitBuilder {
            files: Vec::new(),
            dirs: Vec::new(),
            bytes: 0,
            file_count: 0,
            fingerprint: None,
            fingerprint_signal: None,
            dep_info: None,
            dep_info_signal: None,
            newest: UNIX_EPOCH,
            newest_signal: signal,
        }
    }

    fn add_file(&mut self, path: PathBuf, md: &fs::Metadata) {
        let modified = md.modified().unwrap_or(UNIX_EPOCH);
        if modified >= self.newest {
            self.newest = modified;
            self.newest_signal = path.clone();
        }
        self.bytes += md.len();
        self.file_count += 1;
        if path.extension() == Some(OsStr::new("d")) {
            if self.dep_info.is_none_or(|t| modified >= t) {
                self.dep_info_signal = Some(path.clone());
            }
            self.dep_info = Some(self.dep_info.map_or(modified, |t| t.max(modified)));
        }
        self.files.push((path, md.len()));
    }

    /// Adds a directory as one removable part, counting what is inside it.
    /// Returns the newest file mtime under it.
    fn add_dir(&mut self, path: PathBuf) -> io::Result<SystemTime> {
        let mut newest = UNIX_EPOCH;
        let mut stack = vec![path.clone()];
        while let Some(dir) = stack.pop() {
            for entry in fs::read_dir(&dir)? {
                let entry = entry?;
                let p = entry.path();
                let md = match fs::symlink_metadata(&p) {
                    Ok(md) => md,
                    Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                    Err(e) => return Err(e),
                };
                if md.is_dir() {
                    stack.push(p);
                } else {
                    let modified = md.modified().unwrap_or(UNIX_EPOCH);
                    newest = newest.max(modified);
                    self.bytes += md.len();
                    self.file_count += 1;
                }
            }
        }
        if newest >= self.newest {
            self.newest = newest;
            self.newest_signal = path.clone();
        }
        self.dirs.push(path);
        Ok(newest)
    }

    fn finish(self, profile: Option<PathBuf>) -> Unit {
        let (modified, signal) = match (self.fingerprint, self.dep_info) {
            (Some(fingerprint), Some(dep_info)) if dep_info > fingerprint => {
                (dep_info, self.dep_info_signal.unwrap_or(self.newest_signal))
            }
            (Some(fingerprint), _) => (fingerprint, self.fingerprint_signal.unwrap_or(self.newest_signal)),
            (None, Some(dep_info)) => (dep_info, self.dep_info_signal.unwrap_or(self.newest_signal)),
            (None, None) => (self.newest, self.newest_signal),
        };
        Unit {
            files: self.files,
            dirs: self.dirs,
            bytes: self.bytes,
            file_count: self.file_count,
            modified,
            name: signal.clone(),
            signal,
            profile,
        }
    }
}

/// Removes the units `policy` selects from `root`, oldest first, and the
/// directories they leave empty. `Err` when the target directory cannot be
/// listed or is not a Cargo target directory; [`GcOutcome::Busy`] while
/// another collection holds the target directory's lock.
pub fn gc(root: &Path, policy: &GcPolicy) -> io::Result<GcOutcome> {
    let root = match fs::canonicalize(root) {
        Ok(root) => root,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            return Err(io::Error::new(io::ErrorKind::NotFound, format!("{} is not a directory", root.display())));
        }
        Err(e) => return Err(e),
    };
    if !root.is_dir() {
        return Err(io::Error::new(io::ErrorKind::NotFound, format!("{} is not a directory", root.display())));
    }
    let profiles = profile_dirs(&root)?;
    if profiles.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{} is not a Cargo target directory: no profile directory has a {CARGO_LOCK}", root.display()),
        ));
    }
    let Some(_gc_lock) = lock(&root.join(GC_LOCK), true)? else { return Ok(GcOutcome::Busy) };
    let units = scan(&root, &profiles)?;
    let total_files: u64 = units.iter().map(|u| u.file_count).sum();
    let total_bytes: u64 = units.iter().map(|u| u.bytes).sum();
    let mut chosen = select(&units, policy);
    chosen.sort_by(|&a, &b| {
        units[a].modified.cmp(&units[b].modified).then_with(|| units[a].name.cmp(&units[b].name))
    });
    let mut report = GcReport::default();
    if policy.dry_run {
        for &i in &chosen {
            count(&units[i], &mut report);
        }
    } else {
        // Cargo's lock only around the removals, never the scan: a build is
        // blocked for as long as the deletes take, not for the whole walk.
        let mut start = 0;
        while start < chosen.len() {
            let profile = units[chosen[start]].profile.clone();
            let mut end = start + 1;
            while end < chosen.len() && units[chosen[end]].profile == profile {
                end += 1;
            }
            let locks = match &profile {
                Some(profile) => lock_profile(profile)?,
                None => lock_all(&profiles)?,
            };
            match locks {
                Some(_locks) => {
                    for &i in &chosen[start..end] {
                        // A build that finished while we walked may have
                        // refreshed the unit: re-check under the lock.
                        if !unchanged(&units[i]) {
                            continue;
                        }
                        remove(&root, &units[i], &mut report);
                    }
                    if let Some(profile) = &profile {
                        prune_profile_dirs(profile);
                    }
                }
                None => {
                    report.busy = true;
                    for &i in &chosen[start..end] {
                        report.problems.push(format!("{}: a build is using it; left alone", units[i].name.display()));
                    }
                }
            }
            start = end;
        }
    }
    report.files_kept = total_files.saturating_sub(report.files_removed);
    report.bytes_kept = total_bytes.saturating_sub(report.bytes_freed);
    if report.busy && report.files_removed == 0 {
        return Ok(GcOutcome::Busy);
    }
    Ok(GcOutcome::Collected(report))
}

/// Whether `path` is `dir` or inside it, after resolving symbolic links on
/// both sides. `false` when either cannot be resolved.
pub fn path_within(path: &Path, dir: &Path) -> bool {
    let (Ok(path), Ok(dir)) = (fs::canonicalize(path), fs::canonicalize(dir)) else { return false };
    path.starts_with(dir)
}

/// The indices of the units `policy` selects: by age, then the least recently
/// built until the rest fits `max_bytes`.
fn select(units: &[Unit], policy: &GcPolicy) -> Vec<usize> {
    let now = SystemTime::now();
    let mut chosen: HashSet<usize> = units
        .iter()
        .enumerate()
        .filter(|(_, u)| {
            policy.all
                || policy
                    .older_than
                    .is_some_and(|limit| now.duration_since(u.modified).unwrap_or(Duration::ZERO) >= limit)
        })
        .map(|(i, _)| i)
        .collect();
    if let Some(max) = policy.max_bytes {
        let mut projected: u64 =
            units.iter().enumerate().filter(|(i, _)| !chosen.contains(i)).map(|(_, u)| u.bytes).sum();
        if projected > max {
            let mut order: Vec<usize> = (0..units.len()).collect();
            order.sort_by(|&a, &b| {
                units[a].modified.cmp(&units[b].modified).then_with(|| units[a].name.cmp(&units[b].name))
            });
            for i in order {
                if projected <= max {
                    break;
                }
                if chosen.insert(i) {
                    projected = projected.saturating_sub(units[i].bytes);
                }
            }
        }
    }
    chosen.into_iter().collect()
}

/// Every build unit under `root`: Cargo's root-level scratch, documentation
/// and package directories, and the units of every profile directory.
fn scan(root: &Path, profiles: &[PathBuf]) -> io::Result<Vec<Unit>> {
    let mut units = Vec::new();
    for entry in read_dir(root)? {
        let path = entry.path();
        let md = match fs::symlink_metadata(&path) {
            Ok(md) => md,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        };
        let name = entry.file_name();
        if !md.is_dir() {
            if name.as_os_str() == OsStr::new(RUSTC_INFO) {
                units.push(file_unit(path, &md, None));
            }
            continue;
        }
        if profiles.contains(&path) {
            continue;
        }
        if ROOT_DIRS.iter().any(|dir| name.as_os_str() == OsStr::new(dir)) {
            let mut builder = UnitBuilder::new(path.clone());
            builder.add_dir(path)?;
            units.push(builder.finish(None));
        }
    }
    for profile in profiles {
        scan_profile(profile, &mut units)?;
    }
    Ok(units)
}

/// A one-file unit, for Cargo's root-level `.rustc_info.json`.
fn file_unit(path: PathBuf, md: &fs::Metadata, profile: Option<PathBuf>) -> Unit {
    Unit {
        files: vec![(path.clone(), md.len())],
        dirs: Vec::new(),
        bytes: md.len(),
        file_count: 1,
        modified: md.modified().unwrap_or(UNIX_EPOCH),
        signal: path.clone(),
        profile,
        name: path,
    }
}

/// The units of one profile directory, grouped by Cargo's unit hash.
fn scan_profile(profile: &Path, units: &mut Vec<Unit>) -> io::Result<()> {
    let mut groups: HashMap<String, UnitBuilder> = HashMap::new();
    for dir in ["deps", "examples"] {
        for entry in read_dir(&profile.join(dir))? {
            let path = entry.path();
            let md = match fs::symlink_metadata(&path) {
                Ok(md) => md,
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(e) => return Err(e),
            };
            if md.is_dir() {
                continue;
            }
            let key = match unit_hash(&entry.file_name()) {
                Some(hash) => format!("hash:{hash}"),
                None => {
                    let name = entry.file_name();
                    let stem = artifact_stem(name.to_str().unwrap_or_default());
                    format!("{dir}:{}", stem.strip_prefix("lib").unwrap_or(stem))
                }
            };
            let builder = groups.entry(key).or_insert_with(|| UnitBuilder::new(path.clone()));
            builder.add_file(path, &md);
        }
    }
    for entry in read_dir(&profile.join(".fingerprint"))? {
        if !entry.file_type()?.is_dir() {
            continue;
        }
        let path = entry.path();
        let key = match unit_hash(&entry.file_name()) {
            Some(hash) => format!("hash:{hash}"),
            None => format!("fingerprint:{}", entry.file_name().to_string_lossy()),
        };
        let builder = groups.entry(key).or_insert_with(|| UnitBuilder::new(path.clone()));
        let newest = builder.add_dir(path.clone())?;
        if builder.fingerprint.is_none_or(|t| newest >= t) {
            builder.fingerprint_signal = Some(path);
        }
        builder.fingerprint = Some(builder.fingerprint.map_or(newest, |t| t.max(newest)));
    }
    for entry in read_dir(&profile.join("build"))? {
        if !entry.file_type()?.is_dir() {
            continue;
        }
        let path = entry.path();
        let key = match unit_hash(&entry.file_name()) {
            Some(hash) => format!("hash:{hash}"),
            None => format!("build:{}", entry.file_name().to_string_lossy()),
        };
        let builder = groups.entry(key).or_insert_with(|| UnitBuilder::new(path.clone()));
        builder.add_dir(path)?;
    }
    for entry in read_dir(&profile.join("incremental"))? {
        if !entry.file_type()?.is_dir() {
            continue;
        }
        let path = entry.path();
        let key = format!("incremental:{}", entry.file_name().to_string_lossy());
        let builder = groups.entry(key).or_insert_with(|| UnitBuilder::new(path.clone()));
        builder.add_dir(path)?;
    }
    // Final artifacts at the profile root, always with the `.d` Cargo wrote
    // beside them: an unpaired file is not provably Cargo's and is left alone.
    let mut files: HashMap<std::ffi::OsString, PathBuf> = HashMap::new();
    for entry in read_dir(profile)? {
        let path = entry.path();
        let md = match fs::symlink_metadata(&path) {
            Ok(md) => md,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        };
        if md.is_dir() || protected(&entry.file_name()) {
            continue;
        }
        files.insert(entry.file_name(), path);
    }
    // The artifact's name differs from its dep-info: `libfoo.rlib` has
    // `libfoo.d`, so pair them by the name without Cargo's extensions.
    let mut artifacts: HashMap<String, Vec<PathBuf>> = HashMap::new();
    for (name, path) in &files {
        let text = name.to_string_lossy();
        if text.ends_with(".d") {
            continue;
        }
        artifacts.entry(artifact_stem(&text).to_string()).or_default().push(path.clone());
    }
    for (name, path) in &files {
        let Some(stem) = name.to_str().and_then(|name| name.strip_suffix(".d")) else { continue };
        let md = match fs::symlink_metadata(path) {
            Ok(md) => md,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        };
        let builder = groups.entry(format!("root:{stem}")).or_insert_with(|| UnitBuilder::new(path.clone()));
        for artifact in artifacts.get(stem).into_iter().flatten() {
            if let Ok(md) = fs::symlink_metadata(artifact) {
                builder.add_file(artifact.clone(), &md);
            }
        }
        builder.add_file(path.clone(), &md);
    }
    for (_, builder) in groups {
        units.push(builder.finish(Some(profile.to_path_buf())));
    }
    Ok(())
}

/// A file name without the extensions Cargo gives its outputs.
fn artifact_stem(name: &str) -> &str {
    let mut stem = name;
    while let Some((rest, extension)) = stem.rsplit_once('.') {
        if !ARTIFACT_EXTENSIONS.contains(&extension) {
            break;
        }
        stem = rest;
    }
    stem
}

/// Cargo's unit hash at the end of a file or directory name, when there is
/// one: the alphanumeric segment after the last `-` (16 hex digits with the
/// Cargo versions this knows, but the shape is what matters).
fn unit_hash(name: &OsStr) -> Option<&str> {
    let name = name.to_str()?;
    let (_, hash) = artifact_stem(name).rsplit_once('-')?;
    let hash_like = hash.len() >= 8 && hash.bytes().all(|b| b.is_ascii_alphanumeric()) && hash.bytes().any(|b| b.is_ascii_digit());
    hash_like.then_some(hash)
}

/// Whether Cargo owns `name` and a collection must never remove it.
fn protected(name: &OsStr) -> bool {
    let Some(name) = name.to_str() else { return true };
    name == CACHE_TAG
        || name == GC_STAMP
        || name == GC_LOCK
        || name.starts_with(".cargo-")
        || name.starts_with(".forge-")
}

/// The profile directories under `root`: those holding Cargo's `.cargo-lock`,
/// directly or under a target triple directory. Never inside `tmp/`, `doc/`
/// or `package/`.
fn profile_dirs(root: &Path) -> io::Result<Vec<PathBuf>> {
    let mut profiles = Vec::new();
    for entry in read_dir(root)? {
        let path = entry.path();
        let md = match fs::symlink_metadata(&path) {
            Ok(md) => md,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        };
        if !md.is_dir() {
            continue;
        }
        if path.join(CARGO_LOCK).is_file() {
            profiles.push(path);
            continue;
        }
        let name = entry.file_name();
        if ROOT_DIRS.iter().any(|dir| name.as_os_str() == OsStr::new(dir)) {
            continue;
        }
        // A target triple directory: its profile directories are one level down.
        for child in read_dir(&path)? {
            let p = child.path();
            let Ok(md) = fs::symlink_metadata(&p) else { continue };
            if md.is_dir() && p.join(CARGO_LOCK).is_file() {
                profiles.push(p);
            }
        }
    }
    profiles.sort();
    profiles.dedup();
    Ok(profiles)
}

/// `fs::read_dir`, with a missing directory as empty.
fn read_dir(dir: &Path) -> io::Result<Vec<fs::DirEntry>> {
    match fs::read_dir(dir) {
        Ok(entries) => entries.collect(),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(e),
    }
}

/// The newest file mtime under `path` (a directory's own mtime is not a build
/// signal), or `None` when it holds no files.
fn newest_under(path: &Path) -> io::Result<Option<SystemTime>> {
    let md = fs::symlink_metadata(path)?;
    if !md.is_dir() {
        return Ok(md.modified().ok());
    }
    let mut newest = None;
    let mut stack = vec![path.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let p = entry.path();
            let md = match fs::symlink_metadata(&p) {
                Ok(md) => md,
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(e) => return Err(e),
            };
            if md.is_dir() {
                stack.push(p);
            } else if let Ok(t) = md.modified() {
                newest = Some(newest.map_or(t, |n: SystemTime| n.max(t)));
            }
        }
    }
    Ok(newest)
}

/// Whether the unit's Cargo metadata is what it was at scan time: a build that
/// finished meanwhile refreshed it, and the unit must be kept.
fn unchanged(unit: &Unit) -> bool {
    match newest_under(&unit.signal) {
        Ok(Some(t)) => t == unit.modified,
        // An empty directory has no metadata but is safe to remove.
        Ok(None) => unit.modified == UNIX_EPOCH,
        Err(_) => false,
    }
}

/// Counts a unit as removed, for a dry run.
fn count(unit: &Unit, report: &mut GcReport) {
    report.files_removed += unit.file_count;
    report.bytes_freed += unit.bytes;
}

/// Removes one unit, counting what actually went.
fn remove(root: &Path, unit: &Unit, report: &mut GcReport) {
    let mut parents: Vec<PathBuf> = Vec::new();
    for (path, len) in &unit.files {
        if !path.starts_with(root) {
            report.problems.push(format!("{}: outside {}", path.display(), root.display()));
            continue;
        }
        match fs::remove_file(path) {
            Ok(()) => {
                report.files_removed += 1;
                report.bytes_freed += *len;
            }
            // Removed by a concurrent `cargo clean`: gone either way.
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                report.files_removed += 1;
                report.bytes_freed += *len;
            }
            Err(e) => report.problems.push(format!("{}: {e}", path.display())),
        }
        if let Some(parent) = path.parent() {
            parents.push(parent.to_path_buf());
        }
    }
    for dir in &unit.dirs {
        if !dir.starts_with(root) {
            report.problems.push(format!("{}: outside {}", dir.display(), root.display()));
            continue;
        }
        let (files, bytes) = match tree_stats(dir) {
            Ok(stats) => stats,
            Err(e) => {
                report.problems.push(format!("{}: {e}", dir.display()));
                continue;
            }
        };
        match fs::remove_dir_all(dir) {
            Ok(()) => {
                report.files_removed += files;
                report.bytes_freed += bytes;
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                report.files_removed += files;
                report.bytes_freed += bytes;
            }
            Err(e) => report.problems.push(format!("{}: {e}", dir.display())),
        }
        if let Some(parent) = dir.parent() {
            parents.push(parent.to_path_buf());
        }
    }
    for parent in parents {
        prune_empty(&parent, root);
    }
}

/// Files and bytes under `dir`, without following symbolic links.
fn tree_stats(dir: &Path) -> io::Result<(u64, u64)> {
    let mut files = 0;
    let mut bytes = 0;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let md = match fs::symlink_metadata(entry.path()) {
                Ok(md) => md,
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(e) => return Err(e),
            };
            if md.is_dir() {
                stack.push(entry.path());
            } else {
                files += 1;
                bytes += md.len();
            }
        }
    }
    Ok((files, bytes))
}

/// Removes the Cargo directories a collection emptied, never the profile
/// directory itself (it holds `.cargo-lock`).
fn prune_profile_dirs(profile: &Path) {
    for dir in ["deps", "examples", "build", ".fingerprint", "incremental"] {
        let _ = fs::remove_dir(profile.join(dir));
    }
}

/// Removes `dir` upwards while it is empty, never a profile directory (it
/// holds `.cargo-lock`) and never `root`.
fn prune_empty(dir: &Path, root: &Path) {
    let mut dir = dir;
    while dir != root && dir.starts_with(root) {
        if dir.join(CARGO_LOCK).exists() || fs::remove_dir(dir).is_err() {
            break;
        }
        match dir.parent() {
            Some(parent) => dir = parent,
            None => break,
        }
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

/// Takes a profile directory's Cargo lock, or returns `None` while a build
/// holds it. A profile that vanished needs no lock.
fn lock_profile(profile: &Path) -> io::Result<Option<Vec<fs::File>>> {
    let path = profile.join(CARGO_LOCK);
    let file = match fs::OpenOptions::new().read(true).write(true).open(&path) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Some(Vec::new())),
        Err(e) => return Err(e),
    };
    match file.try_lock() {
        Ok(()) => Ok(Some(vec![file])),
        Err(fs::TryLockError::WouldBlock) => Ok(None),
        Err(fs::TryLockError::Error(e)) => Err(e),
    }
}

/// Takes every profile directory's Cargo lock, for Cargo's root-level
/// directories that no single profile guards.
fn lock_all(profiles: &[PathBuf]) -> io::Result<Option<Vec<fs::File>>> {
    let mut locks = Vec::new();
    for profile in profiles {
        match lock_profile(profile)? {
            Some(mut held) => locks.append(&mut held),
            None => return Ok(None),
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
        GcOutcome::Collected(report) => {
            if report.busy {
                stamp.set_modified(SystemTime::now().checked_sub(AUTO_GC_INTERVAL).unwrap_or(UNIX_EPOCH))?;
            }
            if report.files_removed == 0 {
                Ok(if report.busy { AutoGc::Busy } else { AutoGc::WithinBudget })
            } else {
                Ok(AutoGc::Collected(report))
            }
        }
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

    /// A Cargo-shaped target directory: a profile holding Cargo's lock.
    fn target(name: &str) -> PathBuf {
        let dir = test_dir(name);
        fs::write(dir.join(CACHE_TAG), b"Signature: 8a477f597d28d172789f06886806bc55\n").unwrap();
        fs::create_dir_all(dir.join("debug")).unwrap();
        fs::write(dir.join("debug").join(CARGO_LOCK), b"").unwrap();
        dir
    }

    /// A file of `bytes` bytes, last modified `age` ago.
    fn aged(dir: &Path, name: &str, bytes: usize, age: Duration) -> PathBuf {
        let path = dir.join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, vec![b'x'; bytes]).unwrap();
        set_age(&path, age);
        path
    }

    fn set_age(path: &Path, age: Duration) {
        let then = SystemTime::now().checked_sub(age).unwrap();
        fs::File::options().write(true).open(path).unwrap().set_modified(then).unwrap();
    }

    /// A build unit with Cargo's naming: fingerprint, `.d`, artifact, build
    /// directory and incremental session sharing the unit hash.
    fn unit(dir: &Path, hash: &str, age: Duration, bytes: usize) -> PathBuf {
        let profile = dir.join("debug");
        let fingerprint = profile.join(".fingerprint").join(format!("pkg-{hash}"));
        fs::create_dir_all(&fingerprint).unwrap();
        let marker = fingerprint.join("lib-pkg");
        fs::write(&marker, b"fingerprint").unwrap();
        set_age(&marker, age);
        let artifact = aged(&profile, &format!("deps/libpkg-{hash}.rlib"), bytes, age);
        aged(&profile, &format!("deps/pkg-{hash}.d"), 8, age);
        let build = profile.join("build").join(format!("pkg-{hash}"));
        fs::create_dir_all(build.join("out")).unwrap();
        let output = build.join("out/output");
        fs::write(&output, vec![b'y'; 16]).unwrap();
        set_age(&output, age);
        let incremental = profile.join("incremental").join(format!("pkg-{hash}"));
        fs::create_dir_all(&incremental).unwrap();
        let session = incremental.join("session");
        fs::write(&session, b"inc").unwrap();
        set_age(&session, age);
        artifact
    }

    fn total(dir: &Path) -> u64 {
        let profiles = profile_dirs(dir).unwrap();
        scan(dir, &profiles).unwrap().iter().map(|u| u.bytes).sum()
    }

    #[test]
    fn a_build_unit_is_removed_whole_or_not_at_all() {
        let dir = target("target-gc-unit");
        let old = unit(&dir, "1111111111111111", Duration::from_secs(40 * 86400), 100);
        let fresh = unit(&dir, "2222222222222222", Duration::from_secs(86400), 100);
        let policy = GcPolicy { older_than: Some(DEFAULT_MAX_AGE), ..GcPolicy::default() };
        let GcOutcome::Collected(report) = gc(&dir, &policy).unwrap() else { panic!("busy") };
        assert!(!old.exists(), "the old artifact stays");
        assert!(!dir.join("debug/.fingerprint/pkg-1111111111111111").exists(), "the fingerprint stays");
        assert!(!dir.join("debug/build/pkg-1111111111111111").exists(), "the build directory stays");
        assert!(!dir.join("debug/deps/pkg-1111111111111111.d").exists(), "the dep-info stays");
        assert!(!dir.join("debug/incremental/pkg-1111111111111111").exists(), "the incremental session stays");
        assert!(fresh.exists(), "the fresh unit was removed");
        assert!(dir.join("debug/.fingerprint/pkg-2222222222222222").exists());
        assert_eq!(report.files_removed, 5);
        assert_eq!(report.files_kept, 5);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn eviction_follows_cargo_metadata_not_artifact_mtime() {
        let dir = target("target-gc-signal");
        // Old Cargo metadata, fresh artifact: Cargo will rebuild it as stale.
        let old_metadata = unit(&dir, "1111111111111111", Duration::from_secs(40 * 86400), 100);
        set_age(&old_metadata, Duration::from_secs(60));
        // Fresh Cargo metadata, old artifact: the unit is fresh.
        let fresh_metadata = unit(&dir, "2222222222222222", Duration::from_secs(60), 100);
        set_age(&fresh_metadata, Duration::from_secs(40 * 86400));
        let policy = GcPolicy { older_than: Some(DEFAULT_MAX_AGE), ..GcPolicy::default() };
        gc(&dir, &policy).unwrap();
        assert!(!old_metadata.exists(), "a unit with old metadata stays because its artifact is new");
        assert!(fresh_metadata.exists(), "a unit with fresh metadata was removed because its artifact is old");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_final_artifact_goes_with_its_dep_info() {
        let dir = target("target-gc-final");
        let artifact = aged(&dir, "debug/libdemo.rlib", 10, Duration::from_secs(40 * 86400));
        let dep_info = aged(&dir, "debug/libdemo.d", 10, Duration::from_secs(40 * 86400));
        let unpaired = aged(&dir, "debug/lone.rlib", 10, Duration::from_secs(40 * 86400));
        let policy = GcPolicy { all: true, ..GcPolicy::default() };
        gc(&dir, &policy).unwrap();
        assert!(!artifact.exists() && !dep_info.exists(), "a final artifact was left without its dep-info");
        assert!(unpaired.exists(), "an unpaired file was removed");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_non_cargo_subdirectory_inside_target_survives() {
        let dir = target("target-gc-foreign");
        let old = unit(&dir, "1111111111111111", Duration::from_secs(40 * 86400), 100);
        let notes = dir.join("debug/notes/keep.txt");
        fs::create_dir_all(notes.parent().unwrap()).unwrap();
        fs::write(&notes, b"mine").unwrap();
        let root_file = dir.join("my-notes.txt");
        fs::write(&root_file, b"mine").unwrap();
        let policy = GcPolicy { all: true, ..GcPolicy::default() };
        gc(&dir, &policy).unwrap();
        assert!(!old.exists());
        assert!(notes.exists(), "a non-Cargo subdirectory was removed");
        assert!(root_file.exists(), "a non-Cargo file was removed");
        assert!(!dir.join("debug/deps").exists(), "an emptied Cargo directory stays");
        assert!(dir.join("debug").join(CARGO_LOCK).exists(), "Cargo's lock was removed");
        assert!(dir.join(CACHE_TAG).exists(), "Cargo's cache tag was removed");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_directory_that_is_not_a_cargo_target_is_refused() {
        let dir = test_dir("target-gc-not-target");
        let file = aged(&dir, "debug/deps/libfoo-1111111111111111.rlib", 10, Duration::from_secs(40 * 86400));
        let policy = GcPolicy { all: true, ..GcPolicy::default() };
        let err = gc(&dir, &policy).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert!(file.exists(), "a non-target directory was pruned");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_symlinked_profile_cannot_point_the_collection_outside_the_target() {
        let dir = target("target-gc-symlink");
        let outside = test_dir("target-gc-symlink-outside");
        fs::write(outside.join(CARGO_LOCK), b"").unwrap();
        let victim = aged(&outside, "deps/libvictim-1111111111111111.rlib", 10, Duration::from_secs(40 * 86400));
        std::os::unix::fs::symlink(&outside, dir.join("debug").join("linked")).unwrap();
        let policy = GcPolicy { all: true, ..GcPolicy::default() };
        gc(&dir, &policy).unwrap();
        assert!(victim.exists(), "a symlink led the collection outside the target");
        fs::remove_dir_all(&dir).unwrap();
        fs::remove_dir_all(&outside).unwrap();
    }

    #[test]
    fn paths_are_compared_after_resolving_them() {
        let dir = test_dir("target-gc-paths");
        let target = dir.join("a/target");
        let store = dir.join("a/store");
        fs::create_dir_all(&store).unwrap();
        fs::create_dir_all(&target).unwrap();
        assert!(!path_within(&store, &target));
        // `a/target/../store` is inside `a` but not inside `a/target`.
        assert!(!path_within(&dir.join("a/target/../store"), &target));
        assert!(path_within(&dir.join("a/target/../store"), &dir.join("a")));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn markers_and_locks_are_never_removed() {
        let dir = target("target-gc-markers");
        let old = Duration::from_secs(40 * 86400);
        let kept = [
            aged(&dir, CACHE_TAG, 10, old),
            aged(&dir, "debug/.cargo-lock", 0, old),
            aged(&dir, GC_STAMP, 0, old),
            aged(&dir, GC_LOCK, 0, old),
        ];
        let gone = aged(&dir, "debug/deps/libold-1111111111111111.rlib", 10, old);
        let policy = GcPolicy { all: true, ..GcPolicy::default() };
        let GcOutcome::Collected(report) = gc(&dir, &policy).unwrap() else { panic!("busy") };
        assert!(kept.iter().all(|path| path.exists()), "a marker was removed");
        assert!(!gone.exists());
        assert_eq!(report.files_removed, 1);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn max_size_evicts_the_oldest_units_first() {
        let dir = target("target-gc-max-size");
        let a = aged(&dir, "debug/deps/a", 100, Duration::from_secs(40 * 86400));
        let b = aged(&dir, "debug/deps/b", 100, Duration::from_secs(20 * 86400));
        let c = aged(&dir, "debug/deps/c", 100, Duration::from_secs(10 * 86400));
        let d = aged(&dir, "debug/deps/d", 100, Duration::from_secs(86400));
        let policy = GcPolicy { max_bytes: Some(250), ..GcPolicy::default() };
        let GcOutcome::Collected(report) = gc(&dir, &policy).unwrap() else { panic!("busy") };
        assert!(!a.exists() && !b.exists(), "the oldest units stay");
        assert!(c.exists() && d.exists(), "a newer unit was removed");
        assert_eq!(report.bytes_freed, 200);
        assert!(total(&dir) <= 250);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn age_and_max_size_select_together() {
        let dir = target("target-gc-both");
        let old_small = aged(&dir, "debug/deps/old-small", 10, Duration::from_secs(40 * 86400));
        let new_big = aged(&dir, "debug/deps/new-big", 1000, Duration::from_secs(86400));
        let new_small = aged(&dir, "debug/deps/new-small", 10, Duration::from_secs(86400));
        let policy = GcPolicy { older_than: Some(DEFAULT_MAX_AGE), max_bytes: Some(500), ..GcPolicy::default() };
        gc(&dir, &policy).unwrap();
        assert!(!old_small.exists(), "an old unit stays");
        assert!(!new_big.exists(), "the budget did not evict the biggest remaining unit");
        assert!(new_small.exists());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_dry_run_removes_nothing_and_takes_no_build_lock() {
        let dir = target("target-gc-dry-run");
        let a = aged(&dir, "debug/deps/a", 10, Duration::from_secs(40 * 86400));
        let b = aged(&dir, "debug/deps/b", 10, Duration::from_secs(40 * 86400));
        let lock_path = dir.join("debug").join(CARGO_LOCK);
        let held = fs::File::options().read(true).write(true).open(&lock_path).unwrap();
        held.lock().unwrap();
        let policy = GcPolicy { all: true, dry_run: true, ..GcPolicy::default() };
        let GcOutcome::Collected(report) = gc(&dir, &policy).unwrap() else { panic!("busy") };
        drop(held);
        assert!(a.exists() && b.exists());
        assert_eq!(report.files_removed, 2);
        assert_eq!(report.bytes_freed, 20);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_busy_cargo_lock_leaves_the_directory_alone() {
        let dir = target("target-gc-busy");
        let file = aged(&dir, "debug/deps/libold-1111111111111111.rlib", 10, Duration::from_secs(40 * 86400));
        let lock_path = dir.join("debug").join(CARGO_LOCK);
        let held = fs::File::options().read(true).write(true).open(&lock_path).unwrap();
        held.lock().unwrap();
        let policy = GcPolicy { all: true, ..GcPolicy::default() };
        assert!(matches!(gc(&dir, &policy).unwrap(), GcOutcome::Busy));
        assert!(file.exists(), "pruned under a running build");
        drop(held);
        assert!(matches!(gc(&dir, &policy).unwrap(), GcOutcome::Collected(_)));
        assert!(!file.exists());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn auto_gc_collects_to_ninety_percent_then_waits_its_interval() {
        let dir = target("target-gc-auto");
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
        fs::remove_dir_all(&dir).unwrap();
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
