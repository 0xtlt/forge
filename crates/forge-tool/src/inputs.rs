//! Keep Cargo's local fingerprints sensitive to edits that preserve timestamps.
//!
//! The wrapper has the authoritative list of inputs *after* rustc returns.
//! Record a synthetic environment dependency on their contents, in the same
//! dep-info Cargo already consumes for Forge's configuration. Before the next
//! invocation only provide that variable if the inputs still hash to its name.
//! No changes to source dates, Cargo's private fingerprints or store keys.
//!
//! A variable that no later invocation can provide would compile its unit
//! again each time. A unit only gets one when its record is on disk, and
//! where Forge has no evidence, Cargo decides by date as it does alone.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::{front, hash, store};

const PREFIX: &str = "__FORGE_INPUT_";
const DIRECTORY: &str = "__FORGE_LOCAL_INPUTS";
/// The directory of the [`Run`]s, and the file that names the checkout.
const RUNS: &str = "runs";
const ROOT: &str = "root";
const LIMIT: u64 = 4 << 20;
/// One variable each, in the environment of every process of the build.
const MAX_UNITS: usize = if cfg!(windows) { 64 } else { 512 };
/// For one package: its profiles, targets and sets of features.
const MAX_RUNS: usize = 16;
const MAX_WATCHES: usize = 8192;
const MAX_WATCHED_BYTES: u64 = 128 << 20;
/// Before the hash of a file that changed while its script ran. It is equal
/// to no contents, so the script runs again.
const LATE: &str = "late:";

/// A compiled unit: its dep-info file, the variable it depends on, the files
/// it read, and for a build script its package and when its compiler started.
type Unit = (PathBuf, String, Vec<PathBuf>, Option<(String, SystemTime)>);

/// What a build script had to read when Cargo last ran it: its `OUT_DIR`, the
/// date Cargo compares the watches with, and each file with its own date.
type Run = (PathBuf, SystemTime, Vec<(PathBuf, SystemTime, String)>);

/// The date a file would get now. Linux stamps files with the time of its
/// last tick, milliseconds ago: a file written now would seem older than the
/// real time.
pub(crate) fn now() -> SystemTime {
    #[cfg(target_os = "linux")]
    {
        let mut time = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        // SAFETY: the pointer is to a valid timespec.
        if unsafe { libc::clock_gettime(libc::CLOCK_REALTIME_COARSE, &mut time) } == 0
            && let (Ok(secs), Ok(nanos)) = (u64::try_from(time.tv_sec), u32::try_from(time.tv_nsec))
        {
            return UNIX_EPOCH + Duration::new(secs, nanos);
        }
    }
    let tick = if cfg!(target_os = "macos") { Duration::ZERO } else { Duration::from_millis(20) };
    SystemTime::now() - tick
}

/// Was a file stamped before `at`, the date of another file or [`now`]? No
/// margin is needed between dates of one clock, except where a filesystem
/// only keeps whole seconds.
fn before(stamp: SystemTime, at: SystemTime) -> bool {
    let whole = stamp.duration_since(UNIX_EPOCH).is_ok_and(|d| d.subsec_nanos() == 0);
    stamp + if whole { Duration::from_secs(2) } else { Duration::ZERO } < at
}

fn unchanged_since(md: &fs::Metadata, at: SystemTime) -> bool {
    store::changed(md).is_some_and(|changed| before(changed, at))
}

fn directory(root: &Path) -> PathBuf {
    let root = root.canonicalize().unwrap_or_else(|_| root.to_owned());
    store::forge_home().join("cache").join("inputs-v1").join(name_of(&root))
}

fn name_of(path: &Path) -> String {
    hash::hex_of(path.as_os_str().as_encoded_bytes())
}

pub(crate) fn digest(path: &Path) -> Option<blake3::Hash> {
    checked_digest(path, None)
}

fn checked_digest(path: &Path, expected: Option<store::FileIdentity>) -> Option<blake3::Hash> {
    let file = store::open_nonblocking(path, expected.is_some()).ok()?;
    let id = store::FileIdentity::from_file(&file)?;
    if expected.is_some_and(|expected| id != expected) {
        return None;
    }
    let mut hasher = blake3::Hasher::new();
    hasher.update_reader(&file).ok()?;
    (store::FileIdentity::from_path(path)? == id).then(|| hasher.finalize())
}

/// A hint shared by units and build-script watches in this checkout. Only
/// content digests ever enter the variable that Cargo consumes. A writer
/// losing a race to publish the hint merely leaves more files to hash.
struct Digests {
    started: SystemTime,
    previous: HashMap<String, blake3::Hash>,
    added: Mutex<HashMap<String, blake3::Hash>>,
}

const DIGESTS: &str = "digests-v1";
const MAX_DIGESTS: usize = 2 * MAX_WATCHES;

impl Digests {
    fn load(dir: &Path) -> Self {
        let started = now();
        let mut previous = HashMap::new();
        if let Some(bytes) = read(&dir.join(DIGESTS))
            && let Ok(text) = std::str::from_utf8(&bytes)
            && let Some((check, rows)) = text.split_once('\n')
            && hash::matches(rows.as_bytes(), check)
        {
            for row in rows.lines().take(MAX_DIGESTS) {
                if let Some((key, value)) = row.split_once('\t')
                    && let Ok(digest) = blake3::Hash::from_hex(value)
                {
                    previous.insert(key.to_owned(), digest);
                }
            }
        }
        Self {
            started,
            previous,
            added: Mutex::default(),
        }
    }

    fn eligible(id: &store::FileIdentity, at: SystemTime) -> bool {
        // Whole seconds and even microsecond-aligned stamps can come
        // from rounded clocks. Never seed the memo within the write tick.
        cfg!(unix)
            && id.ino != 0
            && id.dev != 0
            && id.ctime_nsec % 1000 != 0
            && id.mtime_nsec % 1000 != 0
            && id.settled(at)
    }

    fn get(&self, path: &Path) -> Option<(SystemTime, blake3::Hash)> {
        let md = fs::symlink_metadata(path).ok()?;
        let Some(id) = store::FileIdentity::from_path_with_metadata(path, &md).filter(|id| {
            md.is_file()
                && md.modified().is_ok_and(|at| before(at, self.started))
                && Self::eligible(id, self.started)
        }) else {
            // Follow links only for the content read, never to seed the memo.
            return Some((fs::metadata(path).ok()?.modified().ok()?, digest(path)?));
        };
        let date = md.modified().ok()?;
        let key = id.stamp_string();
        let cached = self
            .previous
            .get(&key)
            .copied()
            .or_else(|| self.added.lock().ok()?.get(&key).copied());
        if let Some(value) = cached {
            // A concurrent replacement must not inherit the previous
            // file's memo entry, even if it restores its mtime.
            let after = fs::symlink_metadata(path).ok()?;
            if !after.is_file() || store::FileIdentity::from_path_with_metadata(path, &after)? != id
            {
                return None;
            }
            return Some((date, value));
        }
        let value = checked_digest(path, Some(id))?;
        let mut added = self.added.lock().ok()?;
        if added.len() < MAX_DIGESTS {
            added.insert(key, value);
        }
        Some((date, value))
    }

    fn publish(self, dir: &Path) {
        let Ok(added) = self.added.into_inner() else {
            return;
        };
        if added.is_empty() {
            return;
        }
        use std::fmt::Write as _;
        let mut rows = String::new();
        for (key, value) in added.into_iter().chain(self.previous).take(MAX_DIGESTS) {
            let _ = writeln!(rows, "{key}\t{value}");
        }
        let text = format!("{}\n{rows}", hash::hex_of(rows.as_bytes()));
        if text.len() as u64 <= LIMIT {
            let _ = front::write_cache_atomic(&dir.join(DIGESTS), &text);
        }
    }
}

fn variable(dep: &Path, files: &[PathBuf]) -> Option<String> {
    variable_with(dep, files, digest)
}

fn variable_with(
    dep: &Path,
    files: &[PathBuf],
    digest: impl Fn(&Path) -> Option<blake3::Hash>,
) -> Option<String> {
    let mut h = hash::Hasher::derive_key("forge local dep-info inputs v1");
    h.field(dep.as_os_str().as_encoded_bytes());
    for path in files {
        h.field(path.as_os_str().as_encoded_bytes());
        h.field(digest(path)?.as_bytes());
    }
    Some(format!("{PREFIX}{}", h.hex()))
}

/// The directory of records and the package, for a unit the user can edit.
fn local(dep: &Path) -> Option<(PathBuf, PathBuf)> {
    let dir = PathBuf::from(std::env::var_os(DIRECTORY)?);
    let manifest = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR")?);
    // A build script may invoke rustc inside its own OUT_DIR. Cargo
    // never consumes that probe's dep-info. A target-specific marker
    // there would change the generated inputs of the parent package.
    if std::env::var_os("OUT_DIR").is_some_and(|out| dep.starts_with(out)) {
        return None;
    }
    let cargo = crate::audit::cargo_home();
    let editable = !manifest.starts_with(cargo.join("registry")) && !manifest.starts_with(cargo.join("git"));
    editable.then_some((dir, manifest))
}

/// The variable that the unit of `dep` depends on, once its record is saved.
pub(crate) fn record(dep: &Path, text: &str, started: SystemTime, script: bool) -> Option<String> {
    let (dir, manifest) = local(dep)?;
    let cwd = std::env::current_dir().ok()?;
    let dep = cwd.join(dep);
    let mut files: Vec<_> = crate::wrapper::parse_depinfo(text).0.iter().map(|p| cwd.join(p.as_ref())).collect();
    // A macro may name a directory. Cargo has its date.
    files.retain(|p| p.is_file());
    let file = dir.join(name_of(&dep));
    if files.is_empty() || !has_room(&dir, &file) {
        return None;
    }
    let name = variable(&dep, &files)?;
    // The build script had finished before the compiler started, even if both
    // have the same date.
    let out = std::env::var_os("OUT_DIR").filter(|_| !script).map(PathBuf::from);
    let known = |p: &PathBuf| {
        out.as_ref().is_some_and(|out| p.starts_with(out)) || fs::metadata(p).is_ok_and(|md| unchanged_since(&md, started))
    };
    if !files.iter().all(known) {
        // What the compiler read is unknown. Compile the unit once more.
        return Some(format!("{PREFIX}RECHECK"));
    }
    let unit: Unit = (dep, name, files, script.then(|| (name_of(&manifest), started)));
    save(&file, serde_json::to_string(&unit))?;
    Some(unit.1)
}

fn save(file: &Path, text: serde_json::Result<String>) -> Option<()> {
    let text = text.ok().filter(|text| text.len() as u64 <= LIMIT)?;
    front::write_cache_atomic(file, &text).ok()
}

fn records(dir: &Path) -> Vec<PathBuf> {
    let entries = fs::read_dir(dir).into_iter().flatten().flatten();
    entries.filter(|e| e.file_name().to_str().is_some_and(store::valid_blob_id)).map(|e| e.path()).collect()
}

/// [`configure`] provides every variable, so the number is bounded here.
fn has_room(dir: &Path, file: &Path) -> bool {
    file.is_file() || records(dir).len() < MAX_UNITS
}

fn read(path: &Path) -> Option<Vec<u8>> {
    let mut data = Vec::new();
    store::open_regular(path).ok()?.take(LIMIT + 1).read_to_end(&mut data).ok()?;
    (data.len() as u64 <= LIMIT).then_some(data)
}

fn read_unit(path: &Path) -> Option<Unit> {
    serde_json::from_slice(&read(path)?).ok()
}

fn read_run(path: &Path) -> Option<Run> {
    serde_json::from_slice(&read(path)?).ok()
}

/// `work` on every item, on a few threads. Results are in order.
fn each<T: Sync, R: Send>(items: &[T], work: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let run = |part: &[T]| part.iter().map(&work).collect::<Vec<_>>();
    let mut chunks = items.chunks(items.len().div_ceil(4).max(1));
    std::thread::scope(|s| {
        let first = chunks.next().unwrap_or_default();
        let helpers: Vec<_> = chunks.map(|part| s.spawn(move || run(part))).collect();
        let mut all = run(first);
        for helper in helpers {
            all.extend(helper.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)));
        }
        all
    })
}

/// Provide the variables whose files still have the same contents. Without a
/// checkout, the units of this invocation are not followed.
pub(crate) fn configure(cmd: &mut Command, root: Option<&Path>, profiles: Option<&[PathBuf]>) {
    for (name, _) in std::env::vars_os() {
        if name.as_encoded_bytes().starts_with(PREFIX.as_bytes()) {
            cmd.env_remove(name);
        }
    }
    let Some(root) = root else {
        cmd.env_remove(DIRECTORY);
        return;
    };
    let dir = directory(root);
    cmd.env(DIRECTORY, &dir);
    if !dir.is_dir() {
        forget_missing_checkouts(&dir);
        if let Some(root) = root.canonicalize().ok().as_deref().and_then(Path::to_str) {
            let _ = front::write_cache_atomic(&dir.join(ROOT), root);
        }
        return;
    }
    for name in provided_for(&dir, profiles) {
        cmd.env(name, "1");
    }
}

#[cfg(test)]
fn provided(dir: &Path) -> Vec<String> {
    provided_for(dir, None)
}

// The caller includes the host profile when cross-compiling. With an
// unresolved target or an ambiguous path, inspect every candidate.
fn relevant(path: &Path, profiles: Option<&[PathBuf]>) -> bool {
    profiles.is_none_or(|dirs| {
        dirs.is_empty()
            || dirs.iter().any(|dir| path.starts_with(dir))
            || path
                .canonicalize()
                .ok()
                .is_none_or(|real| dirs.iter().any(|dir| real.starts_with(dir)))
    })
}

fn provided_for(dir: &Path, profiles: Option<&[PathBuf]>) -> Vec<String> {
    let profiles = profiles.and_then(|dirs| {
        dirs.iter()
            .map(|dir| dir.canonicalize().ok())
            .collect::<Option<Vec<_>>>()
    });
    let profiles = profiles.as_deref();
    let digests = Digests::load(dir);
    let files = records(dir);
    let full = files.len() >= MAX_UNITS;
    let units = each(&files, |file| {
        // Cargo removed the unit, or its target directory is gone.
        let unit = read_unit(file).filter(|(dep, ..)| dep.is_file());
        if unit
            .as_ref()
            .is_some_and(|(dep, ..)| !relevant(dep, profiles))
        {
            return None;
        }
        let current = unit.as_ref().is_some_and(|(dep, name, files, _)| {
            variable_with(dep, files, |path| Some(digests.get(path)?.1)).as_ref() == Some(name)
        });
        // A unit that changed is compiled again with or without its record.
        if unit.is_none() || full && !current {
            let _ = fs::remove_file(file);
        }
        unit.filter(|_| current)
    });
    let units: Vec<Unit> = units.into_iter().flatten().collect();
    let scripts: BTreeSet<_> = units.iter().filter_map(|(.., script)| Some(&script.as_ref()?.0)).collect();
    let changed = changed_runs(dir, &scripts, profiles, &digests);
    digests.publish(dir);
    let current = |(.., script): &Unit| {
        script.as_ref().is_none_or(|(package, started)| {
            // Cargo itself runs a script again after compiling it. Only a
            // later run can be one of this script.
            !changed.get(package).is_some_and(|runs| runs.iter().any(|&at| !before(at, *started)))
        })
    };
    units.into_iter().filter(current).map(|(_, name, ..)| name).collect()
}

/// When the scripts of each package ran whose files have changed since in a
/// way that Cargo cannot see. It compares the date of a watched file with the
/// one of the run, and never looks at a generated file.
fn changed_runs(
    dir: &Path,
    packages: &BTreeSet<&String>,
    profiles: Option<&[PathBuf]>,
    digests: &Digests,
) -> BTreeMap<String, Vec<SystemTime>> {
    let mut runs = Vec::new();
    for &package in packages {
        for file in records(&dir.join(RUNS).join(package)) {
            let Some(run) = read_run(&file).filter(|(out, ..)| out.is_dir()) else {
                let _ = fs::remove_file(file);
                continue;
            };
            if !relevant(&run.0, profiles) {
                continue;
            }
            // Another run came later and left no evidence.
            if transcript(&run.0).is_some_and(|(_, at)| at == run.1) {
                runs.push((package, run));
            }
        }
    }
    // The runs of a package mostly read the same files.
    let paths: BTreeSet<_> = runs.iter().flat_map(|(_, run)| run.2.iter().map(|(path, ..)| path)).collect();
    let paths: Vec<_> = paths.into_iter().collect();
    let state = |path: &&PathBuf| digests.get(path).map(|(date, hash)| (date, hash.to_hex()));
    let now: BTreeMap<_, _> = paths.iter().copied().zip(each(&paths, state)).collect();
    let mut changed: BTreeMap<String, Vec<SystemTime>> = BTreeMap::new();
    for (package, (_, at, files)) in &runs {
        let differs = |(path, date, hash): &(PathBuf, SystemTime, String)| {
            now[path]
                .as_ref()
                .is_none_or(|(new, text)| text.as_str() != hash && (new == date || new <= at))
        };
        if files.iter().any(differs) {
            changed.entry((*package).clone()).or_default().push(*at);
        }
    }
    changed
}

/// What the script printed, in either layout of the target directory, and
/// the date that Cargo gave this file: when the script started.
pub(crate) fn transcript(out: &Path) -> Option<(PathBuf, SystemTime)> {
    let unit = out.parent()?;
    let path = [unit.join("run/stdout"), unit.join("output")].into_iter().find(|p| p.is_file())?;
    let at = fs::metadata(&path).ok()?.modified().ok()?;
    Some((path, at))
}

/// Cargo only knows a build script's watches after running it, and does not
/// tell. The next compiler for the package, whatever it is for and whether it
/// succeeds or not, sees OUT_DIR and the completed transcript.
pub(crate) fn witness(dep: &Path) -> Option<()> {
    let out = PathBuf::from(std::env::var_os("OUT_DIR")?);
    let (dir, manifest) = local(dep)?;
    save_run(&dir, &manifest, out)
}

fn save_run(dir: &Path, manifest: &Path, out: PathBuf) -> Option<()> {
    let (text, at) = transcript(&out)?;
    let runs = dir.join(RUNS).join(name_of(manifest));
    let file = runs.join(name_of(&out));
    let previous = read_run(&file);
    if previous.as_ref().is_some_and(|(_, seen, _)| *seen == at) {
        return Some(());
    }
    let text = fs::read(text).ok()?;
    let mut files = watched(manifest, &out, std::str::from_utf8(&text).ok()?, at);
    // A script may change a file at each run without writing to it, as
    // `chmod` does. What two runs in a row left there, the second one read.
    let late: BTreeMap<_, _> = previous.iter().flat_map(|(.., files)| files).map(|(path, _, hash)| (path, hash)).collect();
    for (path, _, hash) in &mut files {
        if hash.starts_with(LATE) && late.get(path) == Some(&&*hash) {
            hash.drain(..LATE.len());
        }
    }
    let run: Run = (out, at, files);
    save(&file, serde_json::to_string(&run))?;
    let mut old = records(&runs);
    if old.len() > MAX_RUNS {
        old.sort_by_cached_key(|path| std::cmp::Reverse(fs::metadata(path).and_then(|md| md.modified()).ok()));
        for path in &old[MAX_RUNS..] {
            let _ = fs::remove_file(path);
        }
    }
    Some(())
}

/// The generated files and those the script watches, as Cargo understands
/// its output. Each file stands on its own: what is too large, unreadable or
/// in a directory behind a link is left out, and Cargo has its date.
fn watched(manifest: &Path, out: &Path, text: &str, at: SystemTime) -> Vec<(PathBuf, SystemTime, String)> {
    let mut paths = vec![out.to_owned()];
    let mut whole_package = true;
    for line in text.lines() {
        let Some(line) = line.trim().strip_prefix("cargo:") else { continue };
        let line = line.strip_prefix(':').unwrap_or(line);
        if let Some(path) = line.strip_prefix("rerun-if-changed=") {
            whole_package = false;
            paths.push(manifest.join(path));
        } else if line.starts_with("rerun-if-env-changed=") {
            whole_package = false;
        }
    }
    if whole_package {
        paths.push(manifest.to_owned());
    }
    let mut remaining = MAX_WATCHED_BYTES;
    let mut files = Vec::new();
    for _ in 0..MAX_WATCHES {
        let Some(path) = paths.pop() else { break };
        let Ok(md) = fs::metadata(&path) else { continue };
        if md.is_file() {
            let (Ok(date), Some(left)) = (md.modified(), remaining.checked_sub(md.len())) else { continue };
            remaining = left;
            // Written since the script started, but with an older date: no
            // later contents may count as what the script has read.
            let late = !path.starts_with(out) && date <= at && !unchanged_since(&md, at);
            let mark = if late { LATE } else { "" };
            files.extend(digest(&path).map(|hash| (path, date, format!("{mark}{hash}"))));
        } else if md.is_dir() && !fs::symlink_metadata(&path).is_ok_and(|md| md.is_symlink()) {
            let target = whole_package && !path.starts_with(out)
                && (path == manifest.join(".git") || path == manifest.join("target") || path.join("CACHEDIR.TAG").exists());
            if !target {
                let room = MAX_WATCHES.saturating_sub(paths.len());
                paths.extend(fs::read_dir(&path).into_iter().flatten().flatten().take(room).map(|e| e.path()));
            }
        }
    }
    files
}

/// Each new checkout of a workspace adds a directory of records.
fn forget_missing_checkouts(dir: &Path) {
    for entry in dir.parent().and_then(|all| fs::read_dir(all).ok()).into_iter().flatten().flatten() {
        let path = entry.path();
        if fs::read_to_string(path.join(ROOT)).is_ok_and(|root| !Path::new(&root).exists()) {
            let _ = fs::remove_dir_all(path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::private_tmp::PrivateDir;

    fn write(path: &Path, text: &str, date: SystemTime) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
        fs::File::options().write(true).open(path).unwrap().set_modified(date).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn native_regression_local_inputs_are_content_checked_before_memoization() {
        use std::os::unix::fs::symlink;
        let tmp = PrivateDir::new("memo").unwrap();
        let dir = tmp.path().join("records");
        let dep = tmp.path().join("debug/unit.d");
        let source = tmp.path().join("source");
        let old = SystemTime::now() - Duration::from_secs(60);
        write(&dep, "", old);
        write(&source, "old", old);
        let expected = save_unit(&dir, &dep, std::slice::from_ref(&source), None);
        let fresh = || provided(&dir) == [expected.as_str()];
        assert!(fresh());
        // Move beyond both the current filesystem tick and the settle margin.
        std::thread::sleep(Duration::from_millis(55));
        assert!(fresh());
        let meta = fs::symlink_metadata(&source).unwrap();
        let stamp = store::FileIdentity::from_metadata(&meta).unwrap();
        let fine = stamp.ctime_nsec % 1000 != 0 && stamp.mtime_nsec % 1000 != 0;
        if fine {
            assert!(dir.join("digests-v1").is_file(), "missing reusable digest");
        }
        write(&source, "new", old);
        assert!(!fresh());
        write(&source, "old", old);
        assert!(fresh());
        let other = tmp.path().join("other");
        write(&other, "new", old);
        fs::rename(&other, &source).unwrap();
        assert!(!fresh());
        fs::remove_file(&source).unwrap();
        write(&other, "old", old);
        symlink(&other, &source).unwrap();
        assert!(fresh());
        write(&other, "new", old);
        assert!(!fresh());
        fs::write(dir.join("digests-v1"), b"truncated\n").unwrap();
        assert!(!fresh());
    }

    #[test]
    fn only_selected_profiles_and_their_host_units_are_provided() {
        let tmp = PrivateDir::new("profiles").unwrap();
        let dir = tmp.path().join("records");
        let roots =
            ["debug", "target-a/debug", "target-b/debug", "release"].map(|p| tmp.path().join(p));
        let source = tmp.path().join("source");
        let at = SystemTime::now();
        write(&source, "a", at);
        let mut names = Vec::new();
        for root in &roots {
            let dep = root.join("deps/test.d");
            write(&dep, "", at);
            names.push(save_unit(&dir, &dep, std::slice::from_ref(&source), None));
        }
        let mut selected = provided_for(&dir, Some(&roots[..2]));
        selected.sort();
        names[..2].sort();
        assert_eq!(selected, names[..2]);
        assert_eq!(provided_for(&dir, Some(&roots[2..3])), names[2..3]);
        assert_eq!(provided(&dir).len(), 4);
        assert_eq!(records(&dir).len(), 4);
    }

    #[cfg(unix)]
    #[test]
    fn rounded_and_recent_identities_never_supply_cached_contents() {
        let mut id = store::FileIdentity {
            dev: 1,
            ino: 2,
            len: 3,
            mtime: 1,
            mtime_nsec: 123456789,
            ctime: 1,
            ctime_nsec: 123456789,
        };
        let later = UNIX_EPOCH + Duration::from_secs(10);
        assert!(Digests::eligible(&id, later));
        let changed = UNIX_EPOCH + Duration::from_nanos(1_123_456_789);
        assert!(!Digests::eligible(&id, changed));
        if !cfg!(target_os = "macos") {
            assert!(!Digests::eligible(&id, changed + Duration::from_nanos(1)));
        }
        // A whole-second timestamp needs a margin even on macOS.
        let rounded = store::FileIdentity { ctime_nsec: 0, mtime_nsec: 0, ..id };
        assert!(!rounded.settled(UNIX_EPOCH + Duration::from_nanos(1_000_000_001)));
        for rounded in [0, 1000, 123000000] {
            id.ctime_nsec = rounded;
            assert!(!Digests::eligible(&id, later));
        }
    }

    fn save_unit(dir: &Path, dep: &Path, files: &[PathBuf], script: Option<(String, SystemTime)>) -> String {
        let name = variable(dep, files).unwrap();
        let unit: Unit = (dep.to_owned(), name.clone(), files.to_vec(), script);
        save(&dir.join(name_of(dep)), serde_json::to_string(&unit)).unwrap();
        name
    }

    /// A variable that is recorded is also provided, whatever their number.
    #[test]
    fn a_unit_beyond_the_limit_is_left_to_cargo() {
        let tmp = PrivateDir::new("units").unwrap();
        let (dir, now) = (tmp.path().join("records"), SystemTime::now());
        let dep = |i: usize| tmp.path().join(format!("{i}.d"));
        let source = |i: usize| tmp.path().join(format!("{i}.rs"));
        let mut names = Vec::new();
        for i in 0..MAX_UNITS {
            assert!(has_room(&dir, &dir.join(name_of(&dep(i)))));
            write(&dep(i), "", now);
            write(&source(i), "one", now);
            names.push(save_unit(&dir, &dep(i), &[source(i)], None));
        }
        let another = dir.join(name_of(&dep(MAX_UNITS)));
        assert!(!has_room(&dir, &another));
        assert!(has_room(&dir, &dir.join(name_of(&dep(0)))));
        let provided_now = || {
            let mut all = provided(&dir);
            all.sort_unstable();
            all
        };
        names.sort_unstable();
        assert_eq!(provided_now(), names);
        // One that changed makes room, as does one that Cargo removed.
        write(&source(0), "two", now);
        assert_eq!(provided_now().len(), MAX_UNITS - 1);
        assert!(has_room(&dir, &another));
        fs::remove_file(dep(1)).unwrap();
        assert_eq!(provided_now().len(), MAX_UNITS - 2);
        assert_eq!(records(&dir).len(), MAX_UNITS - 2);
        // Without need, a changed unit stays: its old contents may return.
        write(&source(2), "two", now);
        assert_eq!(provided_now().len(), MAX_UNITS - 3);
        write(&source(2), "one", now);
        assert_eq!(provided_now().len(), MAX_UNITS - 2);
    }

    /// Both layouts, a build for this machine and one for a target.
    #[test]
    fn only_a_change_that_cargo_cannot_see_runs_a_script_again() {
        for (out, output) in [
            ("target/debug/build/demo-0123/out", "target/debug/build/demo-0123/output"),
            ("target/debug/build/demo/0123/out", "target/debug/build/demo/0123/run/stdout"),
            ("target/x86_64-pc-windows-msvc/debug/build/demo-0123/out", "target/x86_64-pc-windows-msvc/debug/build/demo-0123/output"),
        ] {
            let tmp = PrivateDir::new("runs").unwrap();
            let (dir, manifest) = (tmp.path().join("records"), tmp.path().join("package"));
            let (out, output) = (manifest.join(out), manifest.join(output));
            let (watched, generated) = (manifest.join("watched"), out.join("generated"));
            let hour = |n: u64| SystemTime::now() + Duration::from_secs(3600 * n) - Duration::from_secs(36000);
            let (compiled, ran) = (hour(5), SystemTime::now() + Duration::from_secs(60));
            write(&watched, "one", hour(3));
            write(&generated, "one", ran);
            write(&output, "cargo::rerun-if-changed=watched\n", ran);
            let dep = tmp.path().join("script.d");
            let source = manifest.join("build.rs");
            write(&dep, "", compiled);
            write(&source, "", hour(2));
            let name = save_unit(&dir, &dep, std::slice::from_ref(&source), Some((name_of(&manifest), compiled)));
            // Without evidence, Cargo decides.
            assert_eq!(provided(&dir), [name.as_str()]);
            save_run(&dir, &manifest, out.clone()).unwrap();
            let fresh = || provided(&dir) == [name.as_str()];
            assert!(fresh());
            write(&watched, "two", hour(3));
            assert!(!fresh(), "the same date");
            write(&watched, "two", hour(1));
            assert!(!fresh(), "an older date");
            write(&watched, "two", ran + Duration::from_secs(60));
            assert!(fresh(), "a newer date");
            write(&watched, "one", hour(3));
            assert!(fresh());
            write(&generated, "two", ran);
            assert!(!fresh(), "a generated file");
            write(&generated, "two", ran + Duration::from_secs(60));
            assert!(fresh(), "a generated file with another date");
            // The same evidence does not count for a script compiled later:
            // Cargo runs that one in any case.
            write(&generated, "two", ran);
            save_unit(&dir, &dep, std::slice::from_ref(&source), Some((name_of(&manifest), ran + Duration::from_secs(1))));
            assert!(fresh());
            save_unit(&dir, &dep, &[source], Some((name_of(&manifest), compiled)));
            assert!(!fresh());
            // Nor does the evidence of an earlier run.
            write(&output, "cargo::rerun-if-changed=watched\n", ran + Duration::from_secs(1));
            assert!(fresh());
            fs::remove_dir_all(&out).unwrap();
            assert!(fresh());
            assert!(records(&dir.join(RUNS).join(name_of(&manifest))).is_empty());
        }
    }

    /// The date of the file is older than each run, and its change time is not.
    #[cfg(unix)]
    #[test]
    fn contents_that_two_runs_in_a_row_leave_were_read_by_the_second() {
        let tmp = PrivateDir::new("late").unwrap();
        let (dir, manifest) = (tmp.path().join("records"), tmp.path().join("package"));
        let out = manifest.join("target/debug/build/demo-0123/out");
        fs::create_dir_all(&out).unwrap();
        let watched = manifest.join("watched");
        let hour = |n: u64| SystemTime::now() + Duration::from_secs(3600 * n) - Duration::from_secs(36000);
        let known_after_run = |n: u64, text: &str| {
            write(&watched, text, hour(1));
            write(&out.with_file_name("output"), "cargo::rerun-if-changed=watched\n", hour(n));
            save_run(&dir, &manifest, out.clone()).unwrap();
            let (.., files) = read_run(&dir.join(RUNS).join(name_of(&manifest)).join(name_of(&out))).unwrap();
            let (.., hash) = files.into_iter().find(|(path, ..)| *path == watched).unwrap();
            hash == digest(&watched).unwrap().to_hex().as_str()
        };
        assert!(!known_after_run(2, "one"));
        assert!(known_after_run(3, "one"));
        // Edited during one run, and once more during the next one.
        assert!(!known_after_run(4, "two"));
        assert!(!known_after_run(5, "six"));
        assert!(known_after_run(6, "six"));
    }

    #[test]
    fn records_of_missing_checkouts_and_old_runs_are_removed() {
        let tmp = PrivateDir::new("forget").unwrap();
        let all = tmp.path().join("inputs");
        let record = |name: &str, root: &Path| write(&all.join(name).join(ROOT), root.to_str().unwrap(), SystemTime::now());
        record("here", tmp.path());
        record("gone", &tmp.path().join("gone"));
        forget_missing_checkouts(&all.join("new"));
        assert!(all.join("here").is_dir() && !all.join("gone").exists());

        let manifest = tmp.path().join("package");
        for i in 0..MAX_RUNS + 3 {
            let out = manifest.join(format!("target/debug/build/demo-{i}/out"));
            write(&out.join("generated"), "", SystemTime::now());
            write(&out.with_file_name("output"), "", SystemTime::now());
            save_run(&all, &manifest, out).unwrap();
        }
        assert_eq!(records(&all.join(RUNS).join(name_of(&manifest))).len(), MAX_RUNS);
    }
}
