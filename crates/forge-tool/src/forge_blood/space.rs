//! What the states of `reuse.rs` may take together, and which one goes first.
//!
//! One takes from 13 MB for a small package to 700 MB for an application in a
//! large workspace, for each directory `forge blood` runs in.
//! `store.max_size` bounds them like every other store, on their own. Without
//! it, the limit is [`DEFAULT_LIMIT`]. A configuration that cannot be read may
//! have a higher one: nothing goes for its size then.
//!
//! A build applies the limit before it starts a state, and at its end when
//! its own size is unknown or [`AUTO_GC_INTERVAL`] old. A state has thousands
//! of files: walking them would show in a build with nothing to do. The lock
//! file of a state remembers its size, so no build walks those of others. The
//! first compiler job of a build makes it unknown, see [`grows`].
//!
//! A state that a build or its program holds stays, and so does anything
//! Forge did not put there. Beside those in use, a build also leaves the last
//! one used if it fits alone. No symbolic link is followed.
use super::reuse::{self, FILES, KEPT, LOCK, SLOTS, UNUSED};
use crate::ir_front_end::caught_signal;
use crate::private_tmp::random_u128;
use crate::store::{self, AUTO_GC_INTERVAL, GcOpts, auto_gc_target, human};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{
    self,
    ErrorKind::{QuotaExceeded, StorageFull},
};
use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::Once;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Also what Blood gives the host-wide cache that Forge turns off.
const DEFAULT_LIMIT: u64 = 10 << 30;
/// How long a build waits for another one that chooses what to evict. Neither
/// deletes anything meanwhile.
const PATIENCE: Duration = Duration::from_secs(2);
/// The start of the names that parts of evicted states get before they are
/// deleted.
const EVICTED: &str = "forge-evicted-";

/// A database that the next build in its directory can use.
struct Entry {
    dir: PathBuf,
    used: SystemTime,
    bytes: u64,
}

#[derive(Default)]
struct Entries {
    states: Vec<Entry>,
    /// What an eviction left in place of a state, as it was killed or the system
    /// refused. A build that starts there also looks like this.
    remains: Vec<PathBuf>,
    /// What evictions moved out of states and did not delete.
    trash: Vec<PathBuf>,
}

#[derive(Default, Debug)]
pub(crate) struct Report {
    pub(crate) removed: u64,
    /// Without what is still there of those removed.
    pub(crate) freed: u64,
    pub(crate) kept: u64,
    /// With that, and what earlier evictions left.
    pub(crate) left: u64,
    /// Kept only because a build or its program holds them.
    pub(crate) busy: u64,
    /// What the system did not let it delete, and why. Each collection tries
    /// again.
    pub(crate) stuck: Option<(u64, io::Error)>,
    evicted: Vec<PathBuf>,
}

/// `None` if the configuration may have one that cannot be read, which it says
/// once.
pub(crate) fn limit() -> Option<u64> {
    static SAID: Once = Once::new();
    configured(&store::forge_home())
        .inspect_err(|why| {
            SAID.call_once(|| {
                let why = why.trim_end();
                eprintln!("forge: warning: no limit applies to the Blood databases: {why}");
            });
        })
        .ok()
}

fn configured(home: &Path) -> Result<u64, String> {
    Ok(store::load_trusted_max_size(home)?.unwrap_or(DEFAULT_LIMIT))
}

/// How many states `store` has, and their size. Reads only, and takes no
/// lock: a build would see the state as busy and start another one.
pub(crate) fn usage(store: &Path) -> io::Result<Option<(u64, u64)>> {
    let Some(root) = reuse::find_root(store)? else {
        return Ok(None);
    };
    let found = entries(&root, true)?;
    let bytes = found.states.iter().map(|state| state.bytes);
    let left = found.remains.iter().map(|dir| measure(dir)).sum::<u64>() + size(found.trash);
    Ok(Some((found.states.len() as u64, bytes.sum::<u64>() + left)))
}

/// `forge store gc`. A state never outlives [`UNUSED`].
pub(crate) fn gc(
    store: &Path,
    opts: &GcOpts,
    timeout: Option<Duration>,
) -> io::Result<Option<Report>> {
    let Some(root) = reuse::find_root(store)? else {
        return Ok(None);
    };
    let limit = opts.max_bytes.or_else(limit).unwrap_or(u64::MAX);
    let age = opts.older_than.map_or(UNUSED, |age| age.min(UNUSED));
    let age = if opts.all { Duration::ZERO } else { age };
    let wait = timeout.unwrap_or(Duration::MAX);
    let report = collect(&root, age, (limit, limit), true, wait)?;
    let busy = || io::Error::new(io::ErrorKind::TimedOut, "gc.lock is busy");
    report.map(Some).ok_or_else(busy)
}

/// `forge store gc --auto`, and what a build does before it starts a state.
pub(crate) fn auto_gc(store: &Path) -> io::Result<()> {
    if let Some(root) = reuse::find_root(store)? {
        make_room(&root)?;
    }
    Ok(())
}

/// Down to 90 % of the limit once above it, like the other stores: the next
/// builds then do not have to evict each time. After a signal it waits for
/// nothing.
pub(super) fn make_room(root: &Path) -> io::Result<Option<Report>> {
    let limit = limit().unwrap_or(u64::MAX);
    let wait = caught_signal().map_or(PATIENCE, |_| Duration::ZERO);
    collect(root, UNUSED, (limit, auto_gc_target(limit)), false, wait)
}

/// The build that had the state `dir`, now of `bytes`, is over.
pub(super) fn after_build(dir: &Path, bytes: u64) {
    if let Some(root) = dir.parent()
        && let Ok(Some(report)) = make_room(root)
        && report.evicted.iter().any(|evicted| evicted == dir)
        && let Some(limit) = limit()
        && bytes > limit
    {
        eprintln!(
            "forge blood: removed what the next build could reuse: its {} are above the limit of \
             {} for all directories (see `forge store config set --max-size`)",
            human(bytes),
            human(limit)
        );
    }
}

/// Evicts the states unused for `age`. If the others are above `limit`, some
/// go until `target`: those that do not fit alone, then the least recently
/// used ones. The last one that is free stays if it fits alone, whatever those
/// in use take: they cannot go, and each build next to a program that runs for
/// hours would start over. The first collection after they are free makes up
/// for it. What the system does not let go costs no other state its place.
///
/// `exact` is for a command of the user. It trusts no recorded size, and only
/// spares what is in use. `None` if another process still chooses after `wait`.
fn collect(
    root: &Path,
    age: Duration,
    (limit, target): (u64, u64),
    exact: bool,
    wait: Duration,
) -> io::Result<Option<Report>> {
    let gate = match lock_options().open(root.join("gc.lock")) {
        Ok(gate) => {
            let gate = store::try_lock_bounded(gate, wait)?;
            if gate.is_none() {
                return Ok(None);
            }
            gate
        }
        // No room for it, and only an eviction makes some. Without it, two
        // processes can evict more than they have to, and nothing in use.
        Err(e) if matches!(e.kind(), StorageFull | QuotaExceeded) => None,
        Err(e) => return Err(e),
    };
    // Of two builds that end together, the last one here finds both states
    // free, with their sizes.
    let Entries {
        mut states,
        remains,
        trash: mut earlier,
    } = entries(root, exact)?;
    let mut report = Report::default();
    let (mut stuck, mut why) = (0, None);
    for dir in remains {
        if let Some(_lock) = reuse::hold(&dir)
            && !is_whole(&dir)
            && let Err(e) = clear(root, &dir, &mut earlier)
        {
            stuck += measure(&dir);
            why = Some(e);
        }
    }
    let mut trash = Vec::new();
    let order = |state: &Entry| (state.bytes <= limit, state.used);
    states.sort_unstable_by(|a, b| (order(a), &a.dir).cmp(&(order(b), &b.dir)));
    let now = SystemTime::now();
    let mut total: u64 = states.iter().map(|state| state.bytes).sum();
    let mut over = total > limit;
    let spare = (over && !exact)
        .then(|| last_free(&states, limit))
        .flatten();
    for state in states {
        let old = now.duration_since(state.used).unwrap_or_default() >= age;
        let spared = spare.as_ref() == Some(&state.dir);
        if !old && (!over || total <= target || spared) {
            report.kept += 1;
            continue;
        }
        let left = match evict(root, &state, &mut trash) {
            Ok(true) => 0,
            Ok(false) => {
                report.busy += 1;
                report.kept += 1;
                continue;
            }
            Err(e) => {
                why = Some(e);
                measure(&state.dir)
            }
        };
        total -= state.bytes;
        stuck += left;
        if left > 0 {
            over = total > limit;
        }
        if is_whole(&state.dir) {
            report.kept += 1;
            continue;
        }
        report.removed += 1;
        report.freed += state.bytes.saturating_sub(left);
        report.evicted.push(state.dir);
    }
    drop(gate);
    // The earlier ones are of a process that was killed here, or could not
    // delete them. If one is there now, both delete the same files.
    let mut rest = |mut dirs: Vec<PathBuf>| {
        dirs.retain(|dir| delete(dir).map_err(|e| why = Some(e)).is_err());
        size(dirs)
    };
    let (earlier, ours) = (rest(earlier), rest(trash));
    report.freed = report.freed.saturating_sub(ours);
    stuck += earlier + ours;
    report.left = total + stuck;
    report.stuck = why.map(|why| (stuck, why));
    Ok(Some(report))
}

/// Deletes `dir`, or at least all in it that can go: `remove_dir_all` stops at
/// the first failure, and would stop there each time.
fn delete(dir: &Path) -> io::Result<()> {
    let Err(why) = reuse::remove(dir) else {
        return Ok(());
    };
    for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
        let _ = if entry.file_type().is_ok_and(|kind| kind.is_dir()) {
            delete(&entry.path())
        } else {
            fs::remove_file(entry.path())
        };
    }
    // Another process may have had the rest.
    match fs::remove_dir(dir) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => Err(why),
        _ => Ok(()),
    }
}

/// The last one of the sorted `states` that nothing holds, if it fits alone.
/// One without a database, such as that of a build that starts, is no reason
/// to evict another one.
fn last_free(states: &[Entry], limit: u64) -> Option<PathBuf> {
    let mut last = states.iter().rev();
    let state = last.find(|state| state.bytes > 0 && reuse::hold(&state.dir).is_some())?;
    (state.bytes <= limit).then(|| state.dir.clone())
}

/// Not if something holds the state, or did since it was listed. A build starts
/// over from what is left if this process is killed, or if the system refuses.
fn evict(root: &Path, state: &Entry, trash: &mut Vec<PathBuf>) -> io::Result<bool> {
    let Some(lock) = reuse::hold(&state.dir) else {
        return Ok(false);
    };
    if lock.metadata()?.modified()? != state.used {
        return Ok(false);
    }
    match fs::remove_file(state.dir.join(FILES[0])) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
        _ => {}
    }
    clear(root, &state.dir, trash).map(|()| true)
}

/// Moves what a state keeps out of `dir`, for the caller to delete, or deletes
/// all of it that can go. The caller holds the state.
fn clear(root: &Path, dir: &Path, trash: &mut Vec<PathBuf>) -> io::Result<()> {
    let mut refused = Ok(());
    for name in KEPT {
        let kept = dir.join(name);
        // A full disk can have no room for a new directory to move them to.
        let moved = root.join(format!("{EVICTED}{:032x}", random_u128()));
        match fs::rename(&kept, &moved) {
            Ok(()) => trash.push(moved),
            // Nor for a new name, or the directory itself is read-only. Builds
            // then wait for the gate meanwhile.
            Err(e) if e.kind() != io::ErrorKind::NotFound => refused = delete(&kept).and(refused),
            Err(_) => {}
        }
    }
    for name in FILES {
        let _ = fs::remove_file(dir.join(name));
    }
    // Not if something else is in there.
    let _ = fs::remove_dir(dir);
    refused
}

/// `exact` measures states whose size is known too.
fn entries(root: &Path, exact: bool) -> io::Result<Entries> {
    let mut found = Entries::default();
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if !entry.file_type().is_ok_and(|kind| kind.is_dir()) {
            continue;
        }
        let dir = entry.path();
        if is_trash(name) {
            found.trash.push(dir);
        } else if is_state(name) {
            let lock = store::open_regular(&dir.join(LOCK)).ok();
            let used = lock
                .as_ref()
                .and_then(|lock| lock.metadata().ok()?.modified().ok());
            if let Some(used) = used
                && is_whole(&dir)
            {
                let known = lock.filter(|_| !exact).and_then(|lock| recorded(&lock));
                let bytes = known.map_or_else(|| measure(&dir), |(bytes, _)| bytes);
                found.states.push(Entry { dir, used, bytes });
            } else if used.is_some()
                || KEPT
                    .iter()
                    .any(|name| dir.join(name).symlink_metadata().is_ok())
            {
                // Else just created, or left for the sake of an unknown file.
                found.remains.push(dir);
            }
        }
    }
    Ok(found)
}

/// Can a build use what is in the state `dir`? An eviction takes this link
/// first.
fn is_whole(dir: &Path) -> bool {
    dir.join(FILES[0]).is_symlink()
}

fn is_state(name: &str) -> bool {
    name.split_once('-')
        .is_some_and(|(key, slot)| is_hex(key) && (0..SLOTS).any(|n| slot == n.to_string()))
}

fn is_trash(name: &str) -> bool {
    name.strip_prefix(EVICTED).is_some_and(is_hex)
}

fn is_hex(name: &str) -> bool {
    name.len() == 32 && name.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Only what Forge and Blood put there: nothing else can be evicted.
pub(super) fn measure(state: &Path) -> u64 {
    let kept = KEPT.iter().map(|name| state.join(name));
    size(kept.filter(|path| fs::symlink_metadata(path).is_ok_and(|md| md.is_dir())))
}

/// The lengths of the files that are only in `dirs`. If it can, Blood links
/// 63 MB of its installation into each database, which no eviction frees. A
/// build can be adding or removing files.
fn size(dirs: impl IntoIterator<Item = PathBuf>) -> u64 {
    let (mut bytes, mut links) = (0, HashMap::new());
    let mut pending: Vec<_> = dirs.into_iter().collect();
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
            let Ok(md) = entry.metadata() else { continue };
            if md.is_dir() {
                pending.push(entry.path());
            } else if md.is_file() {
                let found = links.entry((md.dev(), md.ino())).or_insert(0);
                *found += 1;
                if *found == md.nlink() {
                    bytes += md.len();
                }
            }
        }
    }
    bytes
}

pub(super) fn lock_options() -> fs::OpenOptions {
    let mut options = File::options();
    options
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    options
}

/// Two numbers of a fixed width: a reader sees the old line or the new one.
const RECORD: usize = 2 * 20 + 2;

/// Notes the size of a state in its lock file, which this process holds.
pub(super) fn record(lock: &File, bytes: u64) {
    let now = SystemTime::now().duration_since(UNIX_EPOCH);
    let line = format!("{bytes:020} {:020}\n", now.unwrap_or_default().as_secs());
    let _ = lock.write_all_at(line.as_bytes(), 0);
}

/// A compiler job is about to add to the state `dir`, which its build holds.
/// The size on record ends here and not with the build: that can be killed.
pub(super) fn grows(dir: &Path) -> io::Result<()> {
    let lock = lock_options().create(false).open(dir.join(LOCK))?;
    lock.set_len(0)
}

/// The size of a state, and when it was measured.
fn recorded(lock: &File) -> Option<(u64, SystemTime)> {
    let mut line = [0; RECORD];
    lock.read_exact_at(&mut line, 0).ok()?;
    let (bytes, at) = std::str::from_utf8(&line)
        .ok()?
        .trim_end()
        .split_once(' ')?;
    let at = UNIX_EPOCH.checked_add(Duration::from_secs(at.parse().ok()?))?;
    Some((bytes.parse().ok()?, at))
}

/// Was the state behind `lock` measured a moment ago?
pub(super) fn recent(lock: &File) -> bool {
    recorded(lock)
        .and_then(|(_, at)| SystemTime::now().duration_since(at).ok())
        .is_some_and(|age| age < AUTO_GC_INTERVAL)
}

#[cfg(test)]
mod tests {
    use super::super::cc::HELPER;
    use super::*;
    use crate::private_tmp::PrivateDir;
    use std::os::unix::fs::{PermissionsExt, symlink};
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    const HOUR: Duration = Duration::from_secs(3600);

    fn root() -> PrivateDir {
        PrivateDir::new("blood-space").unwrap()
    }

    fn path(root: &Path, n: u8) -> PathBuf {
        root.join(format!("{}-0", format!("{n:02x}").repeat(16)))
    }

    /// What a build leaves, `ago`.
    fn state(root: &PrivateDir, n: u8, bytes: u64, ago: Duration) -> PathBuf {
        let dir = path(root.path(), n);
        store::create_private_dir_all(&dir.join("db/k2-objects")).unwrap();
        grow(&dir, bytes);
        symlink("/bin/sh", dir.join(HELPER)).unwrap();
        fs::write(dir.join("db/settled"), "").unwrap();
        let lock = lock_options().open(dir.join(LOCK)).unwrap();
        record(&lock, bytes);
        lock.set_modified(SystemTime::now() - ago).unwrap();
        dir
    }

    fn mode(path: &Path, mode: u32) {
        fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
    }

    /// Root can write anywhere.
    fn is_root(root: &PrivateDir) -> bool {
        let dir = root.path().join("read-only");
        fs::create_dir(&dir).unwrap();
        mode(&dir, 0o500);
        let root = fs::write(dir.join("file"), "").is_ok();
        fs::remove_dir_all(dir).unwrap();
        root
    }

    fn grow(state: &Path, bytes: u64) {
        let object = File::create(state.join("db/k2-objects/a.o")).unwrap();
        object.set_len(bytes).unwrap();
    }

    fn apply(root: &PrivateDir, age: Duration, limits: (u64, u64)) -> Report {
        collect(root.path(), age, limits, false, PATIENCE)
            .unwrap()
            .unwrap()
    }

    fn names(root: &PrivateDir) -> Vec<String> {
        let all = fs::read_dir(root.path()).unwrap().flatten();
        let mut all: Vec<_> = all
            .map(|e| e.file_name().into_string().unwrap())
            .filter(|name| name != "gc.lock")
            .collect();
        all.sort();
        all
    }

    #[test]
    fn the_least_recently_used_states_make_room() {
        let root = root();
        let dirs: Vec<_> = (0..5)
            .map(|n| state(&root, n, 100, HOUR * (5 - u32::from(n))))
            .collect();
        let report = apply(&root, UNUSED, (500, 450));
        assert_eq!((report.removed, report.kept, report.left), (0, 5, 500));
        let report = apply(&root, UNUSED, (400, 360));
        assert_eq!((report.removed, report.freed, report.left), (2, 200, 300));
        assert_eq!(report.evicted, dirs[..2]);
        assert_eq!(names(&root).len(), 3);
        assert!(!dirs[0].exists() && dirs[2].join("db/k2-objects/a.o").exists());

        // The last one used stays if it fits alone, even above the target.
        grow(&dirs[4], 95);
        let lock = lock_options().open(dirs[4].join(LOCK)).unwrap();
        record(&lock, 95);
        assert_eq!(apply(&root, UNUSED, (100, 90)).evicted, dirs[2..4]);
        assert_eq!(apply(&root, UNUSED, (100, 90)).removed, 0);
        assert_eq!(apply(&root, UNUSED, (94, 80)).evicted, dirs[4..]);
        assert!(names(&root).is_empty());
    }

    #[test]
    fn only_a_configuration_without_a_limit_has_the_default_one() {
        let home = root();
        let config = home.path().join("config.toml");
        assert_eq!(configured(home.path()), Ok(DEFAULT_LIMIT));
        for (text, limit) in [
            ("", DEFAULT_LIMIT),
            ("[store]\nmax_size = \"20G\"\n", 20_000_000_000),
            // Another setting is no reason to drop this one, or to guess it.
            (
                "[store]\nmax_size = \"20G\"\nincr_max_size = \"lots\"\npath = 3\n",
                20_000_000_000,
            ),
            ("[store]\nincr_max_size = -1\n", DEFAULT_LIMIT),
            ("build = 3\n", DEFAULT_LIMIT),
        ] {
            fs::write(&config, text).unwrap();
            fs::set_permissions(&config, fs::Permissions::from_mode(0o600)).unwrap();
            assert_eq!(configured(home.path()), Ok(limit), "{text}");
        }
        for text in [
            "[store]\nmax_size = \"20 pounds\"\n",
            "store = 3\n",
            "[store\n",
        ] {
            fs::write(&config, text).unwrap();
            configured(home.path()).unwrap_err();
        }
        fs::remove_file(&config).unwrap();
        symlink("elsewhere", &config).unwrap();
        configured(home.path()).unwrap_err();
    }

    #[test]
    fn a_state_in_use_stays() {
        let root = root();
        let held = state(&root, 1, 100, HOUR * 24 * 30);
        let other = state(&root, 2, 100, HOUR);
        let lock = reuse::hold(&held).unwrap();
        for age in [UNUSED, Duration::ZERO] {
            let report = apply(&root, age, (0, 0));
            assert_eq!((report.busy, report.kept, report.left), (1, 1, 100));
            assert!(held.join("db/k2-objects/a.o").exists() && !other.exists());
        }
        // It was used until now.
        lock.set_modified(SystemTime::now()).unwrap();
        drop(lock);
        assert_eq!(apply(&root, UNUSED, (100, 90)).removed, 0);
        assert_eq!(apply(&root, Duration::ZERO, (100, 90)).removed, 1);
        assert!(names(&root).is_empty());
    }

    /// A program can run for hours. The builds next to it must not start over
    /// each time, whichever started last.
    #[test]
    fn states_in_use_do_not_evict_the_last_free_one() {
        let limits = (1000, 900);
        // The second one is above the limit on its own.
        for (used, ago) in [700, 1200].map(|used| [(used, 3), (used, 0)]).concat() {
            let root = root();
            let older = state(&root, 1, 100, HOUR * 4);
            let held = state(&root, 2, used, HOUR * ago);
            let last = state(&root, 3, 700, HOUR);
            let lock = reuse::hold(&held).unwrap();
            let report = apply(&root, UNUSED, limits);
            assert_eq!(report.evicted, [older], "{used} {ago}");
            assert_eq!((report.busy, report.left), (1, used + 700));
            for _ in 0..3 {
                assert_eq!(apply(&root, UNUSED, limits).removed, 0);
            }
            assert!(held.join("db/k2-objects/a.o").exists());
            // Below the limit as soon as it is free.
            drop(lock);
            let report = apply(&root, UNUSED, limits);
            let (goes, stays) = if used == 700 && ago == 0 {
                (last, held)
            } else {
                (held, last)
            };
            assert_eq!(report.evicted, [goes], "{used} {ago}");
            assert_eq!((report.busy, report.left), (0, 700));
            assert!(stays.join("db/k2-objects/a.o").exists());
        }
    }

    #[test]
    fn a_state_that_starts_does_not_evict_the_last_whole_one() {
        let root = root();
        let limits = (1000, 900);
        let held = state(&root, 1, 700, HOUR * 2);
        let last = state(&root, 2, 700, HOUR);
        let in_use = reuse::hold(&held).unwrap();
        let new = path(root.path(), 3);
        store::create_private_dir_all(&new).unwrap();
        let lock = reuse::hold(&new).unwrap();
        assert_eq!(apply(&root, UNUSED, limits).left, 1400);
        // Its build was interrupted at once: the empty state goes.
        assert!(new.exists());
        drop(lock);
        let report = apply(&root, UNUSED, limits);
        assert_eq!((report.removed, report.left), (0, 1400));
        assert!(!new.exists() && last.join("db/k2-objects/a.o").exists());
        // A whole one is the last one now.
        state(&root, 3, 50, Duration::ZERO);
        let report = apply(&root, UNUSED, limits);
        assert_eq!((report.evicted, report.left), (vec![last], 750));
        drop(in_use);
        assert_eq!(apply(&root, UNUSED, limits).removed, 0);
    }

    #[test]
    fn a_state_that_does_not_fit_alone_goes_first() {
        for exact in [false, true] {
            let root = root();
            state(&root, 1, 100, HOUR * 3);
            state(&root, 2, 800, HOUR * 2);
            let large = state(&root, 3, 1001, HOUR);
            let report = collect(root.path(), UNUSED, (1000, 900), exact, PATIENCE);
            let report = report.unwrap().unwrap();
            assert_eq!((report.evicted, report.left), (vec![large], 900));
        }
    }

    /// `forge store gc` says what it removed, and is not about the next build.
    #[test]
    fn a_command_only_spares_states_in_use() {
        let root = root();
        let held = state(&root, 1, 700, HOUR * 2);
        let last = state(&root, 2, 700, HOUR);
        let _lock = reuse::hold(&held).unwrap();
        let report = collect(root.path(), UNUSED, (1000, 1000), true, PATIENCE);
        let report = report.unwrap().unwrap();
        assert_eq!((report.evicted, report.left), (vec![last], 700));
        assert_eq!((report.busy, report.kept), (1, 1));
    }

    #[test]
    fn unused_states_go_below_the_limit_too() {
        let root = root();
        let old = state(&root, 1, 1, UNUSED + HOUR);
        state(&root, 2, 1, UNUSED - HOUR);
        let ahead = state(&root, 3, 1, Duration::ZERO);
        let lock = File::open(ahead.join(LOCK)).unwrap();
        lock.set_modified(SystemTime::now() + UNUSED * 2).unwrap();
        assert_eq!(apply(&root, UNUSED, (100, 90)).evicted, [old]);
        assert_eq!(apply(&root, UNUSED, (100, 90)).kept, 2);
    }

    #[test]
    fn unknown_entries_and_links_stay() {
        let root = root();
        let user = PrivateDir::new("blood-user").unwrap();
        let precious = user.path().join("db");
        store::create_private_dir_all(&precious).unwrap();
        fs::write(precious.join("file"), "mine").unwrap();

        // Not the name of a state or of an eviction.
        let key = "0123456789abcdef".repeat(2);
        let unknown = [
            "notes".to_owned(),
            format!("{key}-8"),
            format!("{key}-00"),
            format!("{key}-0.bak"),
            format!("{}-0", key.to_uppercase()),
            "forge-evicted-1".to_owned(),
        ];
        for name in &unknown {
            store::create_private_dir_all(&root.path().join(name).join("db")).unwrap();
            fs::write(root.path().join(name).join("db/file"), "mine").unwrap();
        }
        // The name of a state, but a link out of the store.
        symlink(user.path(), path(root.path(), 7)).unwrap();
        // Links in a state, and a file that no Forge puts there.
        let dir = state(&root, 1, 100, HOUR);
        symlink(&precious, dir.join("db/link")).unwrap();
        symlink(&precious, dir.join("cache")).unwrap();
        fs::write(dir.join("notes"), "mine").unwrap();

        let report = apply(&root, Duration::ZERO, (0, 0));
        assert_eq!((report.removed, report.freed, report.kept), (1, 100, 0));
        assert_eq!(fs::read(precious.join("file")).unwrap(), b"mine");
        for name in &unknown {
            assert!(root.path().join(name).join("db/file").exists(), "{name}");
        }
        assert!(path(root.path(), 7).is_symlink());
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
        assert_eq!(fs::read(dir.join("notes")).unwrap(), b"mine");
        // What is left is no state, and no reason to evict another one.
        let found = entries(root.path(), true).unwrap();
        assert!(found.states.is_empty() && found.remains.is_empty());
        assert_eq!(apply(&root, UNUSED, (0, 0)).kept, 0);
        // Nor does a build take a link for a state, or lock through one.
        assert!(reuse::hold(&path(root.path(), 7)).is_none());
        fs::remove_file(user.path().join(LOCK)).unwrap_err();
        symlink(precious.join("file"), dir.join(LOCK)).unwrap();
        assert!(reuse::hold(&dir).is_none());
    }

    #[test]
    fn sizes_are_remembered_and_unknown_ones_measured() {
        let root = root();
        let dir = state(&root, 1, 100, HOUR);
        grow(&dir, 300);
        let bytes = |exact| entries(root.path(), exact).unwrap().states[0].bytes;
        assert_eq!((bytes(false), bytes(true)), (100, 300));
        let lock = lock_options().open(dir.join(LOCK)).unwrap();
        assert!(recent(&lock));
        // A build that was killed, or a file that Forge did not write.
        for junk in ["", "1 2", &"x".repeat(RECORD), &"9".repeat(RECORD)] {
            fs::write(dir.join(LOCK), junk).unwrap();
            assert_eq!(bytes(false), 300, "{junk:?}");
            assert!(!recent(&lock));
        }
        let at = |at: SystemTime| {
            let secs = at.duration_since(UNIX_EPOCH).unwrap().as_secs();
            fs::write(dir.join(LOCK), format!("{:020} {secs:020}\n", 7)).unwrap();
            (bytes(false), recent(&lock))
        };
        assert_eq!(at(SystemTime::now()), (7, true));
        assert_eq!(at(SystemTime::now() - AUTO_GC_INTERVAL), (7, false));
        assert_eq!(at(SystemTime::now() + HOUR), (7, false));
        assert_eq!(at(SystemTime::now()), (7, true));
        grows(&dir).unwrap();
        assert_eq!((bytes(false), recent(&lock)), (300, false));
        fs::remove_file(dir.join(LOCK)).unwrap();
        grows(&dir).unwrap_err();
        assert!(!dir.join(LOCK).exists());
    }

    #[test]
    fn a_file_that_is_also_elsewhere_does_not_count() {
        let root = root();
        let installed = root.path().join("std.pack");
        fs::write(&installed, [0; 5000]).unwrap();
        let states = [1, 2].map(|n| state(&root, n, 100, HOUR));
        for dir in &states {
            fs::hard_link(&installed, dir.join("db/std.pack")).unwrap();
            // Twice in one state.
            fs::hard_link(dir.join("db/k2-objects/a.o"), dir.join("db/b.o")).unwrap();
            assert_eq!(measure(dir), 100);
        }
        fs::remove_file(&installed).unwrap();
        assert_eq!(apply(&root, Duration::ZERO, (100, 90)).freed, 200);
        let dir = state(&root, 3, 100, HOUR);
        fs::write(&installed, [0; 5000]).unwrap();
        fs::rename(&installed, dir.join("db/std.pack")).unwrap();
        assert_eq!(measure(&dir), 5100);
    }

    /// Forge was killed in its second attempt, without the first database.
    #[test]
    fn a_database_set_aside_counts_and_goes_with_its_state() {
        let root = root();
        let dir = state(&root, 1, 100, HOUR);
        fs::rename(dir.join("db"), dir.join("db.aside")).unwrap();
        store::create_private_dir_all(&dir.join("builds.aside/run")).unwrap();
        store::create_private_dir_all(&dir.join("db/k2-objects")).unwrap();
        grow(&dir, 50);
        fs::write(dir.join(LOCK), "").unwrap();
        assert_eq!(measure(&dir), 150);
        assert_eq!(apply(&root, UNUSED, (150, 135)).removed, 0);
        let report = apply(&root, UNUSED, (149, 135));
        assert_eq!((report.removed, report.freed), (1, 150));
        assert!(names(&root).is_empty());
    }

    #[test]
    fn a_killed_eviction_is_finished() {
        let root = root();
        let left = root.path().join(format!("forge-evicted-{:032x}", 1));
        store::create_private_dir_all(&left.join("db")).unwrap();
        fs::write(left.join("db/file"), "x").unwrap();
        // Its state had lost its database and not yet its records.
        let dir = state(&root, 1, 100, HOUR);
        fs::rename(dir.join("db"), left.join("db/db")).unwrap();
        store::create_private_dir_all(&dir.join("objects")).unwrap();
        assert_eq!(apply(&root, UNUSED, (100, 90)).removed, 0);
        assert_eq!(names(&root), [dir.file_name().unwrap().to_str().unwrap()]);
        assert_eq!(apply(&root, Duration::ZERO, (100, 90)).removed, 1);
        assert!(names(&root).is_empty());
    }

    /// A full disk has no room for a new name in the root.
    #[test]
    fn an_eviction_can_do_without_a_new_name() {
        let root = root();
        let dir = state(&root, 1, 100, HOUR);
        let user = PrivateDir::new("blood-user").unwrap();
        fs::write(user.path().join("file"), "mine").unwrap();
        symlink(user.path(), dir.join("cache")).unwrap();
        fs::write(dir.join("notes"), "mine").unwrap();
        let held = state(&root, 2, 100, HOUR);
        let _lock = reuse::hold(&held).unwrap();
        // This makes gc.lock.
        assert_eq!(apply(&root, UNUSED, (200, 180)).removed, 0);
        mode(root.path(), 0o500);
        let report = collect(root.path(), Duration::ZERO, (200, 180), true, PATIENCE);
        mode(root.path(), 0o700);
        let report = report.unwrap().unwrap();
        assert_eq!((report.removed, report.freed, report.busy), (1, 100, 1));
        assert!(held.join("db/k2-objects/a.o").exists());
        // Neither what others put there nor what a link leads to.
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
        assert_eq!(fs::read(dir.join("notes")).unwrap(), b"mine");
        assert_eq!(fs::read(user.path().join("file")).unwrap(), b"mine");
    }

    /// Only what is gone is free. The rest goes as soon as it can.
    #[test]
    fn a_deletion_that_fails_goes_on_the_next_time() {
        let root = root();
        let dir = state(&root, 1, 1000, HOUR);
        let user = PrivateDir::new("blood-user").unwrap();
        fs::write(user.path().join("file"), "mine").unwrap();
        if is_root(&root) {
            return;
        }
        // Whatever comes first in a directory, something fails before the end.
        let part = |state: &Path, n: u8| state.join(format!("db/{n}/part"));
        for n in 0..8 {
            store::create_private_dir_all(&part(&dir, n)).unwrap();
            fs::write(part(&dir, n).join("file"), [0; 10]).unwrap();
            symlink(user.path(), part(&dir, n).with_file_name("link")).unwrap();
            if n % 2 == 0 {
                mode(&part(&dir, n), 0o500);
            }
        }
        let now = |report: Report| {
            let stuck = report.stuck.map(|(bytes, why)| (bytes, why.kind()));
            (report.removed, report.freed, report.left, stuck)
        };
        let denied = Some((40, io::ErrorKind::PermissionDenied));
        let report = collect(root.path(), Duration::ZERO, (2000, 1800), true, PATIENCE);
        assert_eq!(now(report.unwrap().unwrap()), (1, 1040, 40, denied));
        let [left] = &names(&root)[..] else {
            panic!("{:?}", names(&root));
        };
        assert!(is_trash(left));
        let left = root.path().join(left);
        let mut parts: Vec<_> = fs::read_dir(&left).unwrap().flatten().collect();
        parts.sort_by_key(fs::DirEntry::file_name);
        let parts: Vec<_> = parts.iter().map(fs::DirEntry::file_name).collect();
        assert_eq!(parts, ["0", "2", "4", "6"]);

        // It costs no other state its place, and nothing says that it went.
        let other = state(&root, 2, 100, HOUR);
        for exact in [false, true] {
            let report = collect(root.path(), UNUSED, (100, 90), exact, PATIENCE);
            assert_eq!(now(report.unwrap().unwrap()), (0, 0, 140, denied));
        }
        assert_eq!(size([left.clone()]), 40);
        for n in (0..8).step_by(2) {
            mode(&left.join(format!("{n}/part")), 0o700);
        }
        let report = apply(&root, UNUSED, (100, 90));
        assert_eq!(now(report), (0, 0, 100, None));
        assert!(!left.exists() && other.exists());
        assert_eq!(fs::read(user.path().join("file")).unwrap(), b"mine");
    }

    /// Without the link, the next build does not use what is left.
    #[test]
    fn an_eviction_that_stops_halfway_took_the_link_first() {
        let root = root();
        let dir = state(&root, 1, 100, HOUR);
        assert!(dir.join(HELPER).is_symlink());
        assert_eq!(apply(&root, UNUSED, (200, 180)).removed, 0);
        // Neither a new name nor a deletion works, except for root.
        let part = dir.join("db/k2-objects");
        mode(&part, 0o500);
        mode(root.path(), 0o500);
        let report = collect(root.path(), Duration::ZERO, (200, 180), true, PATIENCE);
        mode(root.path(), 0o700);
        if report.unwrap().unwrap().stuck.is_some() {
            assert!(part.join("a.o").exists());
            mode(&part, 0o700);
        }
        assert!(!dir.join(HELPER).is_symlink());
        let report = collect(root.path(), UNUSED, (200, 180), true, PATIENCE);
        assert!(report.unwrap().unwrap().stuck.is_none());
        assert!(!dir.exists());
    }

    /// The database itself is read-only, which refuses a move as well, or the
    /// whole state is.
    #[test]
    fn a_state_the_system_keeps_costs_no_other_one_its_place() {
        for (locked, freed) in [("db", 30), ("", 0)] {
            for exact in [false, true] {
                let root = root();
                if is_root(&root) {
                    return;
                }
                let collect = |age, limits| {
                    let report = collect(root.path(), age, limits, exact, PATIENCE);
                    let report = report.unwrap().unwrap();
                    let stuck = report.stuck.map(|(bytes, why)| (bytes, why.kind()));
                    (report.evicted, report.freed, report.left, stuck)
                };
                let denied = |bytes| Some((bytes, io::ErrorKind::PermissionDenied));
                let dir = state(&root, 1, 130, HOUR * 3);
                // All else goes, whatever comes first.
                fs::write(dir.join("db/file"), [0; 100]).unwrap();
                grow(&dir, 25);
                fs::create_dir(dir.join("objects")).unwrap();
                fs::write(dir.join("objects/file"), [0; 5]).unwrap();
                let others = [state(&root, 2, 100, HOUR * 2), state(&root, 3, 95, HOUR)];
                mode(&dir.join(locked), 0o500);
                // The others are above the target, and within the limit.
                let limits = (200, 190);
                let gone = if freed > 0 { vec![dir.clone()] } else { vec![] };
                let left = 130 - freed;
                assert_eq!(
                    collect(UNUSED, limits),
                    (gone, freed, 195 + left, denied(left))
                );
                assert_eq!(dir.join(HELPER).is_symlink(), freed == 0, "{locked:?}");
                // A build tries to start there each time, in vain.
                if freed > 0 {
                    let lock = reuse::hold(&dir).unwrap();
                    lock.set_modified(SystemTime::now()).unwrap();
                }
                assert_eq!(
                    collect(UNUSED, limits),
                    (vec![], 0, 195 + left, denied(left))
                );
                assert!(
                    others
                        .iter()
                        .all(|dir| dir.join("db/k2-objects/a.o").exists())
                );
                // One goes for the others, but not for this one.
                let more = state(&root, 4, 90, Duration::ZERO);
                let expected = (vec![others[0].clone()], 100, 185 + left, denied(left));
                assert_eq!(collect(UNUSED, limits), expected);
                mode(&dir.join(locked), 0o700);
                let report = collect(UNUSED, limits);
                let last = if freed > 0 { vec![] } else { vec![dir.clone()] };
                assert_eq!((report.0, report.2, report.3), (last, 185, None));
                assert!(!dir.exists() && others[1].exists() && more.exists());
            }
        }
    }

    #[test]
    fn only_a_private_directory_is_a_root() {
        let store = root();
        let dir = store.path().join("blood");
        assert!(reuse::find_root(store.path()).unwrap().is_none());
        assert!(usage(store.path()).unwrap().is_none());
        store::create_private_dir_all(&dir).unwrap();
        assert!(reuse::find_root(store.path()).unwrap().is_some());
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o750)).unwrap();
        assert!(reuse::find_root(store.path()).is_err());
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
        fs::rename(&dir, store.path().join("elsewhere")).unwrap();
        symlink("elsewhere", &dir).unwrap();
        assert!(reuse::find_root(store.path()).is_err());
        assert!(usage(store.path()).is_err() && auto_gc(store.path()).is_err());
    }

    /// No build loses a file of the state it holds, and the last one leaves
    /// the states within the limit.
    #[test]
    fn builds_and_evictions_at_once() {
        let root = root();
        let (builds, evictions) = (AtomicUsize::new(0), AtomicUsize::new(0));
        std::thread::scope(|scope| {
            for thread in 0..6usize {
                let (root, builds, evictions) = (&root, &builds, &evictions);
                scope.spawn(move || {
                    for round in 0..150usize {
                        let dir = path(root.path(), ((thread * 7 + round * 5) % 9) as u8);
                        // An eviction can remove the directory during its creation.
                        // Use the same fallible claim as the build being simulated.
                        let Some(lock) = reuse::claim(&dir) else {
                            continue;
                        };
                        // As a build does: all of an earlier one, or nothing.
                        let whole = dir.join("db/k2-objects/a.o").exists();
                        assert_eq!(dir.join("db").exists(), whole);
                        assert_eq!(is_whole(&dir), whole);
                        if !whole {
                            symlink("/bin/sh", dir.join(HELPER)).unwrap();
                        }
                        store::create_private_dir_all(&dir.join("db/k2-objects")).unwrap();
                        grow(&dir, 100);
                        std::thread::yield_now();
                        assert_eq!(measure(&dir), 100);
                        record(&lock, 100);
                        lock.set_modified(SystemTime::now()).unwrap();
                        drop(lock);
                        builds.fetch_add(1, Relaxed);
                        let report = collect(root.path(), UNUSED, (350, 300), false, PATIENCE * 30);
                        let report = report.unwrap().unwrap();
                        evictions.fetch_add(report.removed as usize, Relaxed);
                    }
                });
            }
        });
        assert!(builds.into_inner() > 100 && evictions.into_inner() > 10);
        let found = entries(root.path(), true).unwrap();
        assert!(found.states.iter().map(|state| state.bytes).sum::<u64>() <= 350);
        assert!(found.trash.is_empty());
    }
}
