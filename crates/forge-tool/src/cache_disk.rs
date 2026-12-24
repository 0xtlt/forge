//! Local incremental sessions are independent of the shared store's pack LRU.
//! Only verified publications carry a receipt; directory names or store hits grant no authority.

use crate::store::{self, human};
use crate::{front, trust::Writers};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::{CStr, CString, OsStr, OsString};
use std::fs::{self, File, Metadata, TryLockError};
use std::io::{self, ErrorKind};
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant, SystemTime};

const HELP: &str = "usage: forge cache doctor [--workspace DIR]... [--max-size N[K|M|G]]
                          [--workspace-max-size N[K|M|G]] [--dry-run | --apply]

Inspect the current Cargo workspace or the specified workspace roots.
Every value can also follow an equals sign, as in --workspace=DIR.
--max-size limits logical incremental bytes across the selected workspaces.
--workspace-max-size limits each workspace first. Both limits default to off.
Only --apply with an explicit limit removes eligible Forge sessions.
Shared stores and stale Git worktrees are always report-only.";

#[derive(Default)]
struct Options {
    roots: Vec<PathBuf>,
    global: Option<u64>,
    each: Option<u64>,
    apply: bool,
}

fn parse(args: &[String]) -> Option<Options> {
    let (cmd, args) = args.split_first()?;
    if cmd != "doctor" {
        return None;
    }
    let (mut opts, mut mode, mut args) = (Options::default(), None, args.iter());
    while let Some(arg) = args.next() {
        let (flag, inline) = arg
            .split_once('=')
            .filter(|(f, _)| matches!(*f, "--workspace" | "--max-size" | "--workspace-max-size"))
            .map_or((arg.as_str(), None), |(f, v)| (f, Some(v)));
        match flag {
            "--apply" | "--dry-run" if mode.is_none() => mode = Some(arg == "--apply"),
            "--workspace" => {
                // Reject a separate flag-like token as missing; `--workspace=-dir` is explicit.
                let root = inline.or_else(|| args.next().map(String::as_str).filter(|r| !r.starts_with('-')))?;
                if root.is_empty() {
                    return None;
                }
                opts.roots.push(root.into());
            }
            "--max-size" if opts.global.is_none() => {
                opts.global = Some(store::parse_size(inline.or_else(|| args.next().map(String::as_str))?)?);
            }
            "--workspace-max-size" if opts.each.is_none() => {
                opts.each = Some(store::parse_size(inline.or_else(|| args.next().map(String::as_str))?)?);
            }
            _ => return None,
        }
    }
    opts.apply = mode.unwrap_or(false);
    (!opts.apply || opts.global.is_some() || opts.each.is_some()).then_some(opts)
}

pub fn cmd(args: &[String]) -> i32 {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{HELP}");
        return 0;
    }
    let Some(opts) = parse(args) else {
        eprintln!("{HELP}");
        return 2;
    };
    // Prevent rustup from auto-installing toolchains (pre-1.28 ignores RUSTUP_AUTO_INSTALL).
    // SAFETY: nothing has started a thread yet.
    unsafe {
        std::env::set_var("RUSTUP_AUTO_INSTALL", "0");
        std::env::set_var("RUSTUP_DIST_SERVER", "file:///dev/null/no-installs");
    }
    match doctor(opts) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("forge cache doctor: {e}");
            1
        }
    }
}

type Id = (u64, u64);
fn id(md: &Metadata) -> Id {
    (md.dev(), md.ino())
}

#[derive(Default, Debug)]
struct Usage {
    logical: u64,
    allocated: u64,
    skipped: u64,
}

fn at(path: &Path, err: io::Error) -> io::Error {
    io::Error::new(err.kind(), format!("{}: {err}", path.display()))
}

fn invalid(reason: &str) -> io::Error {
    io::Error::other(reason)
}

/// Treat vanished entries as benign races; attach path context to all other errors.
fn present<T>(path: &Path, result: io::Result<T>) -> io::Result<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(at(path, e)),
    }
}

fn entries(path: &Path) -> io::Result<impl Iterator<Item = io::Result<fs::DirEntry>> + '_> {
    Ok(present(path, fs::read_dir(path))?.into_iter().flatten().filter_map(|e| present(path, e).transpose()))
}

fn directories(path: &Path) -> io::Result<Vec<PathBuf>> {
    let mut found = Vec::new();
    for entry in entries(path)? {
        let entry = entry?;
        if present(&entry.path(), entry.file_type())?.is_some_and(|t| t.is_dir()) {
            found.push(entry.path());
        }
    }
    Ok(found)
}

#[derive(Clone, Default)]
struct Seen {
    inodes: HashSet<Id>,
    repeated: HashSet<Id>,
}

/// Deduplicates hard links across the invocation; `st_blocks` is an allocation estimate.
fn measure(dir: &Path, depth: u8, seen: &mut Seen, usage: &mut Usage) -> io::Result<()> {
    let Some(root) = present(dir, fs::symlink_metadata(dir))? else {
        usage.skipped += 1;
        return Ok(());
    };
    if !root.is_dir() {
        return Err(at(dir, invalid("expected a real cache directory")));
    }
    if !seen.inodes.insert(id(&root)) {
        return Ok(());
    }
    for entry in entries(dir)? {
        let entry = entry?;
        let Some(md) = present(&entry.path(), entry.metadata())? else {
            usage.skipped += 1;
            continue;
        };
        if md.is_dir() && depth > 0 {
            measure(&entry.path(), depth - 1, seen, usage)?;
        } else if md.is_file() {
            if md.nlink() > 1 && !seen.inodes.insert(id(&md)) {
                seen.repeated.insert(id(&md));
            } else {
                usage.logical = usage.logical.saturating_add(md.len());
                usage.allocated = usage.allocated.saturating_add(md.blocks().saturating_mul(512));
            }
        } else {
            usage.skipped += 1;
        }
    }
    Ok(())
}

fn available(path: &Path) -> Option<u64> {
    let parent = path.ancestors().find(|p| p.exists())?;
    let name = CString::new(parent.as_os_str().as_bytes()).ok()?;
    let mut stat = std::mem::MaybeUninit::uninit();
    // SAFETY: name is terminated and stat is writable, initialized on success.
    let stat = unsafe {
        if libc::statvfs(name.as_ptr(), stat.as_mut_ptr()) != 0 {
            return None;
        }
        stat.assume_init()
    };
    u64::try_from(u128::from(stat.f_bavail) * u128::from(stat.f_frsize)).ok()
}

fn report(label: &str, path: &Path, usage: &Usage) {
    let avail = available(path).map(human).unwrap_or_else(|| "unknown".into());
    println!(
        "{label} {}: {} logical, {} allocated (estimate), {avail} available, {} skipped entries",
        path.display(),
        human(usage.logical),
        human(usage.allocated),
        usage.skipped
    );
}

// Git's list is diagnostic only; never use paths from it as scan or GC roots.
fn stale_worktrees(data: &[u8]) -> Vec<PathBuf> {
    let (mut path, mut stale) = (None, Vec::new());
    for field in data.split(|&b| b == 0) {
        if let Some(name) = field.strip_prefix(b"worktree ") {
            path = Some(PathBuf::from(OsStr::from_bytes(name)));
        } else if field.is_empty() {
            path = None;
        } else if (field == b"prunable" || field.starts_with(b"prunable "))
            && let Some(p) = path.take()
        {
            stale.push(p);
        }
    }
    stale
}

fn worktrees(root: &Path) -> Vec<PathBuf> {
    let mut git = Command::new("git");
    for var in ["GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE", "GIT_PREFIX", "GIT_OBJECT_DIRECTORY"] {
        git.env_remove(var);
    }
    match git.current_dir(root).args(["worktree", "list", "--porcelain", "-z"]).output() {
        Ok(out) if out.status.success() => stale_worktrees(&out.stdout),
        _ => {
            println!("{}: Git worktree status unavailable", root.display());
            Vec::new()
        }
    }
}

fn real_dir(path: &Path) -> io::Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(md) if md.is_dir() => Ok(true),
        Ok(_) => Err(invalid(&format!("{} is linked or not a directory", path.display()))),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
        Err(e) => Err(at(path, e)),
    }
}

fn check_target(root: &Path) -> io::Result<()> {
    let env_set = ["CARGO_TARGET_DIR", "CARGO_BUILD_TARGET_DIR", "CARGO_BUILD_BUILD_DIR"]
        .iter()
        .any(|k| std::env::var_os(k).is_some_and(|s| !s.is_empty()));
    if env_set || front::cargo_config_sets_target_or_build_dir(root) {
        return Err(invalid("external or uncertain Cargo target/build directory"));
    }
    Ok(())
}

fn workspace_root(dir: &Path) -> io::Result<PathBuf> {
    front::cargo_workspace_root(dir).map_err(|e| invalid(&format!("cannot determine the Cargo workspace of {}: {e}", dir.display())))
}

fn roots(paths: &[PathBuf]) -> io::Result<BTreeSet<PathBuf>> {
    let mut roots = BTreeSet::new();
    if paths.is_empty() {
        let cwd = std::env::current_dir()?;
        check_target(&cwd)?;
        roots.insert(workspace_root(&cwd)?);
    }
    for path in paths {
        let abs = std::path::absolute(path)?;
        if path.components().any(|c| c == Component::ParentDir) || abs.canonicalize()? != abs {
            return Err(invalid("use a real workspace root without links or '..'"));
        }
        let root = workspace_root(&abs)?;
        if root != abs {
            return Err(invalid(&format!("{} is not a workspace root; its workspace is {}", abs.display(), root.display())));
        }
        roots.insert(abs);
    }
    for root in &roots {
        let manifest = root.join("Cargo.toml");
        if !fs::symlink_metadata(&manifest)?.is_file()
            || !front::read_manifest(root).is_some_and(|d| d.contains_key("workspace") || d.contains_key("package"))
        {
            return Err(invalid(&format!("invalid workspace {}", root.display())));
        }
        check_target(root)?;
        real_dir(&root.join("target"))?;
    }
    Ok(roots)
}

fn profiles(target: &Path) -> io::Result<Vec<PathBuf>> {
    let mut result = Vec::new();
    if real_dir(target)? {
        for dir in directories(target)? {
            if real_dir(&dir.join("incremental"))? {
                result.push(dir);
                continue;
            }
            for child in directories(&dir)? {
                if real_dir(&child.join("incremental"))? {
                    result.push(child);
                }
            }
        }
    }
    result.sort();
    Ok(result)
}

// Mutations operate strictly on single components under pinned fds, never re-resolved paths.
fn component(name: &OsStr) -> io::Result<CString> {
    if name.is_empty() || name == "." || name == ".." || name.as_bytes().contains(&b'/') {
        return Err(invalid("invalid path component"));
    }
    CString::new(name.as_bytes()).map_err(io::Error::other)
}

fn open_at(parent: &File, name: &OsStr, flags: i32) -> io::Result<File> {
    let name = component(name)?;
    let flags = flags | libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK;
    // SAFETY: parent stays open, name is terminated, no O_CREAT.
    let fd = unsafe { libc::openat(parent.as_raw_fd(), name.as_ptr(), flags) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: openat returned a new descriptor.
    Ok(unsafe { File::from_raw_fd(fd) })
}

fn owned(md: &Metadata) -> bool {
    let writers = Writers::current();
    md.uid() == writers.euid && !writers.others_can_write(md.mode(), md.gid())
}

fn directory(path: &Path) -> io::Result<File> {
    let (mut dir, mut current) = (File::open("/")?, PathBuf::from("/"));
    for part in path.strip_prefix("/").map_err(io::Error::other)?.components() {
        let Component::Normal(name) = part else {
            return Err(invalid("invalid directory"));
        };
        dir = open_at(&dir, name, libc::O_DIRECTORY)?;
        let md = dir.metadata()?;
        let writers = Writers::current();
        current.push(name);
        if !writers.owner(&current, md.uid()) || (writers.others_can_write(md.mode(), md.gid()) && md.mode() & 0o1000 == 0) {
            return Err(invalid("untrusted directory"));
        }
    }
    Ok(dir)
}

fn lock(parent: &File, name: &str) -> io::Result<File> {
    let file = open_at(parent, OsStr::new(name), libc::O_RDWR)?;
    let md = file.metadata()?;
    if !md.is_file() || md.nlink() != 1 || !owned(&md) {
        return Err(invalid("unsafe lock"));
    }
    file.try_lock().map_err(io::Error::from)?;
    // On Linux flock and POSIX byte-range locks are independent; acquire both.
    #[cfg(target_os = "linux")]
    // SAFETY: file is an open, writable descriptor at offset zero.
    if unsafe { libc::lockf(file.as_raw_fd(), libc::F_TLOCK, 0) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(file)
}

const CARGO_LOCKS: [&str; 3] = [".cargo-lock", ".cargo-build-lock", ".cargo-artifact-lock"];

fn cargo_locks(root: &Path, profile: &Path) -> io::Result<Vec<(PathBuf, File)>> {
    let (mut held, mut build_lock) = (Vec::new(), false);
    for path in profile.ancestors().take_while(|p| *p != root) {
        let dir = directory(path)?;
        if !owned(&dir.metadata()?) {
            return Err(invalid("unsafe target"));
        }
        for name in CARGO_LOCKS {
            match lock(&dir, name) {
                Ok(file) => {
                    build_lock |= path == profile && name != ".cargo-artifact-lock";
                    held.push((path.join(name), file));
                }
                Err(e) if e.kind() == ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
        }
    }
    if !build_lock {
        return Err(invalid("missing Cargo profile lock"));
    }
    Ok(held)
}

fn lock_name(path: &Path) -> Option<String> {
    let name = path.file_name()?.to_str()?;
    let fields: Vec<_> = name.strip_prefix("s-")?.split('-').collect();
    if fields.len() != 3 || fields.iter().any(|s| s.is_empty() || !s.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())) {
        return None;
    }
    store::incremental_session_lock_name(name)
}

const ATTR: &CStr = c"user.forge.session.v1";

// Xattr binds path, directory, and child inodes without polluting rustc's inputs.
fn write_receipt(dir: &File, digest: &[u8; 32]) -> bool {
    let (fd, attr) = (dir.as_raw_fd(), ATTR.as_ptr());
    // SAFETY: fd is borrowed, attr is terminated, digest has 32 bytes.
    unsafe {
        #[cfg(target_os = "linux")]
        let rc = libc::fsetxattr(fd, attr, digest.as_ptr().cast(), 32, libc::XATTR_CREATE);
        #[cfg(target_os = "macos")]
        let rc = libc::fsetxattr(fd, attr, digest.as_ptr().cast(), 32, 0, libc::XATTR_CREATE);
        rc == 0
    }
}

fn read_receipt(dir: &File) -> Option<[u8; 32]> {
    let (fd, attr, mut buf) = (dir.as_raw_fd(), ATTR.as_ptr(), [0u8; 32]);
    // SAFETY: fd is borrowed, attr is terminated, buf has 32 writable bytes.
    unsafe {
        #[cfg(target_os = "linux")]
        let len = libc::fgetxattr(fd, attr, buf.as_mut_ptr().cast(), 32);
        #[cfg(target_os = "macos")]
        let len = libc::fgetxattr(fd, attr, buf.as_mut_ptr().cast(), 32, 0, 0);
        (len == 32).then_some(buf)
    }
}

#[derive(Debug, PartialEq)]
struct Session {
    path: PathBuf,
    bytes: u64,
    exclusive_blocks: u64,
    metadata_links: Option<u64>,
    used: SystemTime,
    digest: [u8; 32],
    files: BTreeMap<OsString, Id>,
    linked: BTreeMap<Id, u64>,
    outputs: BTreeSet<PathBuf>,
}

/// Hard-linked `.rcgu.o` objects rustc keeps beside outputs (e.g. `split-debuginfo=unpacked`).
#[derive(Default, Debug)]
struct KeptObjects(HashMap<Id, BTreeSet<PathBuf>>);

impl KeptObjects {
    fn list(profile: &Path) -> io::Result<Self> {
        let mut dirs = Vec::new();
        for name in ["deps", "examples"] {
            let dir = profile.join(name);
            if real_dir(&dir)? {
                dirs.push(dir);
            }
        }
        let build = profile.join("build");
        if real_dir(&build)? {
            for package in directories(&build)? {
                for unit in directories(&package)? {
                    let out = unit.join("out");
                    if present(&out, fs::symlink_metadata(&out))?.is_some_and(|md| md.is_dir()) {
                        dirs.push(out);
                    }
                }
            }
        }
        let mut kept = Self::default();
        for dir in dirs {
            for entry in entries(&dir)? {
                let entry = entry?;
                if entry.file_name().as_bytes().ends_with(b".rcgu.o")
                    && let Some(md) = present(&entry.path(), entry.metadata())?
                    && md.is_file()
                    && md.nlink() > 1
                {
                    kept.0.entry(id(&md)).or_default().insert(entry.path());
                }
            }
        }
        Ok(kept)
    }

    fn names(&self, session: &Session) -> io::Result<BTreeSet<PathBuf>> {
        let mut names = BTreeSet::new();
        for (key, &others) in &session.linked {
            let mut found = 0;
            for path in self.0.get(key).into_iter().flatten() {
                if present(path, fs::symlink_metadata(path))?.is_some_and(|md| id(&md) == *key) {
                    found += 1;
                    names.insert(path.clone());
                }
            }
            if found != others {
                return Err(invalid(&format!("an object has {others} other links, {found} of them kept Cargo outputs")));
            }
        }
        Ok(names)
    }
}

fn inspect(source: &Path, path: &Path, dir: &File) -> io::Result<Session> {
    let md = dir.metadata()?;
    if !owned(&md) || id(&fs::symlink_metadata(source)?) != id(&md) {
        return Err(invalid("untrusted or replaced session"));
    }
    let mut hash = blake3::Hasher::new_derive_key("forge local incremental receipt v1");
    hash.update(path.as_os_str().as_bytes());
    hash.update(&md.dev().to_le_bytes());
    hash.update(&md.ino().to_le_bytes());
    let lock = lock_name(path).ok_or_else(|| invalid("invalid session name"))?;
    let sibling = fs::symlink_metadata(path.with_file_name(lock))?;
    if !owned(&sibling) || !sibling.is_file() || sibling.nlink() != 1 || sibling.dev() != md.dev() {
        return Err(invalid("invalid session lock"));
    }
    hash.update(&sibling.ino().to_le_bytes());
    let profile = path.ancestors().nth(3).ok_or_else(|| invalid("invalid profile"))?;
    for name in CARGO_LOCKS {
        match fs::symlink_metadata(profile.join(name)) {
            Ok(lock) if owned(&lock) && lock.is_file() && lock.nlink() == 1 => {
                // Exclude `.cargo-artifact-lock` from the receipt: a build after check creates it.
                if name != ".cargo-artifact-lock" {
                    hash.update(name.as_bytes());
                    hash.update(&lock.dev().to_le_bytes());
                    hash.update(&lock.ino().to_le_bytes());
                }
            }
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            _ => return Err(invalid("invalid Cargo lock")),
        }
    }
    let (mut used, mut bytes, mut exclusive_blocks, mut metadata_links) = (md.modified()?, 0u64, 0u64, None);
    let (mut files, mut linked) = (BTreeMap::new(), BTreeMap::new());
    let mut entries = fs::read_dir(source)?.collect::<io::Result<Vec<_>>>()?;
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let (child, name) = (entry.metadata()?, entry.file_name());
        let metadata = name == "metadata.rmeta";
        if metadata {
            metadata_links = Some(child.nlink());
        }
        if !child.is_file() || !owned(&child) || child.dev() != md.dev() {
            return Err(invalid("unexpected session entry"));
        }
        if child.nlink() == 1 {
            exclusive_blocks = exclusive_blocks.saturating_add(child.blocks());
        } else if Path::new(&name).extension() == Some(OsStr::new("o")) {
            linked.insert(id(&child), child.nlink() - 1);
        } else if !(metadata && child.nlink() == 2) {
            return Err(invalid("a session file has unexpected hard links"));
        }
        hash.update(name.as_bytes());
        hash.update(&[0]);
        hash.update(&child.ino().to_le_bytes());
        hash.update(&child.len().to_le_bytes());
        used = used.max(child.modified()?);
        if metadata {
            // Cargo rewinds output mtime and may replace links; bind metadata bytes directly.
            let file = open_at(dir, &name, libc::O_RDONLY)?;
            let opened = file.metadata()?;
            if !opened.is_file() || id(&opened) != id(&child) {
                return Err(invalid("metadata replaced"));
            }
            hash.update_reader(file)?;
        } else {
            hash.update(&child.ctime().to_le_bytes());
            hash.update(&child.ctime_nsec().to_le_bytes());
            used = used.max(child.accessed()?);
        }
        bytes = bytes.checked_add(child.len()).ok_or_else(|| invalid("size overflow"))?;
        files.insert(name, id(&child));
    }
    if !files.contains_key(OsStr::new("dep-graph.bin")) || bytes == 0 {
        return Err(invalid("incomplete session"));
    }
    Ok(Session {
        path: path.into(),
        bytes,
        exclusive_blocks,
        metadata_links,
        used,
        digest: *hash.finalize().as_bytes(),
        files,
        linked,
        outputs: BTreeSet::new(),
    })
}

/// Stamp only the staging inode immediately before publication.
pub fn record_install(source: &Path, path: &Path) {
    if let Some(root) = std::env::var_os("__FORGE_WORKSPACE_ROOT") {
        record_at(Path::new(&root), source, path);
    }
}

fn record_at(root: &Path, source: &Path, path: &Path) {
    record_verified(root, source, path, None, None);
}

fn record_verified(root: &Path, source: &Path, path: &Path, key: Option<Id>, metadata: Option<Id>) {
    let (Ok(source), Ok(path)) = (std::path::absolute(source), std::path::absolute(path)) else { return };
    let target = root.join("target");
    let Ok(relative) = path.strip_prefix(&target) else { return };
    if !matches!(relative.components().count(), 4 | 5)
        || relative.components().any(|c| !matches!(c, Component::Normal(_)))
        || relative.ancestors().nth(2).and_then(Path::file_name) != Some(OsStr::new("incremental"))
        || !source.starts_with(&target)
        || lock_name(&path).is_none()
    {
        return;
    }
    if let Ok(dir) = directory(&source)
        && key.is_none_or(|k| dir.metadata().is_ok_and(|md| id(&md) == k))
        && let Ok(session) = inspect(&source, &path, &dir)
        && metadata.is_none_or(|k| session.files.get(OsStr::new("metadata.rmeta")) == Some(&k))
    {
        write_receipt(&dir, &session.digest);
    }
}

/// Token-matched backend report naming the working session inode rustc locked.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct WorkingSession {
    key: Id,
    krate: String,
    prefix: String,
}

impl WorkingSession {
    pub fn parse(line: &str, token: &str) -> Option<Self> {
        let mut words = line.split(' ');
        if words.next()? != token {
            return None;
        }
        let key = (words.next()?.parse().ok()?, words.next()?.parse().ok()?);
        let (krate, prefix) = (words.next()?, words.next()?);
        if words.next().is_some()
            || !store::valid_single_component(krate)
            || !store::valid_single_component(prefix)
            || lock_name(Path::new(&format!("{prefix}-a"))).is_none()
        {
            return None;
        }
        Some(Self { key, krate: krate.into(), prefix: prefix.into() })
    }

    pub fn record(&self, incr: &Path, name: &str) {
        if self.krate.rsplit_once('-').is_none_or(|(k, _)| k != name) {
            return;
        }
        let Ok(parent) = std::path::absolute(incr.join(&self.krate)) else { return };
        let Ok(dir) = directory(&parent) else { return };
        let lockfile = format!("{}.lock", self.prefix);
        let Ok(_guard) = lock(&dir, &lockfile) else { return };
        let Ok(entries) = fs::read_dir(&parent) else { return };
        for entry in entries {
            let Ok(entry) = entry else { return };
            let path = entry.path();
            if lock_name(&path).as_deref() == Some(lockfile.as_str()) {
                record_finalized(&path, self.key, None);
            }
        }
    }
}

/// Check builds skip `join_codegen`; accept only a new session hard-linked to the new `.rmeta`.
pub(crate) struct CheckSession {
    incr: PathBuf,
    name: String,
    output: PathBuf,
    previous: HashSet<Id>,
    old_output: Option<Id>,
}

impl CheckSession {
    pub fn before(incr: &Path, name: &str, out: &Path, stem: &str) -> Option<Self> {
        let incr = std::path::absolute(incr).ok()?;
        let relative = out.strip_prefix(incr.parent()?).ok()?;
        let parts: Vec<_> = relative.components().collect();
        let supported = relative == Path::new("deps")
            || matches!(parts.as_slice(), [Component::Normal(b), Component::Normal(_), Component::Normal(_), Component::Normal(l)] if *b == "build" && *l == "out");
        if !store::valid_single_component(stem) || !supported {
            return None;
        }
        directory(out).ok()?;
        let output = out.join(format!("lib{stem}.rmeta"));
        let old_output = match output.symlink_metadata() {
            Ok(md) if md.is_file() => Some(id(&md)),
            Err(e) if e.kind() == ErrorKind::NotFound => None,
            _ => return None,
        };
        let mut check = Self { incr, name: name.into(), output, previous: HashSet::new(), old_output };
        check.previous = check.sessions()?.into_values().collect();
        Some(check)
    }

    fn sessions(&self) -> Option<BTreeMap<PathBuf, Id>> {
        let mut found = BTreeMap::new();
        if !real_dir(&self.incr).ok()? {
            return Some(found);
        }
        directory(&self.incr).ok()?;
        for entry in fs::read_dir(&self.incr).ok()? {
            let entry = entry.ok()?;
            if !entry.file_type().ok()?.is_dir() || entry.file_name().to_str()?.rsplit_once('-').is_none_or(|(k, _)| k != self.name) {
                continue;
            }
            for child in fs::read_dir(entry.path()).ok()? {
                let child = child.ok()?;
                let md = child.metadata().ok()?;
                if md.is_dir() {
                    found.insert(child.path(), id(&md));
                }
            }
        }
        Some(found)
    }

    pub fn record(self) {
        let Ok(md) = self.output.symlink_metadata() else { return };
        if !md.is_file() || !owned(&md) || md.nlink() != 2 || Some(id(&md)) == self.old_output {
            return;
        }
        let Some(sessions) = self.sessions() else { return };
        for (path, key) in sessions {
            if self.previous.contains(&key) {
                continue;
            }
            let Some(name) = lock_name(&path) else { continue };
            let Ok(dir) = directory(path.parent().unwrap()) else { continue };
            let Ok(_guard) = lock(&dir, &name) else { continue };
            record_finalized(&path, key, Some(id(&md)));
        }
    }
}

fn record_finalized(path: &Path, key: Id, metadata: Option<Id>) {
    if let Some(root) = std::env::var_os("__FORGE_WORKSPACE_ROOT") {
        record_verified(Path::new(&root), path, path, Some(key), metadata);
    }
}

/// Lock every `-working` sibling to prove no active rustc is using finalized sessions.
fn abandoned_sessions(parent: &File, crate_dir: &Path) -> io::Result<Vec<File>> {
    let mut held = Vec::new();
    for entry in fs::read_dir(crate_dir)? {
        let name = entry?.file_name();
        let Some(prefix) = name.as_bytes().strip_suffix(b"-working") else { continue };
        let file = std::str::from_utf8(prefix)
            .ok()
            .and_then(|p| lock_name(Path::new(&format!("{p}-a"))))
            .ok_or_else(|| invalid("unknown working session"))?;
        held.push(lock(parent, &file).map_err(|_| invalid("working session"))?);
    }
    Ok(held)
}

fn unchanged(parent: &File, name: &OsStr, expected: Id, flags: i32) -> io::Result<()> {
    if id(&open_at(parent, name, flags)?.metadata()?) != expected {
        return Err(invalid("replaced entry"));
    }
    Ok(())
}

fn unlink(parent: &File, name: &OsStr, flags: i32) -> io::Result<()> {
    let name = component(name)?;
    // SAFETY: parent is held open, name is one terminated component.
    if unsafe { libc::unlinkat(parent.as_raw_fd(), name.as_ptr(), flags) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Verify a session (and remove it when `expected` is `Some`), lazily populating `kept`.
fn session(
    path: &Path,
    expected: Option<&Session>,
    locks: &[(PathBuf, File)],
    kept: &mut Option<Result<KeptObjects, String>>,
) -> io::Result<Session> {
    let name = lock_name(path).ok_or_else(|| invalid("not finalized"))?;
    let crate_dir = path.parent().ok_or_else(|| invalid("no crate"))?;
    let parent = directory(crate_dir)?;
    if !owned(&parent.metadata()?) {
        return Err(invalid("untrusted crate"));
    }
    let guard = lock(&parent, &name)?;
    let _abandoned = abandoned_sessions(&parent, crate_dir)?;
    let leaf = path.file_name().unwrap();
    let dir = open_at(&parent, leaf, libc::O_DIRECTORY)?;
    let digest = read_receipt(&dir).ok_or_else(|| invalid("missing receipt"))?;
    let mut snapshot = inspect(path, path, &dir)?;
    if digest != snapshot.digest || snapshot.used > SystemTime::now() {
        return Err(invalid("changed since its receipt"));
    }
    if !snapshot.linked.is_empty() {
        if kept.is_none() {
            let profile = path.ancestors().nth(3).ok_or_else(|| invalid("invalid profile"))?;
            *kept = Some(KeptObjects::list(profile).map_err(|e| e.to_string()));
        }
        snapshot.outputs = match kept.as_ref().unwrap() {
            Ok(kept) => kept.names(&snapshot)?,
            Err(reason) => return Err(invalid(reason)),
        };
    }
    if let Some(expected) = expected {
        if locks.is_empty() || expected != &snapshot || id(&directory(crate_dir)?.metadata()?) != id(&parent.metadata()?) {
            return Err(invalid("session changed since inspection"));
        }
        for (path, file) in locks {
            if id(&fs::symlink_metadata(path)?) != id(&file.metadata()?) {
                return Err(invalid("Cargo lock replaced"));
            }
        }
        // Do not reopen: closing any fd for the inode releases POSIX locks on Linux.
        if id(&fs::symlink_metadata(crate_dir.join(&name))?) != id(&guard.metadata()?) {
            return Err(invalid("session lock replaced"));
        }
        unchanged(&parent, leaf, id(&dir.metadata()?), libc::O_DIRECTORY)?;
        for (name, &key) in &snapshot.files {
            unchanged(&dir, name, key, libc::O_RDONLY)?;
            unlink(&dir, name, 0)?;
        }
        unchanged(&parent, leaf, id(&dir.metadata()?), libc::O_DIRECTORY)?;
        unlink(&parent, leaf, libc::AT_REMOVEDIR)?;
    }
    Ok(snapshot)
}

struct Workspace {
    root: PathBuf,
    usage: Usage,
    sessions: Vec<Session>,
    protected: BTreeMap<String, (u64, PathBuf)>,
}

impl Workspace {
    fn protect(&mut self, path: &Path, reason: String) {
        self.protected.entry(reason).or_insert_with(|| (0, path.into())).0 += 1;
    }
}

fn scan(root: &Path, seen: &mut Seen) -> io::Result<Workspace> {
    let mut ws = Workspace { root: root.into(), usage: Usage::default(), sessions: Vec::new(), protected: BTreeMap::new() };
    for profile in profiles(&root.join("target"))? {
        let incr = profile.join("incremental");
        let locks = cargo_locks(root, &profile);
        measure(&incr, 4, seen, &mut ws.usage)?;
        let held = match locks {
            Ok(held) => held,
            Err(e) => {
                println!("protected {} (busy or uncertain Cargo locks: {e})", profile.display());
                continue;
            }
        };
        let mut kept = None;
        for crate_dir in directories(&incr)? {
            if crate_dir.file_name().is_some_and(|n| n.as_bytes().starts_with(b".")) {
                continue;
            }
            for path in directories(&crate_dir)? {
                match session(&path, None, &held, &mut kept) {
                    Ok(s) => ws.sessions.push(s),
                    Err(e) => ws.protect(&path, e.to_string()),
                }
            }
        }
    }
    Ok(ws)
}

fn scan_all(roots: BTreeSet<PathBuf>, seen: &mut Seen) -> io::Result<Vec<Workspace>> {
    let mut workspaces = roots.into_iter().map(|root| scan(&root, seen)).collect::<io::Result<Vec<_>>>()?;
    // Protect sessions whose `metadata.rmeta` was already counted in another measured tree.
    for ws in &mut workspaces {
        let (shared, sessions): (Vec<_>, _) = std::mem::take(&mut ws.sessions)
            .into_iter()
            .partition(|s| s.files.get(OsStr::new("metadata.rmeta")).is_some_and(|id| seen.repeated.contains(id)));
        ws.sessions = sessions;
        for s in shared {
            ws.protect(&s.path, "its metadata is also counted elsewhere".into());
        }
    }
    Ok(workspaces)
}

fn plan(workspaces: &[Workspace], opts: &Options) -> Vec<(usize, usize)> {
    let mut remaining: Vec<u64> = workspaces.iter().map(|w| w.usage.logical).collect();
    let mut total: u128 = remaining.iter().copied().map(u128::from).sum();
    let mut candidates: Vec<_> = workspaces.iter().enumerate().flat_map(|(i, ws)| (0..ws.sessions.len()).map(move |j| (i, j))).collect();
    candidates.sort_by_key(|&(i, j)| (workspaces[i].sessions[j].used, &workspaces[i].sessions[j].path));
    let mut selected = Vec::new();
    // Satisfy per-workspace limits first so they count toward the global budget.
    for local in [true, false] {
        candidates.retain(|&(i, j)| {
            let over = if local { opts.each.is_some_and(|n| remaining[i] > n) } else { opts.global.is_some_and(|n| total > u128::from(n)) };
            if over {
                let bytes = workspaces[i].sessions[j].bytes;
                remaining[i] = remaining[i].saturating_sub(bytes);
                total = total.saturating_sub(u128::from(bytes));
                selected.push((i, j));
            }
            !over
        });
    }
    selected
}

fn reclaim(root: &Path, expected: &Session) -> io::Result<()> {
    check_target(root)?;
    let profile = expected.path.ancestors().nth(3).ok_or_else(|| invalid("invalid profile"))?;
    let relative = profile.strip_prefix(root.join("target")).map_err(io::Error::other)?;
    if !matches!(relative.components().count(), 1 | 2) {
        return Err(invalid("external target"));
    }
    let locks = cargo_locks(root, profile)?;
    // Re-check only the kept output paths recorded at scan time; any new link protects the session.
    let mut kept = KeptObjects::default();
    for path in &expected.outputs {
        if let Some(md) = present(path, fs::symlink_metadata(path))? {
            kept.0.entry(id(&md)).or_default().insert(path.clone());
        }
    }
    session(&expected.path, Some(expected), &locks, &mut Some(Ok(kept))).map(|_| ())
}

/// Serialize concurrent `cache doctor` runs per workspace target dir (advisory only).
fn take_turns(roots: &BTreeSet<PathBuf>, patience: Duration) -> Vec<File> {
    let (deadline, mut waiting, mut held) = (Instant::now() + patience, false, Vec::new());
    for root in roots {
        let Ok(target) = directory(&root.join("target")) else { continue };
        while let Err(TryLockError::WouldBlock) = target.try_lock() {
            if Instant::now() >= deadline {
                break;
            }
            if !waiting {
                eprintln!("waiting for another forge cache doctor");
                waiting = true;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        held.push(target);
    }
    held
}

fn doctor(opts: Options) -> io::Result<()> {
    let roots = roots(&opts.roots)?;
    let (mut stores, mut stale) = (BTreeSet::new(), BTreeSet::new());
    for root in &roots {
        let configured = std::path::absolute(store::Store::resolve_root(root).path)?;
        let path = match configured.canonicalize() {
            Ok(path) => path,
            Err(e) if e.kind() == ErrorKind::NotFound && !configured.is_symlink() => configured,
            Err(e) => return Err(at(&configured, e)),
        };
        if roots.iter().any(|r| path.starts_with(r.join("target")) || r.starts_with(&path)) {
            return Err(invalid("shared store overlaps workspace or target"));
        }
        stores.insert(path);
        stale.extend(worktrees(root));
    }
    for path in stale {
        println!("stale Git worktree (prunable): {}", path.display());
    }
    let mut seen = Seen::default();
    for path in stores {
        let mut usage = Usage::default();
        if real_dir(&path)? {
            measure(&path, 16, &mut seen, &mut usage)?;
        }
        report("shared store", &path, &usage);
    }
    let stores = seen.clone();
    let _turn = take_turns(&roots, Duration::from_secs(30));
    let workspaces = scan_all(roots, &mut seen)?;
    for ws in &workspaces {
        report("workspace incremental", &ws.root, &ws.usage);
        let eligible: u64 = ws.sessions.iter().map(|s| s.bytes).sum();
        println!(
            "  {} verified inactive sessions ({}), {} protected",
            ws.sessions.len(),
            human(eligible),
            human(ws.usage.logical.saturating_sub(eligible))
        );
        for (reason, (count, path)) in &ws.protected {
            println!("  protected, {reason}: {count}, for example {}", path.display());
        }
    }
    enforce(&workspaces, &opts, stores)
}

fn enforce(workspaces: &[Workspace], opts: &Options, mut stores: Seen) -> io::Result<()> {
    let limit = |n: Option<u64>| n.map(human).unwrap_or_else(|| "off".into());
    println!("logical budgets: global {}, per workspace {}", limit(opts.global), limit(opts.each));
    let mut remaining: Vec<_> = workspaces.iter().map(|w| w.usage.logical).collect();
    let (mut changed, mut blocks) = (0u64, 0u64);
    let mode = if opts.apply { "apply" } else { "dry-run" };
    for (i, j) in plan(workspaces, opts) {
        let (ws, s) = (&workspaces[i], &workspaces[i].sessions[j]);
        if opts.apply
            && let Err(e) = reclaim(&ws.root, s)
        {
            let state = match s.path.symlink_metadata() {
                Err(e) if e.kind() == ErrorKind::NotFound => "already gone",
                _ => "protected",
            };
            eprintln!("{state} {}: {e}", s.path.display());
            continue;
        }
        println!("{mode}: {} {}", human(s.bytes), s.path.display());
        remaining[i] = remaining[i].saturating_sub(s.bytes);
        changed = changed.saturating_add(s.bytes);
        blocks = blocks.saturating_add(s.exclusive_blocks);
    }
    let unmet = |sizes: &[u64]| {
        opts.global.is_some_and(|n| sizes.iter().copied().fold(0, u64::saturating_add) > n)
            || opts.each.is_some_and(|n| sizes.iter().any(|&v| v > n))
    };
    if opts.apply && unmet(&remaining) {
        // Re-measure live disk usage in case Cargo/rustc/another doctor deleted data since scan.
        for (ws, size) in workspaces.iter().zip(&mut remaining) {
            let mut usage = Usage::default();
            for profile in profiles(&ws.root.join("target"))? {
                measure(&profile.join("incremental"), 4, &mut stores, &mut usage)?;
            }
            *size = usage.logical;
        }
    }
    println!(
        "{mode}: {} logical selected, {} allocated without other links (estimate), {} logical remaining",
        human(changed),
        human(blocks.saturating_mul(512)),
        human(remaining.iter().copied().fold(0, u64::saturating_add))
    );
    if unmet(&remaining) {
        if opts.apply {
            return Err(invalid("budget unmet: protected data remains"));
        }
        println!("budget unmet: protected data remains");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::private_tmp::PrivateDir;
    use std::os::unix::fs::{PermissionsExt, symlink};
    use std::time::UNIX_EPOCH;

    /// Run lock-sensitive tests in a child process so sibling threads cannot inherit closed lock fds.
    fn alone<T: Fn()>(test: T) -> bool {
        const CHILD: &str = "FORGE_TEST_CACHE_DISK_CHILD";
        let name = std::any::type_name_of_val(&test).split_once("::").unwrap().1;
        if std::env::var_os(CHILD).is_some_and(|c| c == name) { return true; }
        let temp = PrivateDir::new("disk-env").unwrap();
        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.args(["--exact", name]).env(CHILD, name).env("FORGE_HOME", temp.path().join("forge")).env("CARGO_HOME", temp.path().join("cargo"));
        for var in ["FORGE_STORE", "CARGO_TARGET_DIR", "CARGO_BUILD_TARGET_DIR", "CARGO_BUILD_BUILD_DIR"] { cmd.env_remove(var); }
        let out = cmd.output().unwrap();
        let said = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success() && said.contains("test result: ok. 1 passed;"), "{name}: {}\n{said}{}", out.status, String::from_utf8_lossy(&out.stderr));
        false
    }

    fn fixture() -> (PrivateDir, PathBuf, PathBuf) {
        let temp = PrivateDir::new("disk-budget").unwrap();
        let root = temp.path().canonicalize().unwrap().join("demo");
        let (profile, path) = (root.join("target/debug"), root.join("target/debug/incremental/demo-123/s-abc-123-def"));
        put(&path.join("dep-graph.bin"), [7; 128]);
        put(&root.join("Cargo.toml"), "[workspace]\n");
        for name in CARGO_LOCKS { fs::write(profile.join(name), []).unwrap(); }
        fs::write(path.with_file_name("s-abc-123.lock"), []).unwrap();
        (temp, root, path)
    }

    fn publish(root: &Path, path: &Path) {
        let tmp = path.with_file_name(".forge-incr-tmp-test");
        fs::rename(path, &tmp).unwrap();
        record_at(root, &tmp, path);
        fs::rename(tmp, path).unwrap();
    }

    fn put(path: &Path, data: impl AsRef<[u8]>) { fs::create_dir_all(path.parent().unwrap()).unwrap(); fs::write(path, data).unwrap(); }
    fn link(src: &Path, dst: &Path) { fs::create_dir_all(dst.parent().unwrap()).unwrap(); fs::hard_link(src, dst).unwrap(); }
    fn published() -> (PrivateDir, PathBuf, PathBuf) { let (t, r, p) = fixture(); publish(&r, &p); (t, r, p) }
    fn check(path: &Path, expected: Option<&Session>, locks: &[(PathBuf, File)]) -> io::Result<Session> { session(path, expected, locks, &mut None) }
    fn scan_sessions(root: &Path) -> Vec<Session> { scan(root, &mut Seen::default()).unwrap().sessions }
    fn hold_lock(path: &Path) -> File { let f = File::options().read(true).write(true).create(true).open(path).unwrap(); f.lock().unwrap(); f }
    fn swap_empty(path: &Path, saved: &Path) { fs::rename(path, saved).unwrap(); fs::write(path, []).unwrap(); }
    fn keep_object(root: &Path, path: &Path) -> PathBuf {
        let (obj, out) = (path.join("cgu.o"), root.join("target/debug/deps/demo.cgu.abc.rcgu.o"));
        fs::write(&obj, [1; 1024]).unwrap();
        link(&obj, &out);
        out
    }

    const BAD_OBJ: &str = "an object has 2 other links, 1 of them kept Cargo outputs";

    #[test]
    fn linked_metadata_survives_replacement_and_timestamp_rules() {
        if !alone(linked_metadata_survives_replacement_and_timestamp_rules) { return; }
        let setup_meta = || {
            let (t, root, path) = fixture();
            let (meta, out) = (path.join("metadata.rmeta"), root.join("libdemo.rmeta"));
            fs::write(&meta, [1; 8192]).unwrap();
            fs::hard_link(&meta, &out).unwrap();
            publish(&root, &path);
            let locks = cargo_locks(&root, &root.join("target/debug")).unwrap();
            let plan = check(&path, None, &locks).unwrap();
            (t, path, meta, out, locks, plan)
        };
        let (_t, path, _meta, out, locks, plan) = setup_meta();
        assert_eq!((plan.bytes, plan.exclusive_blocks), (8192 + 128, path.join("dep-graph.bin").metadata().unwrap().blocks()));
        check(&path, Some(&plan), &locks).unwrap();
        assert!(!path.exists() && fs::read(&out).unwrap() == [1; 8192]);

        let (_t, path, meta, out, locks, plan) = setup_meta();
        fs::remove_file(&out).unwrap();
        fs::write(&out, "replacement").unwrap();
        assert!(check(&path, Some(&plan), &locks).is_err());
        let next = check(&path, None, &locks).unwrap();
        assert_eq!(next.exclusive_blocks, plan.exclusive_blocks + meta.metadata().unwrap().blocks());
        check(&path, Some(&next), &locks).unwrap();
        assert_eq!(fs::read_to_string(out).unwrap(), "replacement");

        let (_t, root, path) = fixture();
        let meta = path.join("metadata.rmeta");
        fs::write(&meta, b"before").unwrap();
        publish(&root, &path);
        for (edit, want) in [(false, 1), (true, 0)] {
            if edit { fs::write(&meta, b"edited").unwrap(); }
            File::open(&meta).unwrap().set_modified(UNIX_EPOCH).unwrap();
            assert_eq!(scan_sessions(&root).len(), want);
        }
    }

    #[test]
    fn kept_debugger_objects_and_invalid_hard_links() {
        if !alone(kept_debugger_objects_and_invalid_hard_links) { return; }
        let (_t, root, path) = fixture();
        let (profile, obj) = (root.join("target/debug"), path.join("cgu.o"));
        fs::write(&obj, [1; 8192]).unwrap();
        let outputs = [profile.join("deps/demo-123.cgu.abc.rcgu.o"), profile.join("examples/demo-123.cgu.abc.rcgu.o"), profile.join("build/demo/123/out/demo.cgu.def.rcgu.o")];
        for o in &outputs { link(&obj, o); }
        publish(&root, &path);
        let ws = scan(&root, &mut Seen::default()).unwrap();
        let [plan] = &ws.sessions[..] else { panic!("{:?}", ws.protected) };
        assert_eq!((&plan.outputs, plan.bytes, plan.exclusive_blocks), (&BTreeSet::from(outputs.clone()), 8192 + 128, path.join("dep-graph.bin").metadata().unwrap().blocks()));
        reclaim(&root, plan).unwrap();
        assert!(!path.exists() && outputs.iter().all(|o| fs::read(o).unwrap() == [1; 8192]));

        for name in ["metadata.rmeta", "object.o"] {
            let (_t, root, path) = fixture();
            let f = path.join(name);
            fs::write(&f, [1; 1024]).unwrap();
            link(&f, &root.join("alias"));
            if name == "metadata.rmeta" { link(&f, &root.join("extra")); }
            publish(&root, &path);
            assert!(scan_sessions(&root).is_empty(), "{name}");
        }
        for other in ["alias.rcgu.o", "target/debug/demo.cgu.abc.rcgu.o", "target/debug/deps/alias.o", "target/debug/build/demo/out/demo.cgu.abc.rcgu.o", "target/release/deps/demo.cgu.abc.rcgu.o", "target/debug/incremental/demo-123/s-xyz-456-def/cgu.o"] {
            let (_t, root, path) = fixture();
            let obj = path.join("cgu.o");
            fs::write(&obj, [1; 1024]).unwrap();
            for n in ["target/debug/deps/demo.cgu.abc.rcgu.o", other] { link(&obj, &root.join(n)); }
            publish(&root, &path);
            let ws = scan(&root, &mut Seen::default()).unwrap();
            assert!(ws.sessions.is_empty() && ws.protected[BAD_OBJ] == (1, path), "{other}");
        }
        for (file, rename_deps) in [("dep-graph.bin", true), ("cgu.o", false)] {
            let (_t, root, path) = fixture();
            let (f, elsewhere, deps) = (path.join(file), root.join("elsewhere"), root.join("target/debug/deps"));
            fs::write(&f, [1; 1024]).unwrap();
            link(&f, &elsewhere.join("demo.cgu.abc.rcgu.o"));
            if rename_deps { fs::rename(&elsewhere, deps).unwrap(); } else { symlink(&elsewhere, deps).unwrap(); }
            publish(&root, &path);
            assert!(scan_sessions(&root).is_empty(), "{file}");
        }
    }

    #[test]
    fn build_script_out_kept_search_failures_and_post_plan_mutation() {
        if !alone(build_script_out_kept_search_failures_and_post_plan_mutation) { return; }
        let kept_pub = || { let (t, r, p) = fixture(); let o = keep_object(&r, &p); publish(&r, &p); (t, r, p, o) };

        let (_t, root, path) = fixture();
        let (output, out) = (keep_object(&root, &path), root.join("target/debug/build/demo-123/out/out"));
        put(&out, "generated");
        publish(&root, &path);
        let ws = scan(&root, &mut Seen::default()).unwrap();
        assert!(ws.protected.is_empty());
        reclaim(&root, &ws.sessions[0]).unwrap();
        assert!(!path.exists() && fs::read(output).unwrap() == [1; 1024] && fs::read_to_string(out).unwrap() == "generated");

        let (_t, root, path) = fixture();
        let (output, elsewhere, profile) = (keep_object(&root, &path), root.join("elsewhere"), root.join("target/debug"));
        let (file, hidden, out) = (elsewhere.join("file"), elsewhere.join("demo.cgu.def.rcgu.o"), profile.join("build/demo-123/out/out"));
        link(&output, &hidden);
        put(&file, "keep me");
        fs::create_dir_all(out.parent().unwrap()).unwrap();
        let expected = HashMap::from([(id(&output.metadata().unwrap()), BTreeSet::from([output]))]);
        for target in [Path::new("nowhere"), Path::new("out"), &file, &elsewhere] {
            let _ = fs::remove_file(&out);
            symlink(target, &out).unwrap();
            assert_eq!(KeptObjects::list(&profile).unwrap().0, expected, "{target:?}");
        }
        publish(&root, &path);
        let ws = scan(&root, &mut Seen::default()).unwrap();
        assert!(ws.sessions.is_empty() && ws.protected[BAD_OBJ] == (1, path) && hidden.is_file() && out.is_symlink());

        let (_t, root, path, _out) = kept_pub();
        let (profile, build) = (root.join("target/debug"), root.join("target/debug/build"));
        fs::write(&build, "no directory").unwrap();
        let reason = format!("{} is linked or not a directory", build.display());
        let ws = scan(&root, &mut Seen::default()).unwrap();
        assert!(ws.sessions.is_empty() && ws.protected[&reason] == (1, path.clone()));
        let mut kept = None;
        assert_eq!(session(&path, None, &[], &mut kept).unwrap_err().to_string(), reason);
        fs::remove_file(&build).unwrap();
        assert_eq!(session(&path, None, &[], &mut kept).unwrap_err().to_string(), reason);
        assert_eq!(check(&path, None, &[]).unwrap().path, path);
        let unit = build.join("demo-123/out");
        fs::create_dir_all(unit.join("out")).unwrap();
        for dir in [unit.join("out"), unit] {
            fs::set_permissions(&dir, fs::Permissions::from_mode(0o000)).unwrap();
            let (readable, found) = (fs::read_dir(&dir).is_ok(), KeptObjects::list(&profile));
            fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
            if !readable { assert!(found.unwrap_err().to_string().contains(dir.to_str().unwrap())); }
        }
        assert_eq!(KeptObjects::list(&profile).unwrap().0.len(), 1);

        let changes: [fn(&Path, &Path); 3] = [|o, _| fs::remove_file(o).unwrap(), |o, r| fs::rename(o, r.join("alias")).unwrap(), |o, r| fs::hard_link(o, r.join("alias")).unwrap()];
        for mutate in changes {
            let (_t, root, path, output) = kept_pub();
            let sessions = scan_sessions(&root);
            assert_eq!(sessions.len(), 1);
            std::thread::sleep(Duration::from_millis(20));
            mutate(&output, &root);
            assert!(reclaim(&root, &sessions[0]).is_err() && scan_sessions(&root).is_empty() && fs::read(path.join("cgu.o")).unwrap() == [1; 1024]);
        }
    }

    #[test]
    fn parsing_planning_measurement_and_validation() {
        for bad in ["wrong 1 2 demo-123 s-abc-123", "token 1 2 ../demo s-abc-123", "token 1 2 demo-123 ../s-abc-123", "token 1 2 demo-123 s-abc-123 extra", "token 1 2 demo-123 s-abc-123-working", "token bad 2 demo-123 s-abc-123"] { assert!(WorkingSession::parse(bad, "token").is_none()); }
        assert_eq!(WorkingSession::parse("token 1 2 demo-123 s-abc-123", "token").unwrap().key, (1, 2));

        let opts = |s: &str| parse(&s.split_whitespace().map(str::to_owned).collect::<Vec<_>>());
        for bad in ["doctor --apply", "doctor --max-size -1", "doctor --workspace --apply", "doctor --workspace= --max-size 0", "doctor --workspace", "doctor --max-size 0 --apply --dry-run", "doctor --max-size 2 --max-size 0", "doctor --workspace-max-size 0 --aply", "clean --apply"] { assert!(opts(bad).is_none(), "{bad}"); }
        let o = opts("doctor --workspace one --workspace two --workspace-max-size 1M --max-size 2G").unwrap();
        assert_eq!((o.roots, o.each, o.global, o.apply), (vec![PathBuf::from("one"), PathBuf::from("two")], Some(1_000_000), Some(2_000_000_000), false));
        let inline = opts("doctor --workspace=one --workspace=a=b --workspace=-c --apply --max-size=0").unwrap();
        assert_eq!((inline.roots, inline.apply), (vec![PathBuf::from("one"), PathBuf::from("a=b"), PathBuf::from("-c")], true));
        let lim = opts("doctor --max-size=5G --workspace-max-size=2M").unwrap();
        assert_eq!((lim.global, lim.each, opts("doctor --max-size 0 --apply").unwrap().apply), (Some(5_000_000_000), Some(2_000_000), true));

        let mk_ws = |ages: &[u64]| Workspace {
            root: PathBuf::new(), usage: Usage { logical: ages.len() as u64 * 10, ..Usage::default() }, protected: BTreeMap::new(),
            sessions: ages.iter().map(|&n| Session { path: n.to_string().into(), used: UNIX_EPOCH + Duration::from_secs(n), bytes: 10, exclusive_blocks: 1, metadata_links: None, files: BTreeMap::new(), digest: [0; 32], linked: BTreeMap::new(), outputs: BTreeSet::new() }).collect(),
        };
        let wss = [mk_ws(&[9, 5, 7]), mk_ws(&[1, 8])];
        for (each, global, want) in [(None, None, &[][..]), (Some(20), None, &[(0, 1)][..]), (Some(20), Some(40), &[(0, 1)][..]), (Some(20), Some(25), &[(0, 1), (1, 0), (0, 2)][..]), (None, Some(40), &[(1, 0)][..])] { assert_eq!(plan(&wss, &Options { each, global, ..Options::default() }), want); }
        assert_eq!(stale_worktrees(b"worktree /one\0HEAD abc\0\0worktree /old\ncheckout\0prunable missing gitdir\0\0worktree /two\0locked reason\0\0"), [PathBuf::from("/old\ncheckout")]);

        // Metadata counted in store cannot pay for workspace budget.
        let (_t, root, path) = fixture();
        let (shared, meta) = (root.join("shared"), path.join("metadata.rmeta"));
        fs::write(&meta, [1; 8192]).unwrap();
        link(&meta, &shared.join("blob"));
        publish(&root, &path);
        let (mut seen, mut usage) = (Seen::default(), Usage::default());
        measure(&shared, 3, &mut seen, &mut usage).unwrap();
        let ws = scan_all(BTreeSet::from([root]), &mut seen).unwrap();
        assert_eq!((usage.logical, ws[0].usage.logical, ws[0].sessions.len()), (8192, 128, 0));
        assert!(ws[0].protected.contains_key("its metadata is also counted elsewhere"));

        let (temp, root, path) = fixture();
        let (mut seen, mut usage, shared) = (Seen::default(), Usage::default(), root.join("shared"));
        measure(&path.join("vanished"), 4, &mut seen, &mut usage).unwrap();
        let bad = root.join("Cargo.toml").join("bad");
        assert!(usage.skipped == 1 && measure(&bad, 4, &mut seen, &mut usage).unwrap_err().to_string().contains(bad.to_str().unwrap()));
        link(&path.join("dep-graph.bin"), &shared.join("blob"));
        symlink(&shared, path.join("link")).unwrap();
        measure(&shared, 3, &mut seen, &mut usage).unwrap();
        let ws = scan(&root, &mut seen).unwrap();
        assert_eq!((usage.logical, ws.usage.logical, ws.usage.skipped, ws.sessions.len(), available(&root).is_some()), (128, 0, 1, 0, true));
        for bad in ["..", ".", "", "abc/def", "/tmp", "a\0b"] { assert!(component(OsStr::new(bad)).is_err()); }
        for bad in ["s-abc-123-working", "s-abc--def", "s-abc-123.lock", "s-abc-a-more-abc"] { assert!(lock_name(Path::new(bad)).is_none()); }
        let link_root = temp.path().join("alias");
        symlink(&root, &link_root).unwrap();
        assert!(roots(&[link_root]).is_err() && roots(&[root.join("target/..")]).is_err() && roots(&[root.join("missing")]).is_err());
        let (target, outside) = (root.join("target"), root.join("outside"));
        fs::rename(&target, &outside).unwrap();
        symlink(&outside, &target).unwrap();
        assert!(scan(&root, &mut Seen::default()).is_err() && directory(&path).is_err());
    }

    #[test]
    fn locks_working_sessions_and_artifact_lock_rules() {
        if !alone(locks_working_sessions_and_artifact_lock_rules) { return; }
        let hardlink_blocks = |root: &Path, target: &Path| { let a = root.join("alias"); fs::hard_link(target, &a).unwrap(); assert!(scan_sessions(root).is_empty()); fs::remove_file(a).unwrap(); };
        let (_t, root, path) = fixture();
        let profile = root.join("target/debug");
        assert!(scan_sessions(&root).is_empty());
        publish(&root, &path);
        for lock in [profile.join(".cargo-lock"), profile.join(".cargo-build-lock"), profile.join(".cargo-artifact-lock"), root.join("target/.cargo-lock"), path.with_file_name("s-abc-123.lock")] {
            { let _h = hold_lock(&lock); assert!(scan_sessions(&root).is_empty(), "{}", lock.display()); }
            assert_eq!(scan_sessions(&root).len(), 1);
        }
        let (working, wlock) = (path.with_file_name("s-xyz-456-working"), path.with_file_name("s-xyz-456.lock"));
        put(&working.join("dep-graph.bin"), "partial");
        assert!(scan_sessions(&root).is_empty());
        fs::write(&wlock, []).unwrap();
        assert_eq!(scan_sessions(&root).len(), 1);
        { let _h = hold_lock(&wlock); assert!(scan_sessions(&root).is_empty()); }
        hardlink_blocks(&root, &wlock);
        for bad_dir in ["s-abc-123-working", "other-working"] {
            let d = path.with_file_name(bad_dir);
            fs::create_dir(&d).unwrap();
            assert!(scan_sessions(&root).is_empty(), "{bad_dir}");
            fs::remove_dir(&d).unwrap();
        }
        let locks = cargo_locks(&root, &profile).unwrap();
        let planned = check(&path, None, &locks).unwrap();
        { let _h = hold_lock(&wlock); assert!(check(&path, Some(&planned), &locks).is_err() && path.join("dep-graph.bin").exists()); }
        check(&path, Some(&planned), &locks).unwrap();
        assert!(!path.exists() && fs::read_to_string(working.join("dep-graph.bin")).unwrap() == "partial" && wlock.is_file());

        let (_t, root, path) = published();
        for f in [".cargo-lock", ".cargo-build-lock"] { fs::remove_file(root.join("target/debug").join(f)).unwrap(); }
        assert!(scan_sessions(&root).is_empty() && path.join("dep-graph.bin").exists());

        let (_t, root, path) = fixture();
        let (profile, artifact, build) = (root.join("target/debug"), root.join("target/debug/.cargo-artifact-lock"), root.join("target/debug/.cargo-build-lock"));
        fs::remove_file(&artifact).unwrap();
        publish(&root, &path);
        assert_eq!(scan_sessions(&root).len(), 1);
        fs::write(&artifact, []).unwrap();
        assert_eq!(scan_sessions(&root).len(), 1);
        { let _h = hold_lock(&artifact); assert!(scan_sessions(&root).is_empty()); }
        { let locks = cargo_locks(&root, &profile).unwrap(); let planned = check(&path, None, &locks).unwrap(); swap_empty(&artifact, &root.join("saved")); assert!(check(&path, Some(&planned), &locks).is_err()); }
        assert_eq!(scan_sessions(&root).len(), 1);
        hardlink_blocks(&root, &artifact);
        swap_empty(&build, &root.join("saved-build"));
        assert!(scan_sessions(&root).is_empty() && path.join("dep-graph.bin").exists());
    }

    #[test]
    fn receipts_post_plan_races_and_doctor_isolation() {
        if !alone(receipts_post_plan_races_and_doctor_isolation) { return; }
        let (_t, root, path) = fixture();
        publish(&root.join("other"), &path);
        assert!(scan_sessions(&root).is_empty());
        publish(&root, &path);
        let (orig, copy) = (check(&path, None, &[]).unwrap(), path.with_file_name("s-xyz-456-def"));
        put(&copy.with_file_name("s-xyz-456.lock"), []);
        fs::create_dir(&copy).unwrap();
        fs::copy(path.join("dep-graph.bin"), copy.join("dep-graph.bin")).unwrap();
        assert!(write_receipt(&directory(&copy).unwrap(), &orig.digest) && check(&copy, None, &[]).is_err());
        let extra = path.join("unexpected.txt");
        fs::write(&extra, "keep me").unwrap();
        assert!(scan_sessions(&root).is_empty() && fs::read_to_string(extra).unwrap() == "keep me");

        let (_t, root, path) = published();
        let (profile, locks) = (root.join("target/debug"), cargo_locks(&root, &root.join("target/debug")).unwrap());
        let orig = check(&path, None, &locks).unwrap();
        let working = path.with_file_name("s-def-123-working");
        fs::create_dir(&working).unwrap();
        assert!(check(&path, Some(&orig), &locks).is_err());
        fs::remove_dir(&working).unwrap();
        for lock in [profile.join(".cargo-build-lock"), path.with_file_name("s-abc-123.lock")] {
            let bak = lock.with_extension("saved");
            swap_empty(&lock, &bak);
            assert!(check(&path, Some(&orig), &locks).is_err());
            fs::rename(bak, &lock).unwrap();
        }
        let (sibling, file) = (path.with_file_name("saved"), path.join("dep-graph.bin"));
        fs::rename(&path, &sibling).unwrap();
        symlink(&sibling, &path).unwrap();
        assert!(check(&path, Some(&orig), &locks).is_err());
        fs::remove_file(&path).unwrap();
        fs::rename(&sibling, &path).unwrap();
        fs::rename(&file, &sibling).unwrap();
        fs::write(&file, [9; 128]).unwrap();
        assert!(check(&path, Some(&orig), &locks).is_err() && fs::read(&file).unwrap() == [9; 128]);
        fs::remove_file(&file).unwrap();
        symlink(&sibling, &file).unwrap();
        assert!(check(&path, Some(&orig), &locks).is_err() && fs::read(&sibling).unwrap() == [7; 128]);

        let (_t, root, path) = published();
        let opts = Options { global: Some(0), each: Some(0), apply: true, ..Options::default() };
        let wss = [scan(&root, &mut Seen::default()).unwrap()];
        fs::remove_dir_all(&path).unwrap();
        enforce(&wss, &opts, Seen::default()).unwrap();
        put(&path.join("dep-graph.bin"), "new");
        assert!(enforce(&wss, &opts, Seen::default()).is_err() && path.join("dep-graph.bin").exists());

        let (_t, root, path) = published();
        let opts = |apply| Options { roots: vec![root.clone(), root.clone()], global: Some(0), apply, ..Options::default() };
        assert_eq!(roots(&opts(false).roots).unwrap().len(), 1);
        doctor(opts(false)).unwrap();
        let planned = check(&path, None, &[]).unwrap();
        { let _h = hold_lock(&root.join("target/debug/.cargo-lock")); assert!(reclaim(&root, &planned).is_err() && doctor(opts(true)).is_err() && path.exists()); }
        let config = root.join(".cargo/config.toml");
        for bad in ["[build]\ntarget-dir='elsewhere'", "[build]\nbuild-dir='elsewhere'", "[invalid"] { put(&config, bad); assert!(doctor(opts(true)).is_err() && path.is_dir()); }
        fs::remove_file(config).unwrap();
        let (turn, held) = (take_turns(&BTreeSet::from([root.clone()]), Duration::ZERO), hold_lock(&root.join("target/debug/.cargo-lock")));
        let other = std::thread::spawn(move || { std::thread::sleep(Duration::from_millis(300)); drop((held, turn)); });
        doctor(opts(true)).unwrap();
        other.join().unwrap();
        assert!(!path.exists() && path.with_file_name("s-abc-123.lock").is_file());
    }
}
