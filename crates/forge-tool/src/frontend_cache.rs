//! The shared frontend directories live outside the content-addressed Store.
//! Lock the directory itself, which collection never replaces. A collector
//! must exclude both holders and waiters before unlinking entry lock files.
use crate::store::{self, GcOpts};
use std::fs::{self, File, TryLockError};
use std::io;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::time::SystemTime;

pub(crate) const SWIFT: &str = "swift-modules";
pub(crate) const ZIG: &str = "zig-queries";

fn directory(path: &Path) -> io::Result<File> {
    File::options()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
        .open(path)
}

pub(crate) fn lease(root: &Path) -> io::Result<File> {
    store::create_private_dir_all(root)?;
    let dir = directory(root)?;
    dir.lock_shared()?;
    Ok(dir)
}

// Age entries by last use, including a Store hit that never runs swiftc.
pub(crate) fn touch(path: &Path) {
    if let Ok(file) = File::options()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
    {
        let _ = file.set_modified(SystemTime::now());
    }
}

fn size(path: &Path) -> io::Result<u64> {
    let mut pending = vec![path.to_owned()];
    let mut bytes = 0u64;
    while let Some(p) = pending.pop() {
        let md = fs::symlink_metadata(&p)?;
        if md.is_dir() {
            for entry in fs::read_dir(p)? {
                pending.push(entry?.path());
            }
        } else if md.is_file() {
            bytes = bytes.saturating_add(md.len());
        }
    }
    Ok(bytes)
}

/// Honor existing per-key locks as well, including writers from older builds.
fn idle(path: &Path) -> io::Result<Option<File>> {
    let file = File::options()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)?;
    if !file.metadata()?.is_file() {
        return Ok(None);
    }
    match file.try_lock() {
        Ok(()) => Ok(Some(file)),
        Err(TryLockError::WouldBlock) => Ok(None),
        Err(TryLockError::Error(e)) => Err(e),
    }
}

pub(crate) fn gc(home: &Path, name: &str, opts: &GcOpts) -> io::Result<()> {
    let cache = home.join("cache");
    let root = cache.join(name);
    if cache.is_symlink() || root.is_symlink() || !root.try_exists()? {
        return Ok(());
    }
    let dir = directory(&root)?;
    match dir.try_lock() {
        Ok(()) => {}
        Err(TryLockError::WouldBlock) => {
            println!("skipped busy {name} cache");
            return Ok(());
        }
        Err(TryLockError::Error(e)) => return Err(e),
    }

    let mut entries = Vec::new();
    let mut total = 0u64;
    for entry in fs::read_dir(&root)? {
        let entry = entry?;
        let file = entry.file_name();
        let Some(key) = file.to_str() else { continue };
        let path = entry.path();
        let kind = entry.file_type()?;
        if let Some(id) = key.strip_suffix(".lock") {
            if kind.is_file()
                && store::valid_blob_id(id)
                && !root.join(id).try_exists()?
                && let Some(_guard) = idle(&path)?
            {
                fs::remove_file(path)?;
            }
            continue;
        }
        let expected = if name == SWIFT { kind.is_dir() } else { kind.is_file() };
        if !store::valid_blob_id(key) || !expected {
            continue;
        }
        let bytes = size(&path)?;
        total = total.saturating_add(bytes);
        entries.push((entry.metadata()?.modified()?, path, bytes));
    }
    let now = SystemTime::now();
    let before = total;
    let mut removed = 0;
    entries.sort_unstable();
    for (modified, path, bytes) in entries {
        let old = opts
            .older_than
            .is_some_and(|age| now.duration_since(modified).is_ok_and(|d| d >= age));
        if !opts.all && !old && !opts.max_bytes.is_some_and(|max| max == 0 || total > max) {
            break;
        }
        let lock = path.with_added_extension("lock");
        if lock.is_symlink() {
            continue;
        }
        let guard = match idle(&lock) {
            Ok(Some(file)) => Some(file),
            Ok(None) => continue,
            Err(e) if e.kind() == io::ErrorKind::NotFound => None,
            Err(e) => return Err(e),
        };
        if name == SWIFT {
            fs::remove_dir_all(path)?;
        } else {
            fs::remove_file(path)?;
        }
        if guard.is_some() {
            fs::remove_file(lock)?;
        }
        removed += 1;
        total = total.saturating_sub(bytes);
    }
    if removed > 0 {
        println!(
            "removed {removed} {name} entries ({}), {} left",
            store::human(before - total),
            store::human(total)
        );
    }
    Ok(())
}
