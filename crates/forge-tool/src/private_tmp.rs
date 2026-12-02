//! Private temporary directories.
//!
//! A file at a predictable path in a shared temporary directory (`/tmp`)
//! can be squatted by another local user: a symlink planted there sends a
//! write to a file of the victim's choosing. A [`PrivateDir`] is created
//! fresh (`mkdir` never follows a symlink and fails on any existing entry),
//! readable by its owner only, and removed with its contents when dropped.

use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// A fresh directory only its owner can open, removed on drop.
#[derive(Debug)]
pub struct PrivateDir {
    path: PathBuf,
}

impl PrivateDir {
    /// A new directory `forge-<tag>-…` in the system's temporary directory.
    pub fn new(tag: &str) -> io::Result<PrivateDir> {
        PrivateDir::new_in(&std::env::temp_dir(), tag)
    }

    /// A new directory `forge-<tag>-…` in `parent`, under a name nobody
    /// could have guessed ahead: never an entry that was already there.
    pub fn new_in(parent: &Path, tag: &str) -> io::Result<PrivateDir> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let mut last = None;
        for _ in 0..64 {
            let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = parent.join(format!("forge-{tag}-{}-{n}-{nanos:x}", std::process::id()));
            match create_private_dir(&path) {
                Ok(()) => return Ok(PrivateDir { path }),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => last = Some(e),
                Err(e) => return Err(e),
            }
        }
        Err(last.unwrap_or_else(|| io::Error::other("no fresh temporary directory")))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Creates the file `name` in the directory, failing if anything
    /// (a symlink included) is already there.
    pub fn create_file(&self, name: &str) -> io::Result<File> {
        let mut options = File::options();
        options.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        options.open(self.path.join(name))
    }
}

impl Drop for PrivateDir {
    fn drop(&mut self) {
        // Does not follow symlinks inside the directory.
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// `mkdir path` with mode `0700`: fails if `path` exists, even as a
/// dangling symlink.
fn create_private_dir(path: &Path) -> io::Result<()> {
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.create(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn private_dirs_are_fresh_owner_only_and_removed_on_drop() {
        let parent = crate::store::test_dir("private-tmp-fresh");
        let a = PrivateDir::new_in(&parent, "t").unwrap();
        let b = PrivateDir::new_in(&parent, "t").unwrap();
        assert_ne!(a.path(), b.path());
        let meta = fs::symlink_metadata(a.path()).unwrap();
        assert!(meta.is_dir());
        #[cfg(unix)]
        assert_eq!(std::os::unix::fs::PermissionsExt::mode(&meta.permissions()) & 0o777, 0o700);
        a.create_file("x").unwrap().write_all(b"data").unwrap();
        #[cfg(unix)]
        assert_eq!(std::os::unix::fs::PermissionsExt::mode(&fs::metadata(a.path().join("x")).unwrap().permissions()) & 0o777, 0o600);
        let (pa, pb) = (a.path().to_path_buf(), b.path().to_path_buf());
        drop((a, b));
        assert!(!pa.exists() && !pb.exists());
        fs::remove_dir_all(&parent).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn planted_symlinks_are_not_followed() {
        let parent = crate::store::test_dir("private-tmp-symlink");
        let victim = parent.join("victim");
        fs::write(&victim, b"keep").unwrap();
        // A symlink squatting the directory's path: `mkdir` refuses it.
        let squat = parent.join("squat");
        std::os::unix::fs::symlink(&victim, &squat).unwrap();
        assert_eq!(create_private_dir(&squat).unwrap_err().kind(), io::ErrorKind::AlreadyExists);
        // A symlink squatting a file's path: not opened through.
        let dir = PrivateDir::new_in(&parent, "t").unwrap();
        std::os::unix::fs::symlink(&victim, dir.path().join("out.o")).unwrap();
        assert_eq!(dir.create_file("out.o").unwrap_err().kind(), io::ErrorKind::AlreadyExists);
        // Removing the directory removes the symlink, not what it points to.
        drop(dir);
        assert_eq!(fs::read(&victim).unwrap(), b"keep");
        fs::remove_dir_all(&parent).unwrap();
    }
}
