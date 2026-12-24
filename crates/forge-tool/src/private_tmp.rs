//! Owner-only temporary directories safe against symlink squatting in shared `/tmp`.

use std::collections::hash_map::RandomState;
use std::fs::{self, File};
use std::hash::{BuildHasher, Hasher};
use std::io;
#[cfg(unix)]
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// Fresh owner-only (`0700`) directory under a safe parent, removed on drop.
#[derive(Debug)]
pub struct PrivateDir {
    path: PathBuf,
}

impl PrivateDir {
    pub fn new(tag: &str) -> io::Result<PrivateDir> {
        PrivateDir::new_in(&std::env::temp_dir(), tag)
    }

    pub fn new_in(parent: &Path, tag: &str) -> io::Result<PrivateDir> {
        check_parent(parent)?;
        let mut last = None;
        for _ in 0..64 {
            let path = parent.join(format!("forge-{tag}-{:032x}", random_u128()));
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

    pub fn keep(mut self) -> PathBuf {
        std::mem::take(&mut self.path)
    }

    /// Creates `name` with `O_CREAT|O_EXCL` (`0600` on Unix), refusing existing files or symlinks.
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
        if !self.path.as_os_str().is_empty() {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

/// Requires `parent` to be owned by euid with no untrusted writers, or sticky and owned by root/euid.
#[cfg(unix)]
fn check_parent(parent: &Path) -> io::Result<()> {
    use std::os::unix::fs::MetadataExt;
    let meta = fs::metadata(parent)?;
    if !meta.is_dir() {
        return Err(io::Error::new(io::ErrorKind::NotADirectory, format!("{} is not a directory", parent.display())));
    }
    let (mode, uid) = (meta.mode(), meta.uid());
    let writers = crate::trust::Writers::current();
    let private = uid == writers.euid && !writers.others_can_write(mode, meta.gid());
    let sticky = mode & 0o1000 != 0 && (uid == 0 || uid == writers.euid);
    if private || sticky {
        Ok(())
    } else {
        Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "temporary directory {} (mode {:o}, uid {}) is not private or root/self-owned sticky; set TMPDIR to a private directory",
                parent.display(),
                mode & 0o7777,
                uid
            ),
        ))
    }
}

#[cfg(not(unix))]
fn check_parent(_parent: &Path) -> io::Result<()> {
    Ok(())
}

/// 128 unpredictable bits from `/dev/urandom` on Unix, falling back to `RandomState` + pid/counter/time.
pub(crate) fn random_u128() -> u128 {
    #[cfg(unix)]
    {
        let mut bytes = [0u8; 16];
        if File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut bytes)).is_ok() {
            return u128::from_ne_bytes(bytes);
        }
    }
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let half = |salt: u64| {
        let mut h = RandomState::new().build_hasher();
        h.write_u64(salt);
        h.write_u32(std::process::id());
        h.write_u64(n);
        h.write_u128(nanos);
        h.finish()
    };
    (u128::from(half(0)) << 64) | u128::from(half(1))
}

fn create_private_dir(path: &Path) -> io::Result<()> {
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.create(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn parent_dir(name: &str) -> PathBuf {
        let dir = crate::store::test_dir(name);
        #[cfg(unix)]
        fs::set_permissions(&dir, std::os::unix::fs::PermissionsExt::from_mode(0o700)).unwrap();
        dir
    }

    #[test]
    fn fresh_owner_only_and_removed_on_drop() {
        let parent = parent_dir("private-tmp-fresh");
        let (a, b) = (PrivateDir::new_in(&parent, "t").unwrap(), PrivateDir::new_in(&parent, "t").unwrap());
        assert_ne!(a.path(), b.path());
        let meta = fs::symlink_metadata(a.path()).unwrap();
        assert!(meta.is_dir());
        a.create_file("x").unwrap().write_all(b"data").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(meta.permissions().mode() & 0o777, 0o700);
            assert_eq!(fs::metadata(a.path().join("x")).unwrap().permissions().mode() & 0o777, 0o600);
        }
        let (pa, pb) = (a.path().to_path_buf(), b.path().to_path_buf());
        drop((a, b));
        assert!(!pa.exists() && !pb.exists());
        fs::remove_dir_all(&parent).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn symlinks_and_parent_permissions() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        let root = parent_dir("private-tmp-unix");
        let victim = root.join("victim");
        fs::write(&victim, b"keep").unwrap();
        let squat = root.join("squat");
        std::os::unix::fs::symlink(&victim, &squat).unwrap();
        assert_eq!(create_private_dir(&squat).unwrap_err().kind(), io::ErrorKind::AlreadyExists);
        let dir = PrivateDir::new_in(&root, "t").unwrap();
        std::os::unix::fs::symlink(&victim, dir.path().join("out.o")).unwrap();
        assert_eq!(dir.create_file("out.o").unwrap_err().kind(), io::ErrorKind::AlreadyExists);
        drop(dir);
        assert_eq!(fs::read(&victim).unwrap(), b"keep");

        let shared = root.join("shared");
        fs::create_dir(&shared).unwrap();
        let chmod = |mode| fs::set_permissions(&shared, fs::Permissions::from_mode(mode)).unwrap();
        chmod(0o777);
        assert_eq!(PrivateDir::new_in(&shared, "t").unwrap_err().kind(), io::ErrorKind::PermissionDenied);
        assert_eq!(fs::read_dir(&shared).unwrap().count(), 0);
        chmod(0o775);
        let gid = fs::metadata(&shared).unwrap().gid();
        match PrivateDir::new_in(&shared, "t") {
            Ok(_) => assert!(crate::trust::Writers::current().group(gid)),
            Err(e) => assert!(e.kind() == io::ErrorKind::PermissionDenied && !crate::trust::Writers::current().group(gid), "{e}"),
        }
        for mode in [0o1777, 0o700] {
            chmod(mode);
            drop(PrivateDir::new_in(&shared, "t").unwrap());
        }
        fs::remove_dir_all(&root).unwrap();
    }
}
