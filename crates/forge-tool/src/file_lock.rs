//! A lock on a file, released when its holder lets go of it.

use std::fs::File;
use std::io;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicBool, Ordering};

/// A file locked for this process alone, unlocked when this is dropped.
///
/// Unlocked, not left to the close: the lock belongs to the open file, and
/// a child forked by any thread shares that file until its `exec` closes
/// the descriptor. Closing ours alone leaves the lock held until then, and
/// whoever waits for it waits for that child too. Where that is the point,
/// see [`LockedFile::leave_to_children`].
#[derive(Debug)]
pub struct LockedFile {
    file: File,
    left: AtomicBool,
}

impl LockedFile {
    /// Lock a stable sibling while a cache entry is read and replaced.
    /// The entry itself changes inode on each atomic publication.
    #[cfg(unix)]
    pub fn cache_entry(path: &std::path::Path) -> io::Result<LockedFile> {
        let lock = path.with_added_extension("lock");
        let file = crate::store::with_private_parent(&lock, || {
            File::options().create(true).truncate(false).write(true).open(&lock)
        })?;
        Self::exclusive(file)
    }

    /// Waits for the exclusive lock on `file`.
    pub fn exclusive(file: File) -> io::Result<LockedFile> {
        file.lock()?;
        Ok(LockedFile { file, left: AtomicBool::new(false) })
    }

    /// From now on, dropping this only closes the file. The lock lasts until
    /// the last process that shares the file ends.
    #[cfg(unix)]
    pub fn leave_to_children(&self) {
        self.left.store(true, Ordering::Relaxed);
    }
}

impl Deref for LockedFile {
    type Target = File;

    fn deref(&self) -> &File {
        &self.file
    }
}

impl DerefMut for LockedFile {
    fn deref_mut(&mut self) -> &mut File {
        &mut self.file
    }
}

impl Drop for LockedFile {
    fn drop(&mut self) {
        if !self.left.load(Ordering::Relaxed) {
            let _ = self.file.unlock();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::private_tmp::PrivateDir;

    /// The lock is free as soon as its holder is dropped, whoever else
    /// still has the open file: a child forked meanwhile has it until its
    /// `exec`, as the clone has it here.
    #[test]
    fn a_dropped_lock_is_free_while_its_open_file_is_shared() {
        let dir = PrivateDir::new("file-lock").unwrap();
        let path = dir.path().join("lock");
        let open = || File::options().read(true).write(true).create(true).truncate(false).open(&path).unwrap();
        let held = LockedFile::exclusive(open()).unwrap();
        let forked = held.try_clone().unwrap();
        let other = open();
        assert!(other.try_lock().is_err());
        drop(held);
        other.try_lock().expect("the lock outlived its holder");
        drop(forked);
    }

    #[cfg(unix)]
    #[test]
    fn a_lock_left_to_children_ends_with_the_last() {
        let dir = PrivateDir::new("file-lock").unwrap();
        let path = dir.path().join("lock");
        let open = || File::options().read(true).write(true).create(true).truncate(false).open(&path).unwrap();
        let held = LockedFile::exclusive(open()).unwrap();
        let children = [held.try_clone().unwrap(), held.try_clone().unwrap()];
        held.leave_to_children();
        drop(held);
        let other = open();
        for child in children {
            assert!(other.try_lock().is_err());
            drop(child);
        }
        // Waits, as a child that another test forks now has it until its `exec`.
        other.lock().unwrap();
    }
}
