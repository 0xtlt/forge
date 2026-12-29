//! Bounded inventories and verified staging. Never traverse a cached link.
//! Cache names come from directory entries, not paths supplied by a manifest.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Read, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt, symlink};
use std::path::{Component, Path, PathBuf};

use crate::{hash::Hasher, private_tmp::PrivateDir, store};

const MAX_FILES: usize = 96 * 1024;
pub(super) const MAX_DEPTH: usize = 64;
const MAX_BYTES: u64 = 2 << 30;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Source,
    Checkout,
    Toolchain,
    Work,
    Install,
}

pub(super) struct Snapshot {
    pub digest: String,
    pub size: u64,
    pub entries: usize,
    pub files: BTreeMap<PathBuf, blake3::Hash>,
}

pub(super) fn relative(path: &Path) -> bool {
    !path.as_os_str().is_empty() && path.components().all(|c| matches!(c, Component::Normal(_)))
}

fn invalid() -> io::Error {
    io::Error::other("unverified cache tree")
}

pub(super) fn private(dir: &Path) -> Option<()> {
    let md = fs::symlink_metadata(dir).ok()?;
    // SAFETY: geteuid has no preconditions.
    (md.is_dir()
        && md.uid() == unsafe { libc::geteuid() }
        && md.mode() & 0o077 == 0
        && dir.canonicalize().ok()? == dir)
        .then_some(())
}

pub(super) fn create(dir: &Path) -> Option<()> {
    match fs::DirBuilder::new().mode(0o700).create(dir) {
        Ok(()) => (),
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => (),
        Err(_) => return None,
    }
    private(dir)
}

/// The same Zig install run under a different creation mask can have
/// different permissions. Observe the effective mode in a private directory
/// without changing the process-wide umask.
pub(super) fn creation_mode(out: &Path) -> Option<u32> {
    use std::os::unix::fs::OpenOptionsExt;
    let tmp = PrivateDir::new_in(out, "zig-mode").ok()?;
    let probe = fs::File::options()
        .create_new(true)
        .write(true)
        .mode(0o777)
        .open(tmp.path().join("probe"))
        .ok()?;
    Some(probe.metadata().ok()?.mode() & 0o777)
}

struct Walk<'a> {
    root: &'a Path,
    copy: Option<&'a Path>,
    exclude: Option<&'a Path>,
    kind: Kind,
    hash: Hasher,
    size: u64,
    count: usize,
    files: BTreeMap<PathBuf, blake3::Hash>,
    buffer: Vec<u8>,
}

impl Walk<'_> {
    fn visit(&mut self, rel: &Path, depth: usize) -> io::Result<()> {
        self.count += 1;
        if depth > MAX_DEPTH || self.count > MAX_FILES {
            return Err(invalid());
        }
        let path = self.root.join(rel);
        let dest = self.copy.map(|dir| dir.join(rel));
        let md = fs::symlink_metadata(&path)?;
        let mode = md.mode() & 0o7777;
        let before = store::FileIdentity::from_metadata(&md).ok_or_else(invalid)?;
        // SAFETY: geteuid has no preconditions.
        let uid = unsafe { libc::geteuid() };
        if (md.uid() != uid && !(self.kind == Kind::Toolchain && md.uid() == 0))
            || mode & 0o7000 != 0
        {
            return Err(invalid());
        }
        self.hash.field(rel.as_os_str().as_encoded_bytes());
        self.hash.field(mode.to_le_bytes());
        if md.is_dir() {
            self.hash.field("directory");
            if let Some(to) = &dest {
                fs::DirBuilder::new().mode(0o700).create(to)?;
            }
            let mut names = fs::read_dir(&path)?
                .take(MAX_FILES - self.count + 1)
                .map(|entry| entry.map(|e| e.file_name()))
                .collect::<io::Result<Vec<_>>>()?;
            if names.len() > MAX_FILES - self.count {
                return Err(invalid());
            }
            names.sort_unstable();
            for name in names {
                // A Git index contains checkout timestamps and inode numbers.
                // Only the working cache can ignore that bookkeeping: Zig
                // still runs and observes the current repository itself.
                if self.kind == Kind::Checkout && depth == 0 && name == ".git" {
                    continue;
                }
                let child = rel.join(name);
                if self.exclude != Some(&child) {
                    self.visit(&child, depth + 1)?;
                }
            }
        } else if md.is_file() {
            self.hash.field("file");
            self.size = self
                .size
                .checked_add(md.len())
                .filter(|n| *n <= MAX_BYTES)
                .ok_or_else(invalid)?;
            let mut file = store::open_regular(&path)?;
            if store::FileIdentity::from_file(&file) != Some(before) {
                return Err(invalid());
            }
            let mut output = dest
                .as_ref()
                .map(|to| store::create_private_file(to))
                .transpose()?;
            let mut hash = blake3::Hasher::new();
            let mut left = md.len();
            while left != 0 {
                let limit = self.buffer.len().min(left as usize);
                let buf = &mut self.buffer[..limit];
                file.read_exact(buf)?;
                hash.update(buf);
                if let Some(file) = &mut output {
                    file.write_all(buf)?;
                }
                left -= limit as u64;
            }
            let digest = hash.finalize();
            self.hash.field(digest.as_bytes());
            let archive = self.kind == Kind::Work
                && rel.starts_with("local/o")
                && matches!(
                    rel.extension().and_then(|ext| ext.to_str()),
                    Some("a" | "lib")
                );
            if (matches!(self.kind, Kind::Source | Kind::Install) || archive) && self.copy.is_none()
            {
                self.files.insert(rel.to_owned(), digest);
            }
        } else if md.is_symlink() && matches!(self.kind, Kind::Install | Kind::Work) {
            let target = fs::read_link(&path)?;
            if !relative(&target) || !path.canonicalize()?.starts_with(self.root) || !path.is_file()
            {
                return Err(invalid());
            }
            self.hash.field("link");
            self.hash.field(target.as_os_str().as_encoded_bytes());
            if let Some(to) = &dest {
                symlink(target, to)?;
            }
        } else {
            return Err(invalid());
        }
        if let Some(to) = dest
            && !md.is_symlink()
        {
            fs::set_permissions(to, fs::Permissions::from_mode(mode))?;
        }
        if store::FileIdentity::from_metadata(&fs::symlink_metadata(&path)?) != Some(before) {
            return Err(invalid());
        }
        Ok(())
    }
}

fn walk(root: &Path, kind: Kind, copy: Option<&Path>, exclude: Option<&Path>) -> Option<Snapshot> {
    if !fs::symlink_metadata(root).ok()?.is_dir() || root.canonicalize().ok()? != root {
        return None;
    }
    let mut walk = Walk {
        root,
        copy,
        exclude,
        kind,
        hash: Hasher::derive_key("forge zig tree v1"),
        size: 0,
        count: 0,
        files: BTreeMap::new(),
        buffer: vec![0; 128 * 1024],
    };
    walk.visit(Path::new(""), 0).ok()?;
    Some(Snapshot {
        digest: walk.hash.hex(),
        size: walk.size,
        entries: walk.count,
        files: walk.files,
    })
}

pub(super) fn snapshot(root: &Path, kind: Kind) -> Option<Snapshot> {
    walk(root, kind, None, None)
}

/// Cargo can be writing to a target directory below the package root
/// concurrently. Never exclude a directory merely because of its name.
pub(super) fn project(root: &Path, kind: Kind, target: Option<&Path>) -> Option<Snapshot> {
    walk(root, kind, None, target)
}

/// Copy before publishing, with no mutable files shared with the cache.
/// Existing prefixes belong to the caller, including empty directories.
pub(super) fn publish(source: &Path, dest: &Path, expected: &str) -> Option<()> {
    let parent = dest.parent()?;
    if parent.canonicalize().ok()? != parent || dest.try_exists().ok()? {
        return None;
    }
    let staging = PrivateDir::new_in(parent, "zig").ok()?;
    let tree = staging.path().join("install");
    let read = walk(source, Kind::Install, Some(&tree), None)?;
    if read.digest != expected || snapshot(&tree, Kind::Install)?.digest != expected {
        return None;
    }
    rename_new(&tree, dest)
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn rename_new(from: &Path, to: &Path) -> Option<()> {
    use std::ffi::CString;
    let from = CString::new(from.as_os_str().as_encoded_bytes()).ok()?;
    let to = CString::new(to.as_os_str().as_encoded_bytes()).ok()?;
    // SAFETY: both paths are live, NUL-terminated strings. Neither call
    // replaces an entry created concurrently in the destination directory.
    #[cfg(target_os = "linux")]
    let status = unsafe {
        libc::renameat2(
            libc::AT_FDCWD,
            from.as_ptr(),
            libc::AT_FDCWD,
            to.as_ptr(),
            libc::RENAME_NOREPLACE,
        )
    };
    #[cfg(target_os = "macos")]
    let status = unsafe { libc::renamex_np(from.as_ptr(), to.as_ptr(), libc::RENAME_EXCL) };
    (status == 0).then_some(())
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn rename_new(_from: &Path, _to: &Path) -> Option<()> {
    None
}
