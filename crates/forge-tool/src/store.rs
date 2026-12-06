//! The shared build store (`FORGE_STORE`, else `[store] path` in a `.forge/config.toml`, else `~/.forge/store`).
//!
//! ```text
//! <store>/v1/blobs/ab/<sha256>          one file per distinct output content
//! <store>/v1/units/ab/<K1>/<K2>         manifest of one compiled unit
//! <store>/v1/stats.log                  one line per hit / stored unit
//! ```
//!
//! Blobs are content-addressed, so identical outputs are stored once.
//! Manifests are addressed by the unit's inputs (see `wrapper.rs`). Files
//! enter and leave the store with APFS `clonefile`: the project's `target/`
//! and the store share the same disk blocks, copy-on-write, so neither can
//! corrupt the other. Off APFS (or across volumes) it degrades to a copy.
//!
//! Integrity: every blob is named by the SHA-256 of its content and every
//! manifest records the digest and size of each output, so all reads are
//! verified before anything reaches a target directory. `forge store verify`
//! audits a whole store and moves damaged or tampered entries to
//! `<store>/v1/quarantine`; with `FORGE_STORE_VERIFY=1` a build does the same
//! for any entry that fails verification on read (and says so on stderr).
//!
//! Hardening: the directories the store creates are private to their owner
//! (`0700` on Unix), the files it writes are created afresh (`O_EXCL`, `0600`
//! for manifests and logs) and renamed into place, store files are opened
//! without following symbolic links, and keys and blob names must be
//! lowercase SHA-256 hex so they can never name a path outside their shard.

use std::borrow::Cow;
use std::collections::HashMap;
#[cfg(target_os = "macos")]
use std::ffi::CString;
use std::ffi::OsString;
use std::fmt::{self, Write as _};
use std::fs;
use std::io::{self, Read, Write};
#[cfg(target_os = "macos")]
use std::os::unix::ffi::OsStrExt;
#[cfg(unix)]
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::sha256;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Method {
    Clone,
    Copy,
}

impl Method {
    pub fn name(self) -> &'static str {
        match self {
            Method::Clone => "clone",
            Method::Copy => "copy",
        }
    }
}

#[cfg(target_os = "macos")]
fn clone_file(src: &Path, dst: &Path) -> io::Result<()> {
    use std::ffi::{c_char, c_int};
    unsafe extern "C" {
        fn clonefile(src: *const c_char, dst: *const c_char, flags: u32) -> c_int;
    }
    if std::env::var_os("FORGE_STORE_NO_CLONE").is_some() {
        return Err(io::ErrorKind::Unsupported.into());
    }
    let s = CString::new(src.as_os_str().as_bytes())?;
    let d = CString::new(dst.as_os_str().as_bytes())?;
    // Clone a link at `src` as a link (which the callers then reject as not
    // a regular file), never the file it points to.
    const CLONE_NOFOLLOW: u32 = 0x0001;
    // SAFETY: both are valid NUL-terminated paths.
    if unsafe { clonefile(s.as_ptr(), d.as_ptr(), CLONE_NOFOLLOW) } == 0 { Ok(()) } else { Err(io::Error::last_os_error()) }
}

#[cfg(not(target_os = "macos"))]
fn clone_file(_src: &Path, _dst: &Path) -> io::Result<()> {
    Err(io::ErrorKind::Unsupported.into())
}

#[cfg(target_os = "macos")]
fn can_replace_clone(path: &Path) -> bool {
    use std::ffi::{c_char, c_int, c_void};
    unsafe extern "C" {
        fn listxattr(path: *const c_char, names: *mut c_char, size: usize, options: c_int) -> isize;
        fn acl_get_link_np(path: *const c_char, acl_type: c_int) -> *mut c_void;
        fn acl_free(acl: *mut c_void) -> c_int;
    }
    const XATTR_NOFOLLOW: c_int = 1;
    const ACL_TYPE_EXTENDED: c_int = 0x100;
    let Ok(path) = CString::new(path.as_os_str().as_bytes()) else { return false };
    // An output's path can carry attributes and access rules independently
    // of its contents. Only reclone plain files.
    // SAFETY: path is NUL-terminated and the query passes no output buffer.
    unsafe {
        if listxattr(path.as_ptr(), std::ptr::null_mut(), 0, XATTR_NOFOLLOW) != 0 {
            return false;
        }
        let acl = acl_get_link_np(path.as_ptr(), ACL_TYPE_EXTENDED);
        if acl.is_null() {
            // Darwin reports ENOENT for an existing file without an ACL.
            return io::Error::last_os_error().kind() == io::ErrorKind::NotFound;
        }
        acl_free(acl);
        false
    }
}

/// Copy-on-write clone of `src` at `dst` (which must not exist), or a plain
/// copy where the filesystem cannot clone.
pub fn clone_or_copy(src: &Path, dst: &Path) -> io::Result<Method> {
    // `clone_file` would clone a link as a link: copy what it points to.
    if fs::symlink_metadata(src).is_ok_and(|md| md.is_file()) && clone_file(src, dst).is_ok() {
        return Ok(Method::Clone);
    }
    copy_new(src, dst)?;
    Ok(Method::Copy)
}

/// Copies `src` to a new file `dst`, with `src`'s permissions. Unlike
/// [`fs::copy`] it fails on any entry already at `dst` (a planted symlink
/// included) instead of writing through it.
pub fn copy_new(src: &Path, dst: &Path) -> io::Result<u64> {
    let mut from = open_nonblocking(src, false)?;
    let perms = from.metadata()?.permissions();
    let mut options = fs::File::options();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, perms.mode() & 0o777);
    let mut to = options.open(dst)?;
    let result = io::copy(&mut from, &mut to).and_then(|n| to.set_permissions(perms).map(|()| n));
    if result.is_err() {
        drop(to);
        let _ = fs::remove_file(dst);
    }
    result
}

/// Opens an existing store file for reading without following a symbolic
/// link at its last component, and checks that what was opened is a
/// regular file (checked on the descriptor, so it cannot be swapped between
/// the check and the read).
pub(crate) fn open_regular(path: &Path) -> io::Result<fs::File> {
    open_nonblocking(path, true)
}

/// Opens `path` for reading and checks, on the descriptor, that it is a
/// regular file. On Unix the open does not block (`O_NONBLOCK`): a FIFO or
/// a device planted where a file belongs would otherwise hang the open or
/// the read until some writer shows up. Blocking reads are restored once
/// the descriptor is known to be a regular file. `no_follow`: a symbolic
/// link at the last component is refused (`O_NOFOLLOW`).
fn open_nonblocking(path: &Path, no_follow: bool) -> io::Result<fs::File> {
    let mut options = fs::File::options();
    options.read(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::custom_flags(&mut options, libc::O_NONBLOCK | if no_follow { libc::O_NOFOLLOW } else { 0 });
    #[cfg(not(unix))]
    let _ = no_follow;
    let file = options.open(path).map_err(|e| {
        // ELOOP: the last component is a symlink.
        #[cfg(unix)]
        if no_follow && e.raw_os_error() == Some(libc::ELOOP) {
            return io::Error::new(io::ErrorKind::InvalidData, "store entry is a symbolic link");
        }
        e
    })?;
    if !file.metadata()?.is_file() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not a regular store file"));
    }
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        let fd = file.as_raw_fd();
        // SAFETY: `fd` is open for the lifetime of `file`.
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        if flags < 0 || unsafe { libc::fcntl(fd, libc::F_SETFL, flags & !libc::O_NONBLOCK) } < 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(file)
}

/// `mkdir -p` whose new directories are private to their owner (`0700` on
/// Unix). Existing directories keep their mode: a store shared on purpose
/// stays shared.
pub(crate) fn create_private_dir_all(dir: &Path) -> io::Result<()> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.create(dir)
}

/// Creates the new file `path` (never an entry that was there, symlinks
/// included), readable and writable by its owner only on Unix.
pub(crate) fn create_private_file(path: &Path) -> io::Result<fs::File> {
    let mut options = fs::File::options();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    options.open(path)
}

/// `FORGE_STORE_VERIFY=1`: quarantine (and report) store entries that fail
/// verification when a build reads them.
pub fn verify_on_read() -> bool {
    std::env::var_os("FORGE_STORE_VERIFY").is_some_and(|v| !v.is_empty() && v != "0")
}

/// Had the file stopped changing at `at`, so that a later write must leave
/// another timestamp? Linux stamps files with a clock that ticks every few
/// milliseconds, and some filesystems only keep whole seconds.
pub fn settled(md: &fs::Metadata, at: SystemTime) -> bool {
    #[cfg(unix)]
    let changed = {
        use std::os::unix::fs::MetadataExt;
        let Ok(secs) = u64::try_from(md.ctime()) else { return false };
        UNIX_EPOCH + Duration::new(secs, md.ctime_nsec() as u32)
    };
    #[cfg(not(unix))]
    let Ok(changed) = md.modified() else { return false };
    let nanos = changed.duration_since(UNIX_EPOCH).map_or(0, |d| d.subsec_nanos());
    let margin = match nanos {
        0 => Duration::from_secs(2),
        _ if cfg!(target_os = "macos") => Duration::ZERO,
        _ => Duration::from_millis(20),
    };
    changed + margin < at
}

/// Bytes that deleting `path` would free: 0 for a file whose blocks are all
/// shared with a clone. `None` where the OS cannot tell.
#[cfg(target_os = "macos")]
pub fn private_size(path: &Path) -> Option<u64> {
    use std::ffi::{c_char, c_int, c_void};
    #[repr(C)]
    struct AttrList {
        bitmapcount: u16,
        reserved: u16,
        commonattr: u32,
        volattr: u32,
        dirattr: u32,
        fileattr: u32,
        forkattr: u32,
    }
    #[repr(C, packed(4))]
    struct Buf {
        len: u32,
        size: i64,
    }
    unsafe extern "C" {
        fn getattrlist(path: *const c_char, list: *mut c_void, buf: *mut c_void, size: usize, options: u32) -> c_int;
    }
    const ATTR_CMNEXT_PRIVATESIZE: u32 = 0x8;
    const FSOPT_NOFOLLOW: u32 = 0x1;
    const FSOPT_ATTR_CMN_EXTENDED: u32 = 0x20;
    let p = CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut list = AttrList { bitmapcount: 5, reserved: 0, commonattr: 0, volattr: 0, dirattr: 0, fileattr: 0, forkattr: ATTR_CMNEXT_PRIVATESIZE };
    let mut buf = Buf { len: 0, size: 0 };
    // SAFETY: the buffers are valid for the sizes passed.
    let r = unsafe {
        getattrlist(
            p.as_ptr(),
            (&raw mut list).cast(),
            (&raw mut buf).cast(),
            size_of::<Buf>(),
            FSOPT_NOFOLLOW | FSOPT_ATTR_CMN_EXTENDED,
        )
    };
    let (len, size) = (buf.len, buf.size);
    (r == 0 && len as usize >= size_of::<Buf>() && size >= 0).then_some(size as u64)
}

#[cfg(not(target_os = "macos"))]
pub fn private_size(_path: &Path) -> Option<u64> {
    None
}

pub fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn esc(s: &str) -> Cow<'_, str> {
    let mut chars = s.match_indices(['\\', '\n', '\t', '\r']).peekable();
    if chars.peek().is_none() {
        return Cow::Borrowed(s);
    }
    let mut escaped = String::with_capacity(s.len() + 1);
    let mut start = 0;
    for (i, matched) in chars {
        escaped.push_str(&s[start..i]);
        escaped.push_str(match matched.as_bytes()[0] {
            b'\\' => "\\\\",
            b'\n' => "\\n",
            b'\t' => "\\t",
            _ => "\\r",
        });
        start = i + 1;
    }
    escaped.push_str(&s[start..]);
    Cow::Owned(escaped)
}

pub(crate) fn unesc(s: &str) -> String {
    if !s.contains('\\') {
        return s.to_owned();
    }
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars();
    while let Some(c) = it.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match it.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('r') => out.push('\r'),
            Some(o) => out.push(o),
            None => {}
        }
    }
    out
}

/// Blob names and store keys: 64 lowercase hex digits (a SHA-256). Nothing
/// else is ever joined to a store path: `..`, `/` or a short name could
/// escape the shard, or panic when the shard prefix is sliced off.
pub(crate) fn valid_blob_id(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

// Short dep-info templates and diagnostics travel in the unit manifest. The
// digest covers the original bytes just as it does for a separate blob.
const MAX_INLINE: usize = 256 << 10;
const MAX_INLINE_HEX: usize = 32 << 10;

fn inline_parts(reference: &str) -> Option<(&str, &str)> {
    let (sha, hex) = reference.strip_prefix("lz4:")?.split_once(':')?;
    (valid_blob_id(sha) && (8..=MAX_INLINE_HEX).contains(&hex.len())
        && hex.len().is_multiple_of(2) && hex.is_ascii()).then_some((sha, hex))
}

fn valid_replay(reference: &str) -> bool {
    valid_blob_id(reference) || inline_parts(reference).is_some()
}

fn store_file_metadata(path: &Path, size: Option<u64>) -> io::Result<fs::Metadata> {
    let md = fs::symlink_metadata(path)?;
    if !md.is_file() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not a regular store file"));
    }
    if size.is_some_and(|size| size != md.len()) {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "store file truncated or incorrect size"));
    }
    Ok(md)
}

fn read_verified(path: &Path, sha: &str, size: Option<u64>, bytes: &mut Vec<u8>) -> io::Result<fs::File> {
    let md = store_file_metadata(path, size)?;
    read_verified_file(path, sha, md.len(), bytes)
}

fn read_verified_file(path: &Path, sha: &str, size: u64, bytes: &mut Vec<u8>) -> io::Result<fs::File> {
    let mut file = open_regular(path)?;
    if file.metadata()?.len() != size {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "store file truncated or incorrect size"));
    }
    verify_file_contents(&mut file, sha, size, bytes)?;
    Ok(file)
}

fn verify_file_contents(file: &mut fs::File, sha: &str, size: u64, bytes: &mut Vec<u8>) -> io::Result<()> {
    bytes.clear();
    let len = usize::try_from(size).map_err(io::Error::other)?;
    bytes.try_reserve_exact(len).map_err(io::Error::other)?;
    // The size is known. Limit the read in case the inode grew in the meantime.
    file.take(size.saturating_add(1)).read_to_end(bytes)?;
    if bytes.len() != len || !sha256::matches(bytes, sha) {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "stored blob does not match its hash"));
    }
    Ok(())
}

/// Manifests are small text files; anything over this is not one.
const MAX_MANIFEST: u64 = 64 << 20;

fn read_manifest_text(path: &Path) -> io::Result<String> {
    let mut text = String::new();
    open_regular(path)?.take(MAX_MANIFEST).read_to_string(&mut text)?;
    Ok(text)
}

fn verified_bytes(path: &Path, sha: &str) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    read_verified(path, sha, None, &mut bytes)?;
    Ok(bytes)
}

/// Decodes and verifies an inline (`lz4:<sha>:<hex>`) replay reference.
fn decode_inline(sha: &str, hex: &str) -> io::Result<Vec<u8>> {
    let invalid = || io::Error::new(io::ErrorKind::InvalidData, "invalid inline store data");
    let digit = |b| match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(invalid()),
    };
    let mut packed = Vec::with_capacity(hex.len() / 2);
    for &[high, low] in hex.as_bytes().as_chunks::<2>().0 {
        packed.push((digit(high)? << 4) | digit(low)?);
    }
    let (size, block) = lz4_flex::block::uncompressed_size(&packed).map_err(|_| invalid())?;
    if size > MAX_INLINE || size > block.len().saturating_mul(255) {
        return Err(invalid());
    }
    let bytes = lz4_flex::block::decompress(block, size).map_err(|_| invalid())?;
    if bytes.len() != size || !sha256::matches(&bytes, sha) {
        return Err(invalid());
    }
    Ok(bytes)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Output {
    /// Path relative to rustc's `--out-dir`.
    pub rel: String,
    pub sha: String,
    pub size: u64,
    pub exec: bool,
}

/// What one compiled unit read and what it produced.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Manifest {
    pub crate_name: String,
    pub created: u64,
    pub compile_ms: u64,
    /// Source files rustc read (from its dep-info) and their hashes.
    pub inputs: Vec<(String, String)>,
    /// Environment variables rustc read (`env!`), `None` when unset.
    pub env: Vec<(String, Option<String>)>,
    pub outputs: Vec<Output>,
    /// Dep-info file name and the blob holding its path-independent text.
    pub depinfo: Option<(String, String)>,
    /// Blobs holding rustc's stderr (path-independent) and stdout.
    pub stderr: String,
    pub stdout: String,
}

impl Manifest {
    pub fn to_text(&self) -> String {
        let mut s = String::from("forge-manifest\t1\n");
        writeln!(s, "crate\t{}", esc(&self.crate_name)).unwrap();
        writeln!(s, "created\t{}\nms\t{}", self.created, self.compile_ms).unwrap();
        for (path, sha) in &self.inputs {
            writeln!(s, "in\t{sha}\t{}", esc(path)).unwrap();
        }
        for (name, value) in &self.env {
            match value {
                Some(v) => {
                    // Older writers could mistake a literal backslash-n or
                    // backslash-r for a line break when reading rustc dep-info.
                    let kind = if v.contains(['\r', '\n']) { "env-multiline" } else { "env" };
                    writeln!(s, "{kind}\t{}\t{}", esc(name), esc(v)).unwrap();
                }
                None => writeln!(s, "unset\t{}", esc(name)).unwrap(),
            }
        }
        for o in &self.outputs {
            writeln!(s, "out\t{}\t{}\t{}\t{}", o.sha, o.size, o.exec as u8, esc(&o.rel)).unwrap();
        }
        if let Some((name, sha)) = &self.depinfo {
            writeln!(s, "dep\t{sha}\t{}", esc(name)).unwrap();
        }
        writeln!(s, "stderr\t{}\nstdout\t{}\nend", self.stderr, self.stdout).unwrap();
        s
    }

    /// `None` for anything that is not a complete, well-formed manifest.
    pub fn parse(text: &str) -> Option<Manifest> {
        let mut m = Manifest::default();
        let mut lines = text.lines();
        if lines.next()? != "forge-manifest\t1" {
            return None;
        }
        let mut ended = false;
        for line in lines {
            let mut fields = line.split('\t');
            match fields.next()? {
                "crate" => m.crate_name = unesc(fields.next()?),
                "created" => m.created = fields.next()?.parse().ok()?,
                "ms" => m.compile_ms = fields.next()?.parse().ok()?,
                "in" => {
                    let sha = fields.next()?;
                    m.inputs.push((unesc(fields.next()?), sha.to_string()));
                }
                kind @ ("env" | "env-multiline") => {
                    let name = unesc(fields.next()?);
                    let value = unesc(fields.next()?);
                    if kind == "env" && value.contains(['\r', '\n']) {
                        return None;
                    }
                    m.env.push((name, Some(value)));
                }
                "unset" => m.env.push((unesc(fields.next()?), None)),
                "out" => {
                    let sha = fields.next()?.to_string();
                    let size = fields.next()?.parse().ok()?;
                    let exec = match fields.next()? {
                        "0" => false,
                        "1" => true,
                        _ => return None,
                    };
                    m.outputs.push(Output { sha, size, exec, rel: unesc(fields.next()?) });
                }
                "dep" => {
                    let sha = fields.next()?;
                    m.depinfo = Some((unesc(fields.next()?), sha.to_string()));
                }
                "stderr" => m.stderr = fields.next()?.to_string(),
                "stdout" => m.stdout = fields.next()?.to_string(),
                "end" => ended = true,
                _ => return None,
            }
            if fields.next().is_some() {
                return None;
            }
        }
        (ended && m.outputs.iter().all(|o| valid_blob_id(&o.sha))
            && valid_replay(&m.stderr) && (m.stdout.is_empty() || valid_replay(&m.stdout))
            && m.depinfo.as_ref().is_none_or(|(_, sha)| valid_replay(sha)))
            .then_some(m)
    }

    fn into_blob_ids(self) -> Vec<String> {
        self.outputs.into_iter().map(|o| o.sha)
            .chain(self.depinfo.map(|d| d.1).into_iter().chain([self.stderr, self.stdout]).filter(|s| valid_blob_id(s)))
            .collect()
    }
}

pub struct Store {
    root: PathBuf,
    /// `FORGE_STORE_VERIFY=1`: see [`Store::on_read_failure`].
    verify_reads: bool,
}

pub(super) struct StagedOutput {
    tmp: PathBuf,
    dest: PathBuf,
    method: Method,
    published: bool,
    #[cfg(unix)]
    verified_metadata: Option<fs::Metadata>,
}

#[cfg(unix)]
fn same_file_version(a: &fs::Metadata, b: &fs::Metadata) -> bool {
    a.dev() == b.dev() && a.ino() == b.ino() && a.len() == b.len()
        && a.mtime() == b.mtime() && a.mtime_nsec() == b.mtime_nsec()
        && a.ctime() == b.ctime() && a.ctime_nsec() == b.ctime_nsec()
}

impl StagedOutput {
    #[cfg(any(unix, test))]
    pub fn publish(self) -> io::Result<(PathBuf, Method)> {
        let (dest, method, _) = self.publish_with_metadata()?;
        Ok((dest, method))
    }

    pub fn publish_with_metadata(mut self) -> io::Result<(PathBuf, Method, Option<fs::Metadata>)> {
        #[cfg(unix)]
        let md = if let Some(verified) = self.verified_metadata.take()
            && let Ok(current) = fs::symlink_metadata(&self.tmp)
        {
            if !same_file_version(&verified, &current) {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "staged output changed before publication"));
            }
            Some(verified)
        } else {
            None
        };
        #[cfg(not(unix))]
        let md = None;
        fs::rename(&self.tmp, &self.dest)?;
        self.published = true;
        Ok((std::mem::take(&mut self.dest), self.method, md))
    }
}

impl Drop for StagedOutput {
    fn drop(&mut self) {
        if !self.published {
            let _ = fs::remove_file(&self.tmp);
        }
    }
}

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

pub(crate) fn temp_sibling(path: &Path) -> PathBuf {
    let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    path.with_file_name(format!(".forge-tmp-{}-{n}", std::process::id()))
}

/// Try the operation on the existing directory first. Creating directories
/// eagerly costs a syscall even when all the parents already exist.
pub(super) fn with_parent<T>(path: &Path, mut op: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    match op() {
        Err(e) if e.kind() == io::ErrorKind::NotFound && let Some(parent) = path.parent() => {
            fs::create_dir_all(parent)?;
            op()
        }
        result => result,
    }
}

impl Store {
    pub fn default_root() -> PathBuf {
        Self::resolve_root(None).path
    }

    /// The store for work in `start` (default: the current directory), and where that choice came from.
    pub fn resolve_root(start: Option<&Path>) -> ResolvedStore {
        let cwd = if start.is_none() { std::env::current_dir().ok() } else { None };
        let start = start.or(cwd.as_deref());
        let home = std::env::home_dir();
        resolve_store_root(std::env::var_os("FORGE_STORE"), &forge_home(), home.as_deref(), start, &mut |why| eprintln!("forge: warning: {why}"))
    }

    pub fn open(root: &Path) -> io::Result<Store> {
        let store = Self::new(root);
        for d in ["blobs", "units", "tmp"] {
            let dir = store.root.join(d);
            store.check_dirs(&dir)?;
            create_private_dir_all(&dir)?;
            store.check_dirs(&dir)?;
        }
        Ok(store)
    }

    /// Fails when `dir` or a directory between it and the store's `v1` (that
    /// one included) is not a real directory. A symbolic link to a directory
    /// there (`v1`, `blobs/ab`, `units/ab/<K1>`, `tmp`, `quarantine`...)
    /// would lead reads and writes out of the store, so every store path is
    /// checked before it is used. Missing directories are fine: the store
    /// creates them private when it needs them. The configured root itself
    /// may be a link (a store on another volume).
    fn check_dirs(&self, dir: &Path) -> io::Result<()> {
        let rel = dir.strip_prefix(&self.root).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path outside the store"))?;
        let mut current = self.root.clone();
        for part in std::iter::once(None).chain(rel.components().map(Some)) {
            match part {
                None => {}
                Some(std::path::Component::Normal(name)) => current.push(name),
                Some(_) => return Err(io::Error::new(io::ErrorKind::InvalidInput, "path outside the store")),
            }
            match fs::symlink_metadata(&current) {
                Ok(md) if md.is_dir() => {}
                Ok(_) => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("{} is not a directory of the store (a symbolic link?)", current.display()),
                    ));
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    /// [`Store::check_dirs`] for the directory that holds `path`.
    fn check_parent(&self, path: &Path) -> io::Result<()> {
        self.check_dirs(path.parent().unwrap_or(&self.root))
    }

    /// [`with_parent`] for a path of this store: missing directories are
    /// created private to their owner, and the parents are checked before
    /// the operation and again once missing ones are created.
    fn with_store_parent<T>(&self, path: &Path, mut op: impl FnMut() -> io::Result<T>) -> io::Result<T> {
        self.check_parent(path)?;
        match op() {
            Err(e) if e.kind() == io::ErrorKind::NotFound && let Some(parent) = path.parent() => {
                create_private_dir_all(parent)?;
                self.check_parent(path)?;
                op()
            }
            result => result,
        }
    }

    /// The wrapper can read a store without creating its layout. Writers
    /// create only the directories they need, even on the first build.
    pub fn new(root: &Path) -> Store {
        Store { root: root.join("v1"), verify_reads: verify_on_read() }
    }

    /// Where the Forge plugin keeps the objects of whole programs, by the
    /// key of what the step read (the wrapper tells it; see `gc`).
    pub fn lto_dir(&self) -> PathBuf {
        self.root.join("lto")
    }

    fn tmp_path(&self) -> PathBuf {
        let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        self.root.join("tmp").join(format!("{}-{n}", std::process::id()))
    }

    /// Writes a file where every blob and unit is staged, and removes it.
    /// The file is this call's own: never one that was there before.
    pub fn check_writable(&self) -> io::Result<()> {
        loop {
            let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
            let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let probe = self.root.join("tmp").join(format!("probe-{}-{nanos}-{n}", std::process::id()));
            self.check_parent(&probe)?;
            match create_private_file(&probe) {
                Ok(mut file) => {
                    let written = file.write_all(b"forge");
                    drop(file);
                    // (`forge gc` may have been there first.)
                    let removed = fs::remove_file(&probe).or_else(|e| if e.kind() == io::ErrorKind::NotFound { Ok(()) } else { Err(e) });
                    return written.and(removed);
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(e),
            }
        }
    }

    /// Where the blob `sha` lives. Callers check [`valid_blob_id`] first;
    /// an invalid name maps to a path no valid blob can have.
    pub fn blob_path(&self, sha: &str) -> PathBuf {
        let shard = sha.get(..2).filter(|_| valid_blob_id(sha)).unwrap_or("invalid");
        self.root.join("blobs").join(shard).join(sha)
    }

    /// Where damaged or tampered entries are moved to (see [`Store::verify`]).
    pub fn quarantine_dir(&self) -> PathBuf {
        self.root.join("quarantine")
    }

    /// Moves `path` (a file, or a whole directory) out of the store's live
    /// layout and into its quarantine, under a fresh name. Builds never read
    /// from the quarantine, and `forge store gc` removes it by age.
    pub fn quarantine(&self, path: &Path) -> io::Result<PathBuf> {
        // Neither where the entry is nor where it goes may lead out of the
        // store (the entry itself may be a link: `rename` moves the link).
        self.check_parent(path)?;
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        loop {
            let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
            let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dest = self.quarantine_dir().join(format!("{name}.{nanos}-{}-{n}", std::process::id()));
            self.check_parent(&dest)?;
            if fs::symlink_metadata(&dest).is_ok() {
                continue;
            }
            return self.with_store_parent(&dest, || fs::rename(path, &dest)).map(|()| dest);
        }
    }

    /// Called when reading the blob `sha` failed. With `FORGE_STORE_VERIFY=1`,
    /// a blob whose own bytes do not match its name is quarantined.
    fn on_read_failure(&self, sha: &str, error: &io::Error) {
        if error.kind() != io::ErrorKind::InvalidData || !self.verify_reads || !valid_blob_id(sha) {
            return;
        }
        let blob = self.blob_path(sha);
        if self.check_parent(&blob).is_err() {
            return;
        }
        let damaged = match verified_bytes(&blob, sha) {
            Err(e) => e.kind() == io::ErrorKind::InvalidData,
            Ok(_) => false,
        };
        if damaged && let Ok(dest) = self.quarantine(&blob) {
            eprintln!("forge: store: blob {sha} failed verification; quarantined at {}", dest.display());
        }
    }

    /// Adds `file`, whose content hash is `sha`, to the store.
    pub fn ingest_file(&self, file: &Path, sha: &str) -> io::Result<Method> {
        if !valid_blob_id(sha) {
            return Err(io::Error::other("bad blob name"));
        }
        let blob = self.blob_path(sha);
        self.check_parent(&blob)?;
        if let Ok(method) = self.share_existing(file, &blob, sha) {
            return Ok(method);
        }
        let tmp = self.tmp_path();
        // Two worktrees can produce the same bytes at once. Keep the first
        // blob so their outputs can share one set of blocks.
        let result = (|| {
            let method = self.with_store_parent(&tmp, || clone_or_copy(file, &tmp))?;
            // The file may have changed since `sha` was computed: never
            // publish a blob whose bytes don't match its name.
            verified_bytes(&tmp, sha)?;
            if let Err(e) = self.with_store_parent(&blob, || fs::hard_link(&tmp, &blob)) {
                if e.kind() == io::ErrorKind::AlreadyExists && let Ok(existing) = self.share_existing(file, &blob, sha) {
                    return Ok(existing);
                }
                // Filesystems without hard links, or an existing damaged blob.
                fs::rename(&tmp, &blob)?;
            }
            Ok(method)
        })();
        let _ = fs::remove_file(&tmp);
        result
    }

    fn share_existing(&self, file: &Path, blob: &Path, sha: &str) -> io::Result<Method> {
        self.check_parent(blob)?;
        let src = fs::symlink_metadata(blob)?;
        if !src.is_file() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "not a regular store file"));
        }
        #[cfg(target_os = "macos")]
        let shared = self.reclone_output(file, blob, sha, &src).is_ok();
        #[cfg(not(target_os = "macos"))]
        let shared = {
            let _ = file;
            false
        };
        let (method, file) = if shared {
            (Method::Clone, open_regular(blob).ok())
        } else {
            let file = read_verified_file(blob, sha, src.len(), &mut Vec::new())?;
            (Method::Copy, Some(file))
        };
        // Keep a verified entry out of reach of a concurrent `gc` sweep.
        // Windows only sets times through a handle opened for writing.
        #[cfg(windows)]
        let file = file.and_then(|_| fs::File::options().write(true).open(blob).ok());
        if let Some(file) = file {
            let _ = file.set_modified(SystemTime::now());
        }
        Ok(method)
    }

    #[cfg(target_os = "macos")]
    fn reclone_output(&self, file: &Path, blob: &Path, sha: &str, src: &fs::Metadata) -> io::Result<()> {
        use std::os::unix::fs::MetadataExt;

        let md = fs::symlink_metadata(file)?;
        if !md.is_file() || md.len() != src.len() || md.dev() != src.dev()
            || md.nlink() != 1 || md.uid() != src.uid() || md.gid() != src.gid()
            || std::os::macos::fs::MetadataExt::st_flags(&md) != 0
            || std::os::macos::fs::MetadataExt::st_flags(src) != 0
            || !can_replace_clone(file) || !can_replace_clone(blob)
        {
            return Err(io::Error::other("file cannot be safely replaced with a clone"));
        }
        let tmp = self.tmp_path();
        self.with_store_parent(&tmp, || clone_file(blob, &tmp))?;
        let result = (|| {
            // A damaged store entry must never replace a successful compiler
            // output. Verify the temporary clone before publishing it.
            let clone = read_verified(&tmp, sha, Some(md.len()), &mut Vec::new())?;
            let cloned = clone.metadata()?;
            if cloned.uid() != md.uid() || cloned.gid() != md.gid()
                || std::os::macos::fs::MetadataExt::st_flags(&cloned) != 0 || !can_replace_clone(&tmp)
            {
                return Err(io::Error::other("clone metadata differs"));
            }
            clone.set_permissions(md.permissions())?;
            clone.set_times(fs::FileTimes::new().set_accessed(md.accessed()?).set_modified(md.modified()?))?;
            let current = fs::symlink_metadata(file)?;
            if (current.ino(), current.ctime(), current.ctime_nsec(), current.nlink()) !=
                (md.ino(), md.ctime(), md.ctime_nsec(), md.nlink())
            {
                return Err(io::Error::other("compiler output changed"));
            }
            fs::rename(&tmp, file)
        })();
        if result.is_err() {
            let _ = fs::remove_file(&tmp);
        }
        result
    }

    pub fn ingest_bytes(&self, data: &[u8]) -> io::Result<String> {
        let sha = sha256::hex_of(data);
        let blob = self.blob_path(&sha);
        self.check_parent(&blob)?;
        // We already have the bytes used to compute the address.
        let present = fs::symlink_metadata(&blob).is_ok_and(|md| md.is_file() && md.len() == data.len() as u64)
            && open_regular(&blob).and_then(|mut f| {
                let mut existing = Vec::with_capacity(data.len());
                f.read_to_end(&mut existing).map(|_| existing)
            }).is_ok_and(|existing| existing == data);
        if !present {
            self.write_file(&blob, data)?;
        }
        Ok(sha)
    }

    pub fn ingest_replay(&self, bytes: &[u8]) -> io::Result<String> {
        if bytes.len() <= MAX_INLINE {
            let packed = lz4_flex::block::compress_prepend_size(bytes);
            if packed.len() <= MAX_INLINE_HEX / 2 {
                return Ok(format!("lz4:{}:{}", sha256::hex_of(bytes), sha256::hex(&packed)));
            }
        }
        self.ingest_bytes(bytes)
    }

    pub fn read_replay(&self, reference: &str) -> io::Result<Vec<u8>> {
        let Some((sha, hex)) = inline_parts(reference) else {
            return self.read_blob(reference);
        };
        decode_inline(sha, hex)
    }

    pub fn read_blob(&self, sha: &str) -> io::Result<Vec<u8>> {
        if !valid_blob_id(sha) {
            return Err(io::Error::other("bad blob name"));
        }
        let blob = self.blob_path(sha);
        self.check_parent(&blob)?;
        verified_bytes(&blob, sha).inspect_err(|e| self.on_read_failure(sha, e))
    }

    /// Prepare a fresh, verified file beside its destination. The caller
    /// can validate all the outputs of a unit before publishing any of them.
    pub fn stage_output(&self, output: &Output, dest: PathBuf, bytes: &mut Vec<u8>) -> io::Result<StagedOutput> {
        if !valid_blob_id(&output.sha) {
            return Err(io::Error::other("bad blob name"));
        }
        self.stage_verified(output, dest, bytes).inspect_err(|e| self.on_read_failure(&output.sha, e))
    }

    fn stage_verified(&self, output: &Output, dest: PathBuf, bytes: &mut Vec<u8>) -> io::Result<StagedOutput> {
        let blob = self.blob_path(&output.sha);
        self.check_parent(&blob)?;
        // Keep the temporary name independent of the artifact: a valid
        // 255-character filename has no room for a suffix. Reserve a new
        // sibling even when another restore is running in this process.
        let direct_write = cfg!(windows) && !dest.extension().and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("dll") || e.eq_ignore_ascii_case("exe"));
        let (tmp, new_file) = loop {
            let tmp = temp_sibling(&dest);
            if tmp == dest { continue; }
            if !direct_write && with_parent(&tmp, || clone_file(&blob, &tmp)).is_ok() {
                break (tmp, None);
            }
            match with_parent(&tmp, || fs::File::create_new(&tmp)) {
                Ok(file) => break (tmp, Some(file)),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        };
        let method = if new_file.is_some() { Method::Copy } else { Method::Clone };
        let staged = StagedOutput {
            tmp,
            dest,
            method,
            published: false,
            #[cfg(unix)]
            verified_metadata: None,
        };
        #[cfg(unix)]
        let mut staged = staged;
        // Windows can restore ordinary artifacts from verified bytes. Keep
        // the native copy for executables and DLLs, and for Unix metadata.
        if direct_write {
            let mut file = new_file.unwrap();
            read_verified(&blob, &output.sha, Some(output.size), bytes)?;
            file.write_all(bytes)?;
        } else {
            if let Some(file) = new_file {
                // Into the file this call created: never through a link
                // that replaced it in the meantime.
                #[cfg(unix)]
                {
                    let mut file = file;
                    io::copy(&mut open_regular(&blob)?, &mut file)?;
                }
                #[cfg(not(unix))]
                {
                    drop(file);
                    fs::copy(&blob, &staged.tmp)?;
                }
            }
            #[cfg(unix)]
            {
                store_file_metadata(&staged.tmp, Some(output.size))?;
                let mut file = open_regular(&staged.tmp)?;
                file.set_permissions(fs::Permissions::from_mode(if output.exec { 0o755 } else { 0o644 }))?;
                file.set_modified(SystemTime::now())?;
                // Snapshot the descriptor before reading so its stamp cannot
                // pick up timestamps from a later write to the verified bytes.
                let before = file.metadata().ok();
                verify_file_contents(&mut file, &output.sha, output.size, bytes)?;
                if let (Some(before), Ok(after)) = (before, file.metadata()) {
                    if before.len() != output.size || !same_file_version(&before, &after) {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, "staged output changed during verification"));
                    }
                    staged.verified_metadata = Some(before);
                }
            }
            #[cfg(not(unix))]
            {
                let _ = read_verified(&staged.tmp, &output.sha, Some(output.size), bytes)?;
                #[cfg(windows)]
                fs::File::options().write(true).open(&staged.tmp)?.set_modified(SystemTime::now())?;
            }
        }
        Ok(staged)
    }

    fn unit_dir(&self, k1: &str) -> PathBuf {
        let shard = k1.get(..2).filter(|_| valid_blob_id(k1)).unwrap_or("invalid");
        self.root.join("units").join(shard).join(k1)
    }

    /// Read one manifest at a time so a hit stops I/O on older source revisions.
    /// Only regular files with a valid key as their name are manifests.
    pub fn manifests(&self, k1: &str) -> impl Iterator<Item = (PathBuf, Manifest)> {
        let dir = valid_blob_id(k1).then(|| self.unit_dir(k1)).filter(|dir| self.check_dirs(dir).is_ok());
        dir.and_then(|dir| fs::read_dir(dir).ok()).into_iter().flatten().filter_map(|entry| {
            let entry = entry.ok()?;
            if !entry.file_name().to_str().is_some_and(valid_blob_id) || !entry.file_type().ok()?.is_file() {
                return None;
            }
            let path = entry.path();
            let manifest = Manifest::parse(&read_manifest_text(&path).ok()?)?;
            Some((path, manifest))
        })
    }

    pub fn write_manifest(&self, k1: &str, k2: &str, m: &Manifest) -> io::Result<()> {
        if !valid_blob_id(k1) || !valid_blob_id(k2) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "bad store key"));
        }
        self.write_file(&self.unit_dir(k1).join(k2), m.to_text().as_bytes())
    }

    /// Writes `data` to a fresh private temporary file, then renames it over
    /// `dest`: readers see the old file or the whole new one.
    fn write_file(&self, dest: &Path, data: &[u8]) -> io::Result<()> {
        let tmp = self.tmp_path();
        let result = self.with_store_parent(&tmp, || create_private_file(&tmp))
            .and_then(|mut file| file.write_all(data))
            .and_then(|()| self.with_store_parent(dest, || fs::rename(&tmp, dest)));
        if result.is_err() {
            let _ = fs::remove_file(&tmp);
        }
        result
    }

    /// Marks a manifest as just used (`gc` prunes by this time).
    pub fn touch(&self, manifest: &Path) {
        if self.check_parent(manifest).is_err() {
            return;
        }
        let mut options = fs::File::options();
        options.write(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::custom_flags(&mut options, libc::O_NOFOLLOW);
        let _ = options.open(manifest).and_then(|f| f.set_modified(SystemTime::now()));
    }

    pub fn log_stat(&self, kind: &str, bytes: u64, ms: u64, method: Method) {
        let line = format!("{kind}\t{bytes}\t{ms}\t{}\n", method.name());
        let mut options = fs::File::options();
        options.create(true).append(true);
        #[cfg(unix)]
        {
            std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
            std::os::unix::fs::OpenOptionsExt::custom_flags(&mut options, libc::O_NOFOLLOW);
        }
        if self.check_dirs(&self.root).is_err() {
            return;
        }
        if let Ok(mut f) = options.open(self.root.join("stats.log")) {

            let _ = f.write_all(line.as_bytes());
        }
    }

    fn manifest_entries(&self) -> impl Iterator<Item = fs::DirEntry> {
        shard_entries(&self.root.join("units")).flat_map(child_entries)
    }

    fn all_blobs(&self) -> impl Iterator<Item = fs::DirEntry> {
        shard_entries(&self.root.join("blobs"))
    }

    fn lto_objects(&self) -> impl Iterator<Item = fs::DirEntry> {
        shard_entries(&self.lto_dir())
            .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "o" || ext == "bodies" || ext == "codegen" || ext == "early" || ext == "pruned" || ext == "library"))
    }

    /// Audits the whole store: every blob is rehashed against its name and
    /// every manifest is parsed and checked against the blobs it names.
    /// Entries that fail (and anything that does not belong in the layout,
    /// such as a symbolic link) are moved to the quarantine unless `dry_run`.
    /// Whole-program objects (`lto/`) carry no digest and are not checked.
    pub fn verify(&self, dry_run: bool) -> VerifyReport {
        let mut report = VerifyReport::default();
        let mut flag = |report: &mut VerifyReport, path: &Path, why: &str| {
            let action = if dry_run {
                "found".to_string()
            } else {
                match self.quarantine(path) {
                    Ok(_) => {
                        report.quarantined += 1;
                        "quarantined".to_string()
                    }
                    // Removed by a concurrent `gc` (or another verify) since
                    // it was listed: nothing is left to move.
                    Err(e) if e.kind() == io::ErrorKind::NotFound
                        && fs::symlink_metadata(path).is_err_and(|e| e.kind() == io::ErrorKind::NotFound) =>
                    {
                        report.vanished += 1;
                        "already gone".to_string()
                    }
                    Err(e) => {
                        report.not_moved += 1;
                        format!("cannot quarantine: {e}")
                    }
                }
            };
            report.problems.push(format!("{}: {why} ({action})", path.display()));
        };
        // What cannot be read cannot be vouched for: it is a problem, not a
        // clean result, and it stays where it is.
        let unreadable = |report: &mut VerifyReport, path: &Path, e: &io::Error| {
            report.not_moved += 1;
            report.problems.push(format!("{}: cannot be read: {e}", path.display()));
        };
        if let Err(e) = self.check_dirs(&self.root) {
            unreadable(&mut report, &self.root, &e);
            return report;
        }
        let mut good = std::collections::HashSet::new();
        let mut bytes = Vec::new();
        for (shard, entries) in self.shards("blobs", &mut report, &mut flag, &unreadable) {
            for entry in entries {
                let path = entry.path();
                let name = entry.file_name().into_string().unwrap_or_default();
                if !valid_blob_id(&name) || !name.starts_with(&shard) {
                    flag(&mut report, &path, "not a blob name");
                    continue;
                }
                if !entry.file_type().is_ok_and(|t| t.is_file()) {
                    flag(&mut report, &path, "not a regular file");
                    continue;
                }
                match read_verified(&path, &name, None, &mut bytes) {
                    Ok(_) => {
                        report.blobs_ok += 1;
                        good.insert(name);
                    }
                    // Removed by a concurrent `gc` since it was listed.
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(_) => {
                        report.blobs_bad += 1;
                        flag(&mut report, &path, "content does not match its SHA-256");
                    }
                }
            }
        }
        for (shard, entries) in self.shards("units", &mut report, &mut flag, &unreadable) {
            for unit in entries {
                let dir = unit.path();
                let k1 = unit.file_name().into_string().unwrap_or_default();
                if !valid_blob_id(&k1) || !k1.starts_with(&shard) || !unit.file_type().is_ok_and(|t| t.is_dir()) {
                    flag(&mut report, &dir, "not a unit directory");
                    continue;
                }
                let entries = match list_dir(&dir) {
                    Ok(entries) => entries,
                    Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                    Err(e) => {
                        unreadable(&mut report, &dir, &e);
                        continue;
                    }
                };
                for entry in entries {
                    let path = entry.path();
                    let k2 = entry.file_name().into_string().unwrap_or_default();
                    if !valid_blob_id(&k2) || !entry.file_type().is_ok_and(|t| t.is_file()) {
                        flag(&mut report, &path, "not a manifest");
                        continue;
                    }
                    let text = match read_manifest_text(&path) {
                        Ok(text) => text,
                        Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                        Err(e) => {
                            report.units_bad += 1;
                            flag(&mut report, &path, &format!("unreadable manifest: {e}"));
                            continue;
                        }
                    };
                    let Some(m) = Manifest::parse(&text) else {
                        report.units_bad += 1;
                        flag(&mut report, &path, "malformed manifest");
                        continue;
                    };
                    // Not `read_blob`: an audit with `--dry-run` must not quarantine.
                    let blob_ok = |sha: &str| good.contains(sha) || (valid_blob_id(sha) && verified_bytes(&self.blob_path(sha), sha).is_ok());
                    let replay_ok = |r: &str| r.is_empty() || match inline_parts(r) {
                        Some((sha, hex)) => decode_inline(sha, hex).is_ok(),
                        None => blob_ok(r),
                    };
                    let size_ok = |o: &Output| fs::symlink_metadata(self.blob_path(&o.sha)).is_ok_and(|md| md.len() == o.size);
                    let broken = m.outputs.iter().find(|o| !blob_ok(&o.sha) || !size_ok(o)).map(|o| format!("output {} is missing or damaged", o.rel))
                        .or_else(|| (!replay_ok(&m.stderr) || !replay_ok(&m.stdout)).then(|| "diagnostics are missing or damaged".into()))
                        .or_else(|| m.depinfo.as_ref().filter(|(_, r)| !replay_ok(r)).map(|_| "dep-info is missing or damaged".into()));
                    match broken {
                        Some(why) => {
                            report.units_bad += 1;
                            flag(&mut report, &path, &why);
                        }
                        None => report.units_ok += 1,
                    }
                }
            }
        }
        report
    }

    /// The shards (`ab/`) of `kind`, with their entries. Anything else in
    /// the directory, a link to a directory included, is flagged, and a
    /// directory that cannot be listed is reported rather than skipped.
    fn shards(
        &self,
        kind: &str,
        report: &mut VerifyReport,
        flag: &mut impl FnMut(&mut VerifyReport, &Path, &str),
        unreadable: &impl Fn(&mut VerifyReport, &Path, &io::Error),
    ) -> Vec<(String, Vec<fs::DirEntry>)> {
        let mut found = Vec::new();
        let dir = self.root.join(kind);
        match fs::symlink_metadata(&dir) {
            Ok(md) if md.is_dir() => {}
            Ok(_) => {
                flag(report, &dir, "unexpected entry in the store");
                return found;
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => return found,
            Err(e) => {
                unreadable(report, &dir, &e);
                return found;
            }
        }
        let shards = match list_dir(&dir) {
            Ok(shards) => shards,
            Err(e) => {
                unreadable(report, &dir, &e);
                return found;
            }
        };
        for shard in shards {
            let name = shard.file_name().into_string().unwrap_or_default();
            let hex = name.len() == 2 && name.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
            if !hex || !is_directory(&shard) {
                flag(report, &shard.path(), "unexpected entry in the store");
                continue;
            }
            match list_dir(&shard.path()) {
                Ok(entries) => found.push((name, entries)),
                // Removed by a concurrent `gc` since it was listed.
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => unreadable(report, &shard.path(), &e),
            }
        }
        found
    }

    pub fn status(&self) -> Status {
        let mut st = Status::default();
        if self.check_dirs(&self.root).is_err() {
            return st;
        }
        for len in self.manifest_entries().filter_map(|e| entry_size(&e)) {
            st.units += 1;
            st.manifest_bytes += len;
        }
        for len in self.all_blobs().chain(self.lto_objects()).filter_map(|e| entry_size(&e)) {
            st.blobs += 1;
            st.blob_bytes += len;
        }
        if let Ok(text) = fs::read_to_string(self.root.join("stats.log")) {
            for line in text.lines() {
                let f: Vec<&str> = line.split('\t').collect();
                if f.len() != 4 {
                    continue;
                }
                let (bytes, ms) = (f[1].parse::<u64>().unwrap_or(0), f[2].parse::<u64>().unwrap_or(0));
                match f[0] {
                    "hit" => {
                        st.hits += 1;
                        st.hit_ms += ms;
                        if f[3] == "clone" {
                            st.hit_bytes_cloned += bytes;
                        } else {
                            st.hit_bytes_copied += bytes;
                        }
                    }
                    "put" => {
                        st.puts += 1;
                        if f[3] == "clone" {
                            st.put_bytes_cloned += bytes;
                        }
                    }
                    _ => {}
                }
            }
        }
        st
    }

    /// Prunes unit manifests by age / total size, then deletes the blobs no
    /// remaining manifest refers to.
    pub fn gc(&self, opts: &GcOpts) -> GcReport {
        let now = SystemTime::now();
        let mut report = GcReport::default();
        // Never sweep through a `v1` that leads somewhere else.
        if self.check_dirs(&self.root).is_err() {
            return report;
        }
        let mut kept = Vec::new();
        for (path, len, mtime) in self.manifest_entries().filter_map(cache_file) {
            let age = now.duration_since(mtime).unwrap_or(Duration::ZERO);
            let expired = opts.all || opts.older_than.is_some_and(|limit| age >= limit);
            // A successfully evicted unit has no live references to trace.
            if expired && fs::remove_file(&path).is_ok() {
                report.units_removed += 1;
                report.bytes_freed += len;
                continue;
            }
            if let Some(m) = read_manifest_text(&path).ok().and_then(|s| Manifest::parse(&s)) {
                kept.push((path, mtime, len, m.into_blob_ids()));
                report.bytes_left += len;
            } else if fs::remove_file(&path).is_ok() {
                report.units_removed += 1;
                report.bytes_freed += len;
            } else {
                report.bytes_left += len;
            }
        }
        let mut lto = Vec::new();
        for (path, len, mtime) in self.lto_objects().filter_map(cache_file) {
            let age = now.duration_since(mtime).unwrap_or(Duration::ZERO);
            if (opts.all || opts.older_than.is_some_and(|limit| age >= limit)) && fs::remove_file(&path).is_ok() {
                report.blobs_removed += 1;
                report.bytes_freed += len;
            } else {
                report.bytes_left += len;
                lto.push((path, len, mtime));
            }
        }
        if let Some(max) = opts.max_bytes {
            // Evict units and whole-program objects in the same LRU order.
            let mut refs: HashMap<String, (u64, u64)> = HashMap::new();
            let sizes: HashMap<String, u64> =
                self.all_blobs().filter_map(|e| Some((e.file_name().into_string().ok()?, entry_size(&e)?))).collect();
            for (_, _, _, blobs) in &kept {
                for sha in blobs {
                    refs.entry(sha.clone()).or_insert((0, sizes.get(sha).copied().unwrap_or(0))).0 += 1;
                }
            }
            let mut total = refs.values().map(|r| r.1).sum::<u64>() + report.bytes_left;
            lto.sort_by_key(|entry| entry.2);
            kept.sort_by_key(|entry| entry.1);
            let mut objects = lto.into_iter().peekable();
            let mut units = std::mem::take(&mut kept).into_iter().peekable();
            while total > max {
                if objects.peek().is_some_and(|object| units.peek().is_none_or(|unit| object.2 <= unit.1)) {
                    let (path, len, _) = objects.next().unwrap();
                    if fs::remove_file(&path).is_ok() {
                        total -= len;
                        report.bytes_left -= len;
                        report.blobs_removed += 1;
                        report.bytes_freed += len;
                    }
                    continue;
                }
                let Some((path, mtime, len, blobs)) = units.next() else { break };
                if fs::remove_file(&path).is_err() {
                    kept.push((path, mtime, len, blobs));
                    continue;
                }
                total -= len;
                report.bytes_left -= len;
                report.bytes_freed += len;
                for sha in blobs {
                    let r = refs.get_mut(&sha).unwrap();
                    r.0 -= 1;
                    if r.0 == 0 {
                        total -= r.1;
                    }
                }
                report.units_removed += 1;
            }
            kept.extend(units);
        }
        report.units_kept = kept.len() as u64;
        let live: std::collections::HashSet<&str> = kept.iter().flat_map(|(_, _, _, blobs)| blobs.iter().map(String::as_str)).collect();
        for (path, len, mtime) in self.all_blobs().filter_map(cache_file) {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let young = now.duration_since(mtime).unwrap_or(Duration::ZERO) < opts.blob_grace;
            if live.contains(name) || (young && !opts.all) {
                report.bytes_left += len;
                continue;
            }
            if fs::remove_file(&path).is_ok() {
                report.blobs_removed += 1;
                report.bytes_freed += len;
            } else {
                report.bytes_left += len;
            }
        }
        // Empty directories and leftovers of interrupted builds.
        for unit in shard_entries(&self.root.join("units")).filter(is_directory) {
            let _ = fs::remove_dir(unit.path());
        }
        for entry in root_entries(&self.root.join("tmp")) {
            let tmp = entry.path();
            let old = fs::metadata(&tmp).and_then(|m| m.modified()).is_ok_and(|t| now.duration_since(t).unwrap_or(Duration::ZERO) >= opts.blob_grace);
            if old || opts.all {
                let _ = fs::remove_file(&tmp);
            }
        }
        // Clean up LTO hints and temporary files by age.
        for dir in root_entries(&self.lto_dir()).into_iter().filter(is_directory) {
            let dir = dir.path();
            for entry in read_dir_entries(&dir) {
                let path = entry.path();
                if path.extension().is_some_and(|ext| ext == "o") {
                    continue;
                }
                let age = fs::metadata(&path).and_then(|m| m.modified()).map_or(Duration::ZERO, |t| now.duration_since(t).unwrap_or(Duration::ZERO));
                if opts.all || opts.older_than.is_some_and(|limit| age >= limit) {
                    let len = fs::metadata(&path).map_or(0, |m| m.len());
                    if fs::remove_file(&path).is_ok() {
                        report.bytes_freed += len;
                    }
                }
            }
            let _ = fs::remove_dir(&dir);
        }
        // Quarantined entries are kept for inspection, as long as old units.
        for entry in root_entries(&self.quarantine_dir()) {
            let path = entry.path();
            let age = fs::symlink_metadata(&path).and_then(|m| m.modified()).map_or(Duration::ZERO, |t| now.duration_since(t).unwrap_or(Duration::ZERO));
            if opts.all || opts.older_than.is_some_and(|limit| age >= limit) {
                let len = fs::symlink_metadata(&path).map_or(0, |m| if m.is_file() { m.len() } else { 0 });
                let removed = if entry.file_type().is_ok_and(|t| t.is_dir()) { fs::remove_dir_all(&path) } else { fs::remove_file(&path) };
                if removed.is_ok() {
                    report.bytes_freed += len;
                }
            }
        }
        if opts.all {
            let _ = fs::remove_dir(self.quarantine_dir());
            let _ = fs::remove_dir_all(self.root.join("llvm-only"));
            let _ = fs::remove_file(self.root.join("stats.log"));
        }
        report
    }
}

fn read_dir_entries(dir: &Path) -> Vec<fs::DirEntry> {
    fs::read_dir(dir).map(|rd| rd.flatten().collect()).unwrap_or_default()
}

/// The entries of `dir`, or the first error met listing them.
fn list_dir(dir: &Path) -> io::Result<Vec<fs::DirEntry>> {
    fs::read_dir(dir)?.collect()
}

// The configured store is the root. Its inventory and GC must not descend
// through directory links (including Windows junctions) inside the store.
fn root_entries(dir: &Path) -> Vec<fs::DirEntry> {
    if fs::symlink_metadata(dir).is_ok_and(|m| m.is_dir()) {
        read_dir_entries(dir)
    } else {
        Vec::new()
    }
}

fn is_directory(entry: &fs::DirEntry) -> bool {
    entry.file_type().is_ok_and(|t| t.is_dir())
}

fn child_entries(entry: fs::DirEntry) -> Vec<fs::DirEntry> {
    if is_directory(&entry) { read_dir_entries(&entry.path()) } else { Vec::new() }
}

fn shard_entries(root: &Path) -> impl Iterator<Item = fs::DirEntry> + use<> {
    root_entries(root).into_iter().flat_map(child_entries)
}

// On Windows the directory enumeration already supplies regular file sizes.
// Preserve the existing accounting for links. Eviction reads live timestamps.
fn entry_size(entry: &fs::DirEntry) -> Option<u64> {
    let md = entry.metadata().ok()?;
    let md = if md.is_symlink() { fs::metadata(entry.path()).ok()? } else { md };
    md.is_file().then_some(md.len())
}

fn cache_file(entry: fs::DirEntry) -> Option<(PathBuf, u64, SystemTime)> {
    let path = entry.path();
    let md = fs::metadata(&path).ok()?;
    md.is_file().then(|| (path, md.len(), md.modified().unwrap_or(UNIX_EPOCH)))
}

pub fn forge_home() -> PathBuf {
    if let Some(h) = std::env::var_os("FORGE_HOME") {
        return PathBuf::from(h);
    }
    std::env::home_dir().unwrap_or_else(std::env::temp_dir).join(".forge")
}

/// Where the store root came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StoreSource {
    Env,
    ProjectConfig(PathBuf),
    GlobalConfig(PathBuf),
    Default,
}

impl StoreSource {
    /// `(from FORGE_STORE)`, `(from ~/.forge/config.toml)`, `(default)`...
    pub fn note(&self) -> String {
        match self {
            StoreSource::Default => "(default)".into(),
            other => format!("(from {other})"),
        }
    }
}

impl fmt::Display for StoreSource {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            StoreSource::Env => f.write_str("FORGE_STORE"),
            StoreSource::ProjectConfig(file) | StoreSource::GlobalConfig(file) => f.write_str(&tilde(file, std::env::home_dir().as_deref())),
            StoreSource::Default => f.write_str("default"),
        }
    }
}

/// `path` with the home directory written `~`.
fn tilde(path: &Path, home: Option<&Path>) -> String {
    match home.filter(|h| h.parent().is_some()).and_then(|h| path.strip_prefix(h).ok()) {
        Some(rest) => Path::new("~").join(rest).display().to_string(),
        None => path.display().to_string(),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedStore {
    pub path: PathBuf,
    pub source: StoreSource,
}

fn same_path(a: &Path, b: &Path) -> bool {
    a == b || matches!((a.canonicalize(), b.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

/// [`Store::resolve_root`] with its environment passed in: `FORGE_STORE`, then the nearest `.forge/config.toml` above `start`, then the global config.
pub(crate) fn resolve_store_root(env: Option<OsString>, forge_home: &Path, home: Option<&Path>, start: Option<&Path>, warn: &mut dyn FnMut(String)) -> ResolvedStore {
    use crate::store_config::{global_file, project_file, read_store_path};
    if let Some(s) = env {
        return ResolvedStore { path: PathBuf::from(s), source: StoreSource::Env };
    }
    let global = global_file(forge_home);
    let mut read = |file: &Path, base: &Path| read_store_path(file, base, home).unwrap_or_else(|e| {
        warn(format!("ignoring {}: {e}", file.display()));
        None
    });
    if let Some(start) = start {
        let start = std::path::absolute(start).unwrap_or_else(|_| start.to_path_buf());
        for dir in start.ancestors() {
            let file = project_file(dir);
            // `~/.forge/config.toml` is the global config even when the walk passes `~`.
            if !file.exists() || same_path(&file, &global) {
                continue;
            }
            if let Some(path) = read(&file, dir) {
                return ResolvedStore { path, source: StoreSource::ProjectConfig(file) };
            }
        }
    }
    if let Some(path) = read(&global, forge_home) {
        return ResolvedStore { path, source: StoreSource::GlobalConfig(global) };
    }
    ResolvedStore { path: forge_home.join("store"), source: StoreSource::Default }
}

/// Are `a` and `b` (or their nearest existing ancestors) on one filesystem? Links are followed, so a store root linked to another volume counts as there.
#[cfg(unix)]
pub fn same_filesystem(a: &Path, b: &Path) -> Option<bool> {
    fn dev(path: &Path) -> Option<u64> {
        let path = std::path::absolute(path).ok()?;
        path.ancestors().find_map(|dir| fs::metadata(dir).ok()).map(|md| md.dev())
    }
    Some(dev(a)? == dev(b)?)
}

#[cfg(not(unix))]
pub fn same_filesystem(_a: &Path, _b: &Path) -> Option<bool> {
    None
}

/// Why builds in `target` copy store files, and the command that fixes it.
pub fn cross_filesystem_warning(store: &Path, target: &Path) -> String {
    format!(
        "the store ({}) and {} are on different filesystems, so store files are copied there instead of cloned; \
         move the store with `forge store set <dir-on-this-filesystem>` (or `--global`)",
        store.display(),
        target.display()
    )
}

#[derive(Default, Debug)]
pub struct Status {
    pub units: u64,
    pub manifest_bytes: u64,
    pub blobs: u64,
    pub blob_bytes: u64,
    pub hits: u64,
    pub hit_bytes_cloned: u64,
    pub hit_bytes_copied: u64,
    pub hit_ms: u64,
    pub puts: u64,
    pub put_bytes_cloned: u64,
}

pub struct GcOpts {
    pub older_than: Option<Duration>,
    pub max_bytes: Option<u64>,
    pub all: bool,
    /// Unreferenced blobs younger than this are kept: a running build may
    /// be about to write the manifest that refers to them.
    pub blob_grace: Duration,
}

/// What [`Store::verify`] found.
#[derive(Default, Debug)]
pub struct VerifyReport {
    pub blobs_ok: u64,
    pub blobs_bad: u64,
    pub units_ok: u64,
    pub units_bad: u64,
    /// Problems moved to the quarantine.
    pub quarantined: u64,
    /// Problems that were gone (removed concurrently) before they could be moved.
    pub vanished: u64,
    /// Problems left in place: entries that could not be read or moved.
    pub not_moved: u64,

    /// One line per damaged, tampered or unexpected entry.
    pub problems: Vec<String>,
}

#[derive(Default, Debug)]
pub struct GcReport {
    pub units_removed: u64,
    pub units_kept: u64,
    pub blobs_removed: u64,
    pub bytes_freed: u64,
    /// Logical bytes in manifests, ordinary blobs and whole-program objects after collection.
    pub bytes_left: u64,
}

pub fn human(bytes: u64) -> String {
    let b = bytes as f64;
    if b >= 1e9 {
        format!("{:.2} GB", b / 1e9)
    } else if b >= 1e6 {
        format!("{:.1} MB", b / 1e6)
    } else if b >= 1e3 {
        format!("{:.1} kB", b / 1e3)
    } else {
        format!("{bytes} B")
    }
}

#[cfg(test)]
pub(crate) fn test_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("forge-tool-test-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resolve(env: Option<&str>, forge_home: &Path, home: Option<&Path>, start: Option<&Path>) -> (ResolvedStore, Vec<String>) {
        let mut warnings = Vec::new();
        let resolved = resolve_store_root(env.map(OsString::from), forge_home, home, start, &mut |w| warnings.push(w));
        (resolved, warnings)
    }

    /// A real config above the test directory (say `/projects/.forge/config.toml`) would win over the ones the test expects.
    fn config_above(dir: &Path) -> bool {
        let found = dir.ancestors().skip(1).map(crate::store_config::project_file).find(|f| f.exists());
        found.inspect(|f| eprintln!("skipped: {} is above the test directory", f.display())).is_some()
    }

    fn config(dir: &Path, text: &str) -> PathBuf {
        let file = crate::store_config::project_file(dir);
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(&file, text).unwrap();
        file
    }

    #[test]
    fn the_store_root_comes_from_env_then_the_nearest_config_then_the_global_one() {
        let dir = test_dir("store-resolve");
        if config_above(&dir) {
            return fs::remove_dir_all(dir).unwrap();
        }
        let (fh, tree, repo) = (dir.join("forge-home"), dir.join("projects"), dir.join("projects/org/repo"));
        let deep = repo.join("crates/a/src");
        fs::create_dir_all(&deep).unwrap();
        let at = |start: &Path| resolve(None, &fh, None, Some(start)).0;
        assert_eq!(at(&deep), ResolvedStore { path: fh.join("store"), source: StoreSource::Default });
        let global = crate::store_config::global_file(&fh);
        fs::create_dir_all(&fh).unwrap();
        fs::write(&global, "[store]\npath = \"global-store\"\n").unwrap();
        assert_eq!(at(&deep), ResolvedStore { path: fh.join("global-store"), source: StoreSource::GlobalConfig(global.clone()) });
        let tree_file = config(&tree, "[store]\npath = \".forge-store\"\n");
        assert_eq!(at(&deep), ResolvedStore { path: tree.join(".forge-store"), source: StoreSource::ProjectConfig(tree_file.clone()) });
        // A project config without a store path leaves the choice to the ones above.
        let repo_file = config(&repo, "[other]\nx = 1\n");
        assert_eq!(at(&deep).source, StoreSource::ProjectConfig(tree_file.clone()));
        config(&repo, "[store]\npath = \"/abs/store\"\n");
        assert_eq!(at(&deep), ResolvedStore { path: "/abs/store".into(), source: StoreSource::ProjectConfig(repo_file.clone()) });
        assert_eq!(at(&tree).source, StoreSource::ProjectConfig(tree_file));
        assert_eq!(resolve(Some("/env"), &fh, None, Some(&deep)).0, ResolvedStore { path: "/env".into(), source: StoreSource::Env });
        // Unchanged from before configs: an empty FORGE_STORE is taken as it is.
        assert_eq!(resolve(Some(""), &fh, None, Some(&deep)).0.path, PathBuf::new());
        assert_eq!(resolve(None, &fh, None, None).0.source, StoreSource::GlobalConfig(global));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_global_config_is_not_a_project_config_on_the_way_up() {
        let dir = test_dir("store-resolve-home");
        if config_above(&dir) {
            return fs::remove_dir_all(dir).unwrap();
        }
        let (home, fh) = (dir.join("home"), dir.join("home/.forge"));
        let repo = home.join("work/repo");
        fs::create_dir_all(&repo).unwrap();
        let global = config(&home, "[store]\npath = \"~/big/store\"\n");
        assert_eq!(global, crate::store_config::global_file(&fh));
        let (resolved, warnings) = resolve(None, &fh, Some(&home), Some(&repo));
        assert_eq!(resolved, ResolvedStore { path: home.join("big/store"), source: StoreSource::GlobalConfig(global) });
        assert!(warnings.is_empty());
        let repo_file = config(&repo, "[store]\npath = \"~\"\n");
        assert_eq!(resolve(None, &fh, Some(&home), Some(&repo)).0, ResolvedStore { path: home.clone(), source: StoreSource::ProjectConfig(repo_file) });
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_broken_config_is_reported_and_skipped() {
        let dir = test_dir("store-resolve-broken");
        if config_above(&dir) {
            return fs::remove_dir_all(dir).unwrap();
        }
        let (fh, repo) = (dir.join("fh"), dir.join("repo"));
        fs::create_dir_all(&fh).unwrap();
        let tree_file = config(&dir, "[store]\npath = \"tree-store\"\n");
        let bad = config(&repo, "[store\npath = ");
        let (resolved, warnings) = resolve(None, &fh, None, Some(&repo));
        assert_eq!(resolved.source, StoreSource::ProjectConfig(tree_file));
        assert!(warnings.len() == 1 && warnings[0].starts_with(&format!("ignoring {}: line 1", bad.display())), "{warnings:?}");
        fs::remove_file(dir.join(".forge/config.toml")).unwrap();
        fs::write(crate::store_config::global_file(&fh), "[store]\npath = 3\n").unwrap();
        let (resolved, warnings) = resolve(None, &fh, None, Some(&repo));
        assert_eq!(resolved.source, StoreSource::Default);
        assert_eq!(warnings.len(), 2, "{warnings:?}");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn store_sources_say_where_they_come_from() {
        assert_eq!(StoreSource::Env.note(), "(from FORGE_STORE)");
        assert_eq!(StoreSource::Default.note(), "(default)");
        assert_eq!(StoreSource::ProjectConfig("/projects/.forge/config.toml".into()).note(), "(from /projects/.forge/config.toml)");
        let home = Path::new("/home/me");
        assert_eq!(tilde(Path::new("/home/me/.forge/config.toml"), Some(home)), "~/.forge/config.toml");
        assert_eq!(tilde(Path::new("/home/meme/x"), Some(home)), "/home/meme/x");
        assert_eq!(tilde(Path::new("/x"), Some(Path::new("/"))), "/x");
    }

    #[cfg(unix)]
    #[test]
    fn same_filesystem_walks_up_to_what_exists() {
        let dir = test_dir("same-fs");
        fs::create_dir_all(dir.join("a")).unwrap();
        fs::create_dir_all(dir.join("b")).unwrap();
        assert_eq!(same_filesystem(&dir.join("a"), &dir.join("b")), Some(true));
        assert_eq!(same_filesystem(&dir.join("a/not/yet/there"), &dir.join("b")), Some(true));
        assert_eq!(same_filesystem(Path::new("relative/missing"), &std::env::current_dir().unwrap()), Some(true));
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn same_filesystem_tells_volumes_apart_and_follows_a_linked_store() {
        let dir = test_dir("same-fs-linux");
        assert_eq!(same_filesystem(&dir, Path::new("/proc/self")), Some(false));
        assert_eq!(same_filesystem(&dir.join("target"), Path::new("/proc/no/such/dir")), Some(false));
        let shm = Path::new("/dev/shm");
        if shm.is_dir() && !dir.starts_with(shm) && same_filesystem(&dir, shm) == Some(false) {
            let other = shm.join(format!("forge-tool-test-{}-same-fs", std::process::id()));
            fs::create_dir_all(other.join("store")).unwrap();
            std::os::unix::fs::symlink(other.join("store"), dir.join("store")).unwrap();
            assert_eq!(same_filesystem(&dir.join("store"), &other), Some(true));
            assert_eq!(same_filesystem(&dir.join("store"), &dir.join("target")), Some(false));
            let warning = cross_filesystem_warning(&dir.join("store"), &dir.join("target"));
            assert!(warning.contains(&dir.join("store").display().to_string()) && warning.contains(&dir.join("target").display().to_string()), "{warning}");
            assert!(warning.contains("`forge store set <dir-on-this-filesystem>` (or `--global`)"), "{warning}");
            fs::remove_dir_all(other).unwrap();
        }
        fs::remove_dir_all(dir).unwrap();
    }

    fn materialize(store: &Store, sha: &str, dest: &Path, exec: bool) -> io::Result<Method> {
        let size = fs::metadata(store.blob_path(sha))?.len();
        let output = Output { rel: String::new(), sha: sha.to_owned(), size, exec };
        store.stage_output(&output, dest.to_owned(), &mut Vec::new())?.publish().map(|(_, method)| method)
    }

    fn put(store: &Store, dir: &Path, k1: &str, k2: &str, name: &str, content: &[u8]) -> Manifest {
        let file = dir.join(name);
        fs::write(&file, content).unwrap();
        let sha = sha256::hex_of(content);
        store.ingest_file(&file, &sha).unwrap();
        let m = Manifest {
            crate_name: name.to_string(),
            created: now_secs(),
            compile_ms: 12,
            inputs: vec![("src/a b.rs".into(), sha256::hex_of(b"x"))],
            env: vec![("A".into(), Some("tab\there\\n".into())), ("B".into(), None)],
            outputs: vec![Output { rel: name.to_string(), sha, size: content.len() as u64, exec: false }],
            depinfo: None,
            stderr: store.ingest_bytes(b"warning\n").unwrap(),
            stdout: String::new(),
        };
        store.write_manifest(k1, k2, &m).unwrap();
        m
    }

    #[test]
    fn manifest_round_trips() {
        let dir = test_dir("manifest");
        let store = Store::open(&dir.join("store")).unwrap();
        let m = put(&store, &dir, &"a".repeat(64), &"b".repeat(64), "libx.rlib", b"hello");
        assert_eq!(Manifest::parse(&m.to_text()), Some(m.clone()));
        let mut multiline = m.clone();
        multiline.env.push(("STAMP".into(), Some("part\\\nend".into())));
        let current = multiline.to_text();
        assert_eq!(Manifest::parse(&current), Some(multiline));
        assert!(Manifest::parse(&current.replace("env-multiline\t", "env\t")).is_none());
        assert_eq!(store.manifests(&"a".repeat(64)).collect::<Vec<_>>(), vec![(store.unit_dir(&"a".repeat(64)).join("b".repeat(64)), m.clone())]);
        // A truncated manifest (interrupted write) is not a manifest.
        let text = m.to_text();
        assert_eq!(Manifest::parse(&text[..text.len() - 5]), None);
        assert_eq!(Manifest::parse(""), None);
        let invalid = format!("aé{}", "0".repeat(61));
        assert_eq!(invalid.len(), 64);
        assert!(Manifest::parse(&text.replace(&m.outputs[0].sha, &invalid)).is_none());
        assert!(Manifest::parse(&text.replace(&m.stderr, &"/".repeat(64))).is_none());
        assert!(Manifest::parse(&text.replace("stdout\t\n", "stdout\tnot-a-digest\n")).is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn store_keys_and_blob_names_must_be_sha256_hex() {
        let dir = test_dir("store-keys");
        let store = Store::open(&dir.join("store")).unwrap();
        let m = put(&store, &dir, &"a".repeat(64), &"b".repeat(64), "lib", b"bytes");
        let k = "c".repeat(64);
        for bad in ["", "a", "..", "../../../../etc/passwd", "ab/../../x", &"A".repeat(64), &format!("{}/", "a".repeat(63))] {
            assert_eq!(store.write_manifest(bad, &k, &m).unwrap_err().kind(), io::ErrorKind::InvalidInput, "{bad:?}");
            assert_eq!(store.write_manifest(&k, bad, &m).unwrap_err().kind(), io::ErrorKind::InvalidInput, "{bad:?}");
            assert!(store.manifests(bad).next().is_none());
            assert!(store.read_blob(bad).is_err());
            assert!(store.ingest_file(&dir.join("lib"), bad).is_err());
            // Never a path out of the store's shards, and never a panic.
            assert!(store.blob_path(bad).starts_with(store.root.join("blobs/invalid")));
        }
        assert!(!dir.join("etc").exists() && !dir.join("x").exists());

        // A file that no longer matches the hash it was ingested under (it
        // changed after hashing) is refused, not stored under that name.
        let stale = sha256::hex_of(b"before");
        fs::write(dir.join("changed"), b"after").unwrap();
        assert_eq!(store.ingest_file(&dir.join("changed"), &stale).unwrap_err().kind(), io::ErrorKind::InvalidData);
        assert!(!store.blob_path(&stale).exists());
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn store_directories_and_files_are_private() {
        let dir = test_dir("store-private");
        let mode = |p: &Path| fs::symlink_metadata(p).unwrap().permissions().mode() & 0o777;
        // An existing (shared) parent keeps its mode.
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).unwrap();
        let root = dir.join("home/store");
        let store = Store::open(&root).unwrap();
        assert_eq!(mode(&dir), 0o755);
        for d in [dir.join("home"), root.clone(), root.join("v1"), root.join("v1/blobs"), root.join("v1/units"), root.join("v1/tmp")] {
            assert_eq!(mode(&d), 0o700, "{}", d.display());
        }
        let m = put(&store, &dir, &"a".repeat(64), &"b".repeat(64), "lib", b"bytes");
        let manifest = store.unit_dir(&"a".repeat(64)).join("b".repeat(64));
        assert_eq!(mode(&manifest), 0o600);
        assert_eq!(mode(manifest.parent().unwrap()), 0o700);
        assert_eq!(mode(store.blob_path(&m.outputs[0].sha).parent().unwrap()), 0o700);
        store.log_stat("hit", 1, 1, Method::Copy);
        assert_eq!(mode(&root.join("v1/stats.log")), 0o600);
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn store_entries_that_are_links_are_not_followed() {
        let dir = test_dir("store-links");
        let store = Store::open(&dir.join("store")).unwrap();
        let k1 = "a".repeat(64);
        let m = put(&store, &dir, &k1, &"b".repeat(64), "lib", b"real bytes");
        let sha = &m.outputs[0].sha;
        // A link to a file with the right contents is still not a blob.
        let elsewhere = dir.join("elsewhere");
        fs::write(&elsewhere, b"real bytes").unwrap();
        let blob = store.blob_path(sha);
        fs::remove_file(&blob).unwrap();
        std::os::unix::fs::symlink(&elsewhere, &blob).unwrap();
        assert_eq!(store.read_blob(sha).unwrap_err().kind(), io::ErrorKind::InvalidData);
        assert!(materialize(&store, sha, &dir.join("out"), false).is_err());
        assert!(!dir.join("out").exists());
        // Writing never goes through a link either: the blob is replaced.
        store.ingest_file(&dir.join("lib"), sha).unwrap();
        assert!(fs::symlink_metadata(&blob).unwrap().is_file());
        assert_eq!(fs::read(&elsewhere).unwrap(), b"real bytes");
        // A manifest that is a link is not read.
        let manifest = store.unit_dir(&k1).join("c".repeat(64));
        let planted = dir.join("planted");
        fs::write(&planted, m.to_text()).unwrap();
        std::os::unix::fs::symlink(&planted, &manifest).unwrap();
        assert_eq!(store.manifests(&k1).count(), 1);
        // A temporary path squatted by a link makes the write fail, not follow it.
        let victim = dir.join("victim");
        fs::write(&victim, b"keep").unwrap();
        let squatted = dir.join("squatted");
        std::os::unix::fs::symlink(&victim, &squatted).unwrap();
        assert_eq!(copy_new(&elsewhere, &squatted).unwrap_err().kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(create_private_file(&squatted).unwrap_err().kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(fs::read(&victim).unwrap(), b"keep");
        fs::remove_dir_all(dir).unwrap();
    }

    /// Every directory of the layout is checked: a shard, a unit directory,
    /// `tmp`, the quarantine or `v1` itself that is a link never leads a
    /// read, a write or a move out of the store.
    #[cfg(unix)]
    #[test]
    fn store_directories_that_are_links_are_not_followed() {
        use std::os::unix::fs::symlink;
        let dir = test_dir("store-dir-links");
        let store = Store::open(&dir.join("store")).unwrap();
        let k1 = "a".repeat(64);
        let m = put(&store, &dir, &k1, &"b".repeat(64), "lib", b"real bytes");
        let sha = m.outputs[0].sha.clone();
        let outside = dir.join("outside");
        fs::create_dir(&outside).unwrap();
        let empty = |d: &Path| fs::read_dir(d).unwrap().count() == 0;
        // Swaps the store directory `d` for a link to a copy of it outside.
        let relink = |d: &Path, name: &str| -> PathBuf {
            let moved = outside.join(name);
            fs::rename(d, &moved).unwrap();
            symlink(&moved, d).unwrap();
            moved
        };

        // A blob shard.
        let shard = store.blob_path(&sha).parent().unwrap().to_path_buf();
        let moved = relink(&shard, "blob-shard");
        assert_eq!(store.read_blob(&sha).unwrap_err().kind(), io::ErrorKind::InvalidData);
        let output = Output { rel: String::new(), sha: sha.clone(), size: 10, exec: false };
        assert!(store.stage_output(&output, dir.join("out"), &mut Vec::new()).is_err());
        assert!(!dir.join("out").exists());
        assert!(store.ingest_file(&dir.join("lib"), &sha).is_err());
        let before = fs::read_dir(&moved).unwrap().count();
        // A new blob whose shard is a link is not written through it.
        let other_shard = store.blob_path(&sha256::hex_of(b"other")).parent().unwrap().to_path_buf();
        if other_shard != shard {
            fs::create_dir(&other_shard).unwrap();
            let moved_other = relink(&other_shard, "other-shard");
            assert!(store.ingest_bytes(b"other").is_err());
            assert!(empty(&moved_other));
        }
        assert_eq!(fs::read_dir(&moved).unwrap().count(), before);

        // A unit shard and a unit directory.
        let unit = store.unit_dir(&k1);
        let unit_shard = unit.parent().unwrap().to_path_buf();
        let moved = relink(&unit_shard, "unit-shard");
        assert_eq!(store.manifests(&k1).count(), 0);
        assert!(store.write_manifest(&k1, &"c".repeat(64), &m).is_err());
        assert!(!moved.join(&k1).join("c".repeat(64)).exists());
        fs::remove_file(&unit_shard).unwrap();
        fs::create_dir(&unit_shard).unwrap();
        symlink(moved.join(&k1), &unit).unwrap();
        assert_eq!(store.manifests(&k1).count(), 0);
        assert!(store.write_manifest(&k1, &"c".repeat(64), &m).is_err());

        // The staging directory.
        let tmp = relink(&store.root.join("tmp"), "tmp");
        assert!(store.ingest_bytes(b"staged elsewhere?").is_err());
        assert!(store.check_writable().is_err());
        assert!(empty(&tmp));

        // The quarantine: nothing is moved into it, and verify says so.
        let quarantine = outside.join("quarantine");
        fs::create_dir(&quarantine).unwrap();
        symlink(&quarantine, store.quarantine_dir()).unwrap();
        let stray = store.root.join("blobs/zz");
        fs::create_dir(&stray).unwrap();
        assert!(store.quarantine(&stray).is_err());
        let report = store.verify(false);
        assert_eq!(report.quarantined, 0, "{:?}", report.problems);
        assert!(report.not_moved > 0, "{:?}", report.problems);
        assert!(stray.exists() && empty(&quarantine));

        // `v1` itself.
        let other_root = dir.join("store2");
        fs::create_dir(&other_root).unwrap();
        symlink(&store.root, other_root.join("v1")).unwrap();
        let linked = Store::new(&other_root);
        assert!(linked.read_blob(&sha).is_err());
        assert_eq!(linked.manifests(&k1).count(), 0);
        let report = linked.verify(true);
        assert!(report.problems.iter().any(|p| p.contains("not a directory of the store")), "{:?}", report.problems);
        fs::remove_dir_all(dir).unwrap();
    }

    /// A FIFO where a blob belongs neither hangs a restore nor a copy.
    #[cfg(unix)]
    #[test]
    fn a_fifo_in_a_blob_slot_does_not_hang() {
        use std::os::unix::ffi::OsStrExt as _;
        use std::sync::mpsc;
        let dir = test_dir("store-fifo");
        let store = Store::open(&dir.join("store")).unwrap();
        let sha = store.ingest_bytes(b"fifo test").unwrap();
        let blob = store.blob_path(&sha);
        fs::remove_file(&blob).unwrap();
        let c = std::ffi::CString::new(blob.as_os_str().as_bytes()).unwrap();
        // SAFETY: `c` is a valid NUL-terminated path.
        assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o600) }, 0);
        let (tx, rx) = mpsc::channel();
        let (out, copy) = (dir.join("out"), dir.join("copy"));
        let worker = {
            let (root, blob, out, copy) = (dir.join("store"), blob.clone(), out.clone(), copy.clone());
            std::thread::spawn(move || {
                let store = Store::new(&root);
                let output = Output { rel: String::new(), sha, size: 9, exec: false };
                let staged = store.stage_output(&output, out, &mut Vec::new()).map(drop);
                let opened = open_regular(&blob).map(drop);
                let copied = copy_new(&blob, &copy).map(drop);
                tx.send((staged.is_err(), opened.unwrap_err().kind(), copied.unwrap_err().kind())).unwrap();
            })
        };
        let result = rx.recv_timeout(Duration::from_secs(10));
        if result.is_err() {
            // Unblock the stuck open before failing.
            let _ = std::os::unix::fs::OpenOptionsExt::custom_flags(fs::File::options().write(true), libc::O_NONBLOCK).open(&blob);
            panic!("reading a FIFO in the store hung");
        }
        worker.join().unwrap();
        assert_eq!(result.unwrap(), (true, io::ErrorKind::InvalidData, io::ErrorKind::InvalidData));
        assert!(!out.exists() && !copy.exists());
        fs::remove_dir_all(dir).unwrap();
    }

    /// A directory verify cannot list is a problem, never a clean result.
    #[cfg(unix)]
    #[test]
    fn verify_reports_directories_it_cannot_read() {
        let dir = test_dir("store-verify-unreadable");
        let store = Store::open(&dir.join("store")).unwrap();
        let m = put(&store, &dir, &"a".repeat(64), &"b".repeat(64), "lib", b"bytes");
        let shard = store.blob_path(&m.outputs[0].sha).parent().unwrap().to_path_buf();
        fs::set_permissions(&shard, fs::Permissions::from_mode(0o000)).unwrap();
        if fs::read_dir(&shard).is_ok() {
            // Root reads it anyway: nothing to test.
            fs::set_permissions(&shard, fs::Permissions::from_mode(0o700)).unwrap();
            fs::remove_dir_all(dir).unwrap();
            return;
        }
        for dry_run in [true, false] {
            let report = store.verify(dry_run);
            assert!(report.problems.iter().any(|p| p.contains("cannot be read")), "{:?}", report.problems);
            assert_eq!(report.not_moved, 1, "{:?}", report.problems);
            // The shard stays (its unit, whose output cannot be read, does not).
            assert!(shard.exists());
        }
        fs::set_permissions(&shard, fs::Permissions::from_mode(0o700)).unwrap();
        assert!(store.verify(true).problems.is_empty());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn verify_finds_and_quarantines_damaged_and_tampered_entries() {
        let dir = test_dir("store-verify");
        let store = Store::open(&dir.join("store")).unwrap();
        let good = put(&store, &dir, &"a".repeat(64), &"1".repeat(64), "good", b"good output");
        let bad = put(&store, &dir, &"b".repeat(64), &"2".repeat(64), "bad", b"bad output");
        put(&store, &dir, &"c".repeat(64), &"3".repeat(64), "garbled", b"garbled output");
        let clean = store.verify(true);
        assert!(clean.problems.is_empty(), "{:?}", clean.problems);
        assert_eq!((clean.blobs_ok, clean.units_ok), (4, 3));

        // Same-size tampering, a garbled manifest, and things that do not belong.
        let blob = store.blob_path(&bad.outputs[0].sha);
        fs::write(&blob, b"BAD OUTPUT").unwrap();
        let garbled = store.unit_dir(&"c".repeat(64)).join("3".repeat(64));
        fs::write(&garbled, "forge-manifest\t1\nout\tnope\n").unwrap();
        let stray = store.root.join("blobs/zz");
        fs::create_dir_all(&stray).unwrap();
        let misplaced = store.blob_path(&good.outputs[0].sha).with_file_name("f".repeat(64));
        fs::write(&misplaced, b"x").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(dir.join("good"), store.root.join("units/ee")).unwrap();

        let dry = store.verify(true);
        assert_eq!((dry.blobs_bad, dry.units_bad, dry.quarantined), (1, 2, 0), "{:?}", dry.problems);
        assert_eq!(dry.problems.len(), if cfg!(unix) { 6 } else { 5 }, "{:?}", dry.problems);
        assert!(blob.exists() && garbled.exists() && stray.exists());

        let fixed = store.verify(false);
        assert_eq!(fixed.quarantined as usize, fixed.problems.len());
        assert_eq!(fixed.problems.len(), dry.problems.len(), "{:?}", fixed.problems);
        assert!(!blob.exists() && !garbled.exists() && !stray.exists() && !misplaced.exists());
        assert!(store.manifests(&"b".repeat(64)).next().is_none(), "the unit of a damaged blob is a miss now");
        assert_eq!(store.read_blob(&good.outputs[0].sha).unwrap(), b"good output");
        assert_eq!(store.manifests(&"a".repeat(64)).count(), 1);
        let after = store.verify(true);
        assert!(after.problems.is_empty(), "{:?}", after.problems);
        assert_eq!(fs::read_dir(store.quarantine_dir()).unwrap().count(), fixed.problems.len());

        // The next build stores the unit again, and gc empties the quarantine.
        put(&store, &dir, &"b".repeat(64), &"2".repeat(64), "bad", b"bad output");
        assert_eq!(store.read_blob(&bad.outputs[0].sha).unwrap(), b"bad output");
        let opts = GcOpts { older_than: None, max_bytes: None, all: true, blob_grace: Duration::ZERO };
        store.gc(&opts);
        assert!(!store.quarantine_dir().exists());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn verify_on_read_quarantines_a_damaged_blob() {
        let dir = test_dir("store-verify-on-read");
        let mut store = Store::open(&dir.join("store")).unwrap();
        let sha = store.ingest_bytes(b"cached artifact").unwrap();
        let blob = store.blob_path(&sha);
        fs::write(&blob, b"cached artifacT").unwrap();
        // Off by default: the damaged blob is left for the next build to replace.
        store.verify_reads = false;
        assert!(store.read_blob(&sha).is_err());
        assert!(blob.exists());
        store.verify_reads = true;
        assert!(materialize(&store, &sha, &dir.join("out"), false).is_err());
        assert!(!blob.exists() && !dir.join("out").exists());
        assert_eq!(fs::read_dir(store.quarantine_dir()).unwrap().count(), 1);
        // A blob that is fine is never quarantined, even if the read fails.
        let sha = store.ingest_bytes(b"fine").unwrap();
        let output = Output { rel: String::new(), sha: sha.clone(), size: 99, exec: false };
        assert!(store.stage_output(&output, dir.join("out"), &mut Vec::new()).is_err());
        assert_eq!(store.read_blob(&sha).unwrap(), b"fine");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn manifest_escaping_preserves_the_existing_wire_format() {
        let chars = "path/é\\n\n\t\rname";
        assert_eq!(esc(chars), "path/é\\\\n\\n\\t\\rname");
        assert_eq!(unesc(&esc(chars)), chars);
        assert!(matches!(esc("src/lib.rs"), Cow::Borrowed(_)));
    }

    #[test]
    fn materialize_restores_content_and_never_aliases_the_store() {
        let dir = test_dir("materialize");
        let store = Store::open(&dir.join("store")).unwrap();
        let m = put(&store, &dir, &"a".repeat(64), &"b".repeat(64), "libx.rlib", b"compiled bytes");
        let dest = dir.join("project/target/deps/libx.rlib");
        fs::create_dir_all(dest.parent().unwrap()).unwrap();
        fs::write(&dest, b"stale").unwrap();
        let before = SystemTime::now() - Duration::from_secs(2);
        materialize(&store, &m.outputs[0].sha, &dest, true).unwrap();
        assert_eq!(fs::read(&dest).unwrap(), b"compiled bytes");
        let md = fs::metadata(&dest).unwrap();
        assert!(md.modified().unwrap() >= before, "materialized files must look freshly built");
        #[cfg(unix)]
        assert_eq!(md.permissions().mode() & 0o111, 0o111);
        // Writing to the project's file must not change the stored blob.
        fs::write(&dest, b"overwritten by the project").unwrap();
        assert_eq!(store.read_blob(&m.outputs[0].sha).unwrap(), b"compiled bytes");
        // And the other way round: the ingested source file is independent too.
        fs::write(dir.join("libx.rlib"), b"changed").unwrap();
        assert_eq!(store.read_blob(&m.outputs[0].sha).unwrap(), b"compiled bytes");
        // A missing blob is an error, not an empty file.
        assert!(materialize(&store, &"0".repeat(64), &dir.join("nope"), false).is_err());
        assert!(!dir.join("nope").exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn restore_stamps_only_the_verified_staged_version() {
        let dir = test_dir("restore-staged-version");
        let store = Store::open(&dir.join("store")).unwrap();
        let dest = dir.join("artifact");
        let sha = store.ingest_bytes(b"original").unwrap();
        let output = Output { rel: "artifact".into(), sha, size: 8, exec: false };
        let stage = || store.stage_output(&output, dest.clone(), &mut Vec::new()).unwrap();

        let staged = stage();
        let before = fs::metadata(&staged.tmp).unwrap();
        let (_, _, verified) = staged.publish_with_metadata().unwrap();
        let verified = verified.unwrap();
        assert!(same_file_version(&before, &verified));
        fs::write(&dest, b"modified").unwrap();
        fs::File::open(&dest).unwrap().set_modified(UNIX_EPOCH + Duration::from_secs(60)).unwrap();
        assert!(!same_file_version(&verified, &fs::metadata(&dest).unwrap()));

        let staged = stage();
        fs::write(&staged.tmp, b"modified").unwrap();
        fs::File::open(&staged.tmp).unwrap().set_modified(UNIX_EPOCH + Duration::from_secs(60)).unwrap();
        fs::write(&dest, b"previous").unwrap();
        assert_eq!(staged.publish_with_metadata().unwrap_err().kind(), io::ErrorKind::InvalidData);
        assert_eq!(fs::read(&dest).unwrap(), b"previous");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn restore_supports_long_paths_and_full_length_artifact_names() {
        let dir = test_dir("long-restore");
        let deep = dir.join("project".repeat(15)).join("worktree".repeat(16));
        let store = Store::open(&deep.join("store")).unwrap();
        let bytes = b"compiled artifact";
        let sha = store.ingest_bytes(bytes).unwrap();
        for suffix in [".rlib", ".exe"] {
            let name = "x".repeat(255 - suffix.len()) + suffix;
            let dest = deep.join("target/release/deps").join(name);
            materialize(&store, &sha, &dest, true).unwrap();
            assert_eq!(fs::read(&dest).unwrap(), bytes);
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn damaged_blob_is_not_published_and_can_be_rebuilt() {
        let dir = test_dir("damaged-blob");
        let store = Store::open(&dir.join("store")).unwrap();
        let bytes = b"correct output";
        let sha = store.ingest_bytes(bytes).unwrap();
        let dest = dir.join("artifact");
        fs::write(&dest, bytes).unwrap();
        for damage in [&b"wrong contents"[..], b"short"] {
            fs::write(store.blob_path(&sha), damage).unwrap();
            assert!(store.read_blob(&sha).is_err());
            assert!(materialize(&store, &sha, &dest, false).is_err());
            assert_eq!(fs::read(&dest).unwrap(), bytes);
            store.ingest_file(&dest, &sha).unwrap();
            assert_eq!(store.read_blob(&sha).unwrap(), bytes);
        }
        fs::write(store.blob_path(&sha), b"wrong contents").unwrap();
        assert_eq!(store.ingest_bytes(bytes).unwrap(), sha);
        assert_eq!(store.read_blob(&sha).unwrap(), bytes);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn replay_data_round_trips_inline_and_in_legacy_blobs() {
        let dir = test_dir("inline-replay");
        let store = Store::open(&dir.join("store")).unwrap();
        let mut m = put(&store, &dir, &"a".repeat(64), &"1".repeat(64), "out", b"artifact");
        // Old manifests and oversized streams still reference separate blobs.
        assert_eq!(store.read_replay(&m.stderr).unwrap(), b"warning\n");
        let text = "/path/to/src/lib.rs: /path/to/src/module.rs\n".repeat(1024);
        m.depinfo = Some(("crate.d".into(), store.ingest_replay(text.as_bytes()).unwrap()));
        m.stderr = store.ingest_replay(b"").unwrap();
        m.stdout = store.ingest_replay(b"binary\0stdout\xff").unwrap();
        assert_eq!(Manifest::parse(&m.to_text()), Some(m.clone()));
        assert_eq!(m.clone().into_blob_ids(), [m.outputs[0].sha.clone()]);
        let reference = &m.depinfo.as_ref().unwrap().1;
        assert_eq!(store.read_replay(reference).unwrap(), text.as_bytes());
        assert_eq!(store.read_replay(&m.stderr).unwrap(), b"");
        assert_eq!(store.read_replay(&m.stdout).unwrap(), b"binary\0stdout\xff");
        let (sha, hex) = inline_parts(reference).unwrap();
        assert_eq!(store.read_replay(&format!("lz4:{sha}:{}", hex.to_ascii_uppercase())).unwrap(), text.as_bytes());
        for bad in [format!("lz4:{sha}:ffffffff00"), format!("lz4:{sha}:zzzzzzzz"), format!("lz4:{sha}:+1{}", &hex[2..]),
                    format!("lz4:{}:{hex}", "0".repeat(64))] {
            assert!(store.read_replay(&bad).is_err());
        }
        let large = vec![b'x'; MAX_INLINE + 1];
        let external = store.ingest_replay(&large).unwrap();
        assert!(valid_blob_id(&external));
        assert_eq!(store.read_replay(&external).unwrap(), large);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn identical_outputs_are_stored_once() {
        let dir = test_dir("dedup");
        let store = Store::open(&dir.join("store")).unwrap();
        put(&store, &dir, &"a".repeat(64), &"1".repeat(64), "one", b"same");
        put(&store, &dir, &"b".repeat(64), &"2".repeat(64), "two", b"same");
        let st = store.status();
        assert_eq!((st.units, st.blobs), (2, 2), "one output blob + one stderr blob");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn concurrent_writers_can_initialize_a_store_lazily() {
        let dir = test_dir("concurrent-store");
        let root = dir.join("store");
        let reader = Store::new(&root);
        let k1 = "a".repeat(64);
        assert!(reader.manifests(&k1).next().is_none());
        assert!(!root.exists());

        let barrier = std::sync::Barrier::new(4);
        std::thread::scope(|scope| {
            for i in 0..4 {
                let (root, dir, k1, barrier) = (&root, &dir, &k1, &barrier);
                scope.spawn(move || {
                    let store = Store::new(root);
                    barrier.wait();
                    put(&store, dir, k1, &format!("{i:x}").repeat(64), &format!("output-{i}"), b"same artifact");
                });
            }
        });
        let manifests: Vec<_> = reader.manifests(&k1).collect();
        assert_eq!(manifests.len(), 4);
        for (_, m) in manifests {
            assert_eq!(reader.read_blob(&m.outputs[0].sha).unwrap(), b"same artifact");
            assert_eq!(reader.read_replay(&m.stderr).unwrap(), b"warning\n");
        }
        assert_eq!(reader.status().blobs, 2);
        assert!(fs::read_dir(root.join("v1/tmp")).unwrap().next().is_none());
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn independent_outputs_share_the_existing_blob() {
        let dir = test_dir("reclone");
        let store = Store::open(&dir.join("store")).unwrap();
        let bytes = vec![b'a'; 64 * 1024];
        let sha = sha256::hex_of(&bytes);
        let first = dir.join("first");
        let second = dir.join("second");
        fs::write(&first, &bytes).unwrap();
        fs::write(&second, &bytes).unwrap();
        let expected_mode = fs::Permissions::from_mode(0o750);
        fs::set_permissions(&second, expected_mode.clone()).unwrap();
        let time = fs::metadata(&second).unwrap().modified().unwrap();
        if store.ingest_file(&first, &sha).unwrap() == Method::Clone {
            // macOS may attach provenance metadata even to a newly created
            // file. Ingesting the first file can clone it into the store,
            // but replacing an existing output must preserve such metadata.
            let inode = std::os::unix::fs::MetadataExt::ino(&fs::metadata(&second).unwrap());
            let plain = can_replace_clone(&second) && can_replace_clone(&store.blob_path(&sha));
            let method = store.ingest_file(&second, &sha).unwrap();
            assert_eq!(method, if plain { Method::Clone } else { Method::Copy });
            let metadata = fs::metadata(&second).unwrap();
            assert_eq!(metadata.permissions().mode() & 0o777, expected_mode.mode());
            assert_eq!(metadata.modified().unwrap(), time);
            if plain && let Some(bytes) = private_size(&second) {
                assert_eq!(bytes, 0);
            }
            if !plain {
                assert_eq!(std::os::unix::fs::MetadataExt::ino(&metadata), inode);
            }
            // In either case, a caller may write to its own file.
            fs::write(&second, b"edited").unwrap();
            assert_eq!(fs::read(&first).unwrap(), bytes);

            // Even same-sized corruption cannot overwrite a fresh output.
            fs::write(store.blob_path(&sha), vec![b'b'; bytes.len()]).unwrap();
            fs::write(&second, &bytes).unwrap();
            store.ingest_file(&second, &sha).unwrap();
            assert_eq!(fs::read(&second).unwrap(), bytes);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn inventory_counts_each_real_shard_once() {
        let dir = test_dir("shard-inventory");
        let store = Store::open(&dir.join("store")).unwrap();
        let sha = store.ingest_bytes(b"one blob").unwrap();
        let shard = store.blob_path(&sha).parent().unwrap().to_owned();
        let alias = shard.with_file_name("alias");
        #[cfg(unix)]
        std::os::unix::fs::symlink(&shard, &alias).unwrap();
        #[cfg(windows)]
        assert!(std::process::Command::new("cmd").args(["/d", "/c", "mklink", "/j"])
            .arg(&alias).arg(&shard).status().unwrap().success());
        assert_eq!(store.status().blobs, 1);
        assert!(root_entries(&alias).is_empty());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn reusing_a_blob_refreshes_its_time() {
        let dir = test_dir("reuse-touch");
        let store = Store::open(&dir.join("store")).unwrap();
        let first = put(&store, &dir, &"a".repeat(64), &"1".repeat(64), "first", b"same output");
        let blob = store.blob_path(&first.outputs[0].sha);
        let ancient = SystemTime::now() - Duration::from_secs(90 * 86400);
        fs::File::options().write(true).open(&blob).unwrap().set_modified(ancient).unwrap();
        // Another output with the same bytes shares the blob: a concurrent
        // `gc` must see it as just used, not 90 days old.
        fs::write(dir.join("second"), b"same output").unwrap();
        store.ingest_file(&dir.join("second"), &first.outputs[0].sha).unwrap();
        let age = SystemTime::now().duration_since(fs::metadata(&blob).unwrap().modified().unwrap()).unwrap_or_default();
        assert!(age < Duration::from_secs(86400), "blob still looks {age:?} old");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn gc_prunes_old_units_and_only_unreferenced_blobs() {
        let dir = test_dir("gc");
        let store = Store::open(&dir.join("store")).unwrap();
        let old = put(&store, &dir, &"a".repeat(64), &"1".repeat(64), "old", b"old output");
        let new = put(&store, &dir, &"b".repeat(64), &"2".repeat(64), "new", b"new output");
        let shared = put(&store, &dir, &"c".repeat(64), &"3".repeat(64), "old2", b"new output");
        let ancient = SystemTime::now() - Duration::from_secs(90 * 86400);
        for k in ["a", "c"] {
            let path = store.unit_dir(&k.repeat(64)).join((if k == "a" { "1" } else { "3" }).repeat(64));
            fs::File::options().write(true).open(path).unwrap().set_modified(ancient).unwrap();
        }
        let opts = GcOpts { older_than: Some(Duration::from_secs(30 * 86400)), max_bytes: None, all: false, blob_grace: Duration::ZERO };
        let r = store.gc(&opts);
        assert_eq!((r.units_removed, r.units_kept), (2, 1));
        assert_eq!(r.blobs_removed, 1, "only the blob no live unit refers to");
        assert!(store.read_blob(&old.outputs[0].sha).is_err());
        assert_eq!(store.read_blob(&new.outputs[0].sha).unwrap(), b"new output");
        assert_eq!(shared.outputs[0].sha, new.outputs[0].sha);
        assert!(store.manifests(&"a".repeat(64)).next().is_none());
        assert_eq!(store.manifests(&"b".repeat(64)).count(), 1);
        // Nothing to do the second time.
        let r = store.gc(&opts);
        assert_eq!((r.units_removed, r.blobs_removed), (0, 0));
        // A size limit evicts least recently used units first.
        put(&store, &dir, &"d".repeat(64), &"4".repeat(64), "big", &[7u8; 4096]);
        store.touch(&store.unit_dir(&"d".repeat(64)).join("4".repeat(64)));
        let budget = 4096 + 8 + fs::metadata(store.unit_dir(&"d".repeat(64)).join("4".repeat(64))).unwrap().len();
        let r = store.gc(&GcOpts { older_than: None, max_bytes: Some(budget), all: false, blob_grace: Duration::ZERO });
        assert_eq!((r.units_removed, r.units_kept), (1, 1));
        assert!(store.read_blob(&new.outputs[0].sha).is_err());
        // The grace period protects blobs a running build has not linked yet.
        let orphan = store.ingest_bytes(b"orphan").unwrap();
        let r = store.gc(&GcOpts { older_than: None, max_bytes: None, all: false, blob_grace: Duration::from_secs(3600) });
        assert_eq!(r.blobs_removed, 0);
        let status = store.status();
        assert_eq!(r.bytes_left, status.manifest_bytes + status.blob_bytes);
        assert!(store.read_blob(&orphan).is_ok());
        let r = store.gc(&GcOpts { older_than: None, max_bytes: None, all: true, blob_grace: Duration::ZERO });
        assert_eq!(r.units_kept, 0);
        assert_eq!(r.bytes_left, 0);
        assert_eq!(store.status().blobs, 0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn lto_objects_share_the_size_budget_with_units() {
        let dir = test_dir("gc-lto");
        let store = Store::open(&dir.join("store")).unwrap();
        let unit = put(&store, &dir, &"a".repeat(64), &"1".repeat(64), "lib", &[7; 64]);
        let unit_path = store.unit_dir(&"a".repeat(64)).join("1".repeat(64));
        let objects = store.lto_dir().join("deps-key");
        fs::create_dir_all(&objects).unwrap();
        let old = objects.join("old.pruned");
        let library = objects.join("cache.library");
        let recent = objects.join("recent.o");
        fs::write(&old, [0; 150]).unwrap();
        fs::write(&library, [0; 12]).unwrap();
        fs::write(&recent, [0; 40]).unwrap();
        let now = SystemTime::now();
        for (path, seconds_ago) in [(&library, 40), (&old, 30), (&unit_path, 20), (&recent, 10)] {
            fs::File::options().write(true).open(path).unwrap()
                .set_modified(now - Duration::from_secs(seconds_ago)).unwrap();
        }

        // Status includes objects and ordinary blobs, including diagnostics.
        assert_eq!(store.status().blob_bytes, 64 + 8 + 150 + 12 + 40);
        let budget = 112 + fs::metadata(&unit_path).unwrap().len();
        let mut opts = GcOpts { older_than: None, max_bytes: Some(budget), all: false, blob_grace: Duration::ZERO };
        let report = store.gc(&opts);
        assert_eq!((report.units_removed, report.blobs_removed, report.bytes_freed), (0, 2, 162));
        assert_eq!(report.bytes_left, budget);
        assert!(store.read_blob(&unit.outputs[0].sha).is_ok());
        assert!(!old.exists());
        assert!(recent.exists());
        assert_eq!(store.status().blob_bytes, 112);

        opts.max_bytes = Some(40);
        let report = store.gc(&opts);
        assert_eq!((report.units_removed, report.blobs_removed), (1, 2));
        assert_eq!(report.bytes_left, 40);
        assert_eq!(store.status().blob_bytes, 40);
        assert!(recent.exists());
        let _ = fs::remove_dir_all(&dir);
    }
}
