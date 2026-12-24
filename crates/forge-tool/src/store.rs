//! Content-addressed shared build store (`<store>/v2/{blobs,units,incr,incr-packs,inflight,keys,direct,lto,tmp,quarantine}`).
//! Uses CoW clones (APFS/Linux reflink/Windows ReFS), read-only hardlinks (`0444`/opt-in `0555`), or verified copies.
//! Hardening: owner-only dirs (`0700`), `O_EXCL`/`0600` atomic writes, `O_NOFOLLOW | O_NONBLOCK` opens, and 64-hex BLAKE3 keys.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
#[cfg(any(target_os = "macos", target_os = "linux"))]
use std::ffi::CString;
use std::ffi::OsStr;
use std::fmt::Write as _;
use std::fs;
use std::io::{self, BufRead, Read, Seek, Write};
#[cfg(any(target_os = "macos", target_os = "linux"))]
use std::os::unix::ffi::OsStrExt;
#[cfg(unix)]
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::hash;

mod chunks;

pub(crate) const STORE_VERSION: &str = "v2";

fn invalid_data(msg: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Method {
    Clone,
    Hardlink,
    Copy,
}

impl Method {
    pub fn name(self) -> &'static str {
        match self {
            Method::Clone => "clone",
            Method::Hardlink => "hardlink",
            Method::Copy => "copy",
        }
    }
}

/// Output restore mode (`FORGE_STORE_LINK_MODE=auto|hardlink|copy`, default `auto`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LinkMode {
    Auto,
    Hardlink,
    Copy,
}

pub fn link_mode() -> LinkMode {
    match std::env::var("FORGE_STORE_LINK_MODE").ok().as_deref() {
        Some(v) if v.eq_ignore_ascii_case("copy") => LinkMode::Copy,
        Some(v) if v.eq_ignore_ascii_case("hardlink") => LinkMode::Hardlink,
        _ => LinkMode::Auto,
    }
}

/// Per-output restore policy passed by callers such as the rustc wrapper.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[cfg_attr(not(unix), allow(dead_code))]
pub enum RestorePolicy {
    /// Read-only (`0444`) hardlinking of non-empty `.rlib`/`.forge-lto`, sharing `nlink > 1` blobs.
    AllowSharedHardlink,
    /// Opt-in (`FORGE_STORE_LINK_MODE=hardlink`) `0555` hardlinking of build scripts/proc-macros when `mtime >= min_mtime`.
    AllowSharedExecHardlink,
    /// Read-only (`0444`) hardlinking only when exclusive (`nlink == 1`); otherwise copy+verify.
    ExclusiveHardlinkOnly,
    /// Never hardlink (final binaries, `.rmeta`, native objects, incremental files).
    NoHardlink,
}

/// Per-output ingest policy passed by callers such as the rustc wrapper.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[cfg_attr(not(unix), allow(dead_code))]
pub enum IngestPolicy {
    /// Read-only (`0444`) hard-link-back for non-empty non-exec `.rlib`/`.forge-lto` (Case A & Case B).
    AllowSharedHardlink,
    /// Opt-in (`LinkMode::Hardlink`) `0555` hard-link-back for build scripts/proc-macros (Case B requires `mtime >= min_mtime`).
    AllowSharedExecHardlink(SystemTime),
    /// Hard-link-back for new blobs; Case B only if existing blob is at least as new.
    ExclusiveHardlinkOnly,
    /// Never hard-link-back.
    NoHardlink,
}

/// Extensions eligible for `0444` hardlinking on non-reflink filesystems (`.rlib`, `.forge-lto`).
pub(crate) fn hardlink_eligible_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("rlib") || ext.eq_ignore_ascii_case("forge-lto"))
}

/// Defense-in-depth allowlist for opt-in `0555` hardlinking (`build_script_*`, `.so`, `.dylib`).
#[cfg(unix)]
pub(crate) fn hardlink_exec_eligible_path(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else { return false };
    match path.extension().and_then(|e| e.to_str()) {
        Some(ext) => ext.eq_ignore_ascii_case("so") || ext.eq_ignore_ascii_case("dylib"),
        None => name.starts_with("build_script_"),
    }
}

#[cfg(unix)]
fn running_as_root() -> bool {
    // SAFETY: `geteuid` has no preconditions and always succeeds.
    unsafe { libc::geteuid() == 0 }
}

/// Caches per-`(src_dev, dst_dev)` reflink support to avoid repeated failing ioctls on ext4.
#[cfg(unix)]
mod reflink_cache {
    use std::collections::HashMap;
    use std::io;
    use std::sync::{Mutex, OnceLock};

    static CACHE: OnceLock<Mutex<HashMap<(u64, u64), bool>>> = OnceLock::new();

    fn map() -> &'static Mutex<HashMap<(u64, u64), bool>> {
        CACHE.get_or_init(|| Mutex::new(HashMap::new()))
    }

    pub(super) fn get(src_dev: u64, dst_dev: u64) -> Option<bool> {
        map().lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&(src_dev, dst_dev)).copied()
    }

    pub(super) fn set(src_dev: u64, dst_dev: u64, supported: bool) {
        map().lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert((src_dev, dst_dev), supported);
    }

    /// Filesystem-level unsupported errors safe to cache (excludes per-file `EINVAL`, `EEXIST`, etc.).
    #[allow(unreachable_patterns)]
    pub(super) fn is_unsupported_error(err: &io::Error) -> bool {
        err.kind() == io::ErrorKind::Unsupported
            || matches!(err.raw_os_error(), Some(libc::EOPNOTSUPP | libc::ENOTSUP | libc::ENOSYS | libc::ENOTTY))
    }
}

/// Stamps `file`'s mtime using the filesystem's own clock (`UTIME_NOW` on Unix).
fn touch_file_now(file: &fs::File) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: `file` holds a valid open descriptor and NULL requests `UTIME_NOW`.
        if unsafe { libc::futimens(file.as_raw_fd(), std::ptr::null()) } == 0 { Ok(()) } else { Err(io::Error::last_os_error()) }
    }
    #[cfg(not(unix))]
    {
        file.set_modified(SystemTime::now())
    }
}

#[cfg(unix)]
fn path_dev(path: &Path) -> Option<u64> {
    if let Ok(md) = fs::symlink_metadata(path) {
        return Some(md.dev());
    }
    std::path::absolute(path).ok()?.ancestors().find_map(|p| fs::metadata(p).ok().map(|m| m.dev()))
}

#[cfg(target_os = "macos")]
fn clone_file(src: &Path, dst: &Path) -> io::Result<()> {
    use std::ffi::{c_char, c_int};
    unsafe extern "C" {
        fn clonefile(src: *const c_char, dst: *const c_char, flags: u32) -> c_int;
    }
    if link_mode() == LinkMode::Copy {
        return Err(io::ErrorKind::Unsupported.into());
    }
    let s = CString::new(src.as_os_str().as_bytes())?;
    let d = CString::new(dst.as_os_str().as_bytes())?;
    const CLONE_NOFOLLOW: u32 = 0x0001;
    // SAFETY: both are valid NUL-terminated paths.
    if unsafe { clonefile(s.as_ptr(), d.as_ptr(), CLONE_NOFOLLOW) } == 0 { Ok(()) } else { Err(io::Error::last_os_error()) }
}

#[cfg(target_os = "linux")]
fn clone_file(src: &Path, dst: &Path) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    if link_mode() == LinkMode::Copy {
        return Err(io::ErrorKind::Unsupported.into());
    }
    let from = open_nonblocking(src, true)?;
    let md = from.metadata()?;
    let (modified, perms) = (md.modified()?, md.permissions());
    let mut options = fs::File::options();
    options.write(true).create_new(true);
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, perms.mode() & 0o777);
    let to = options.open(dst)?;
    // SAFETY: both descriptors stay open for the duration of the call.
    let result = if unsafe { libc::ioctl(to.as_raw_fd(), libc::FICLONE, from.as_raw_fd()) } == 0 {
        to.set_permissions(perms).and_then(|()| to.set_modified(modified))
    } else {
        Err(io::Error::last_os_error())
    };
    if result.is_err() {
        drop(to);
        let _ = fs::remove_file(dst);
    }
    result
}

#[cfg(windows)]
fn clone_file(src: &Path, dst: &Path) -> io::Result<()> {
    if link_mode() == LinkMode::Copy {
        return Err(io::ErrorKind::Unsupported.into());
    }
    block_clone::clone(src, dst)
}

#[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
fn clone_file(_src: &Path, _dst: &Path) -> io::Result<()> {
    Err(io::ErrorKind::Unsupported.into())
}

#[cfg(windows)]
fn open_attributes(path: &Path) -> io::Result<fs::File> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_READ_ATTRIBUTES: u32 = 0x0080;
    const FILE_SHARE_ALL: u32 = 0x0000_0001 | 0x0000_0002 | 0x0000_0004;
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    fs::File::options()
        .access_mode(FILE_READ_ATTRIBUTES)
        .share_mode(FILE_SHARE_ALL)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(path)
}

#[cfg(windows)]
mod block_clone {
    use std::ffi::c_void;
    use std::fs;
    use std::io;
    use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
    use std::os::windows::io::AsRawHandle;
    use std::path::Path;

    unsafe extern "system" {
        fn GetVolumeInformationByHandleW(
            file: *mut c_void, name: *mut u16, name_len: u32, serial: *mut u32,
            max_component: *mut u32, flags: *mut u32, fs_name: *mut u16, fs_name_len: u32,
        ) -> i32;
        fn DeviceIoControl(
            device: *mut c_void, code: u32, input: *const c_void, input_len: u32,
            output: *mut c_void, output_len: u32, returned: *mut u32, overlapped: *mut c_void,
        ) -> i32;
    }

    const FILE_SUPPORTS_BLOCK_REFCOUNTING: u32 = 0x0800_0000;
    const FSCTL_GET_INTEGRITY_INFORMATION: u32 = 0x0009_027C;
    const FSCTL_SET_INTEGRITY_INFORMATION: u32 = 0x0009_C280;
    const FSCTL_SET_SPARSE: u32 = 0x0009_00C4;
    const FSCTL_DUPLICATE_EXTENTS_TO_FILE: u32 = 0x0009_8344;
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    const FILE_ATTRIBUTE_SPARSE_FILE: u32 = 0x0200;
    pub(super) type Volume = Option<(u32, bool)>;
    pub(super) const ERROR_NOT_SAME_DEVICE: i32 = 17;
    const CHUNK: u64 = 1 << 30;

    #[repr(C)]
    #[derive(Default)]
    struct IntegrityInformation { checksum_algorithm: u16, reserved: u16, flags: u32, checksum_chunk_size: u32, cluster_size: u32 }

    #[repr(C)]
    struct SetIntegrityInformation { checksum_algorithm: u16, reserved: u16, flags: u32 }

    #[repr(C)]
    struct DuplicateExtentsData { file_handle: *mut c_void, source_offset: i64, target_offset: i64, byte_count: i64 }

    fn control<I, O>(file: &fs::File, code: u32, input: Option<&I>, output: Option<&mut O>) -> io::Result<()> {
        let (input, input_len) = input.map_or((std::ptr::null(), 0), |i| (i as *const I as *const c_void, size_of::<I>() as u32));
        let (output, output_len) = output.map_or((std::ptr::null_mut(), 0), |o| (o as *mut O as *mut c_void, size_of::<O>() as u32));
        let mut returned = 0;
        // SAFETY: the buffers match the lengths passed and outlive the
        // synchronous call; the handle stays open for its duration.
        let ok = unsafe {
            DeviceIoControl(file.as_raw_handle(), code, input, input_len, output, output_len, &mut returned, std::ptr::null_mut())
        };
        if ok != 0 { Ok(()) } else { Err(io::Error::last_os_error()) }
    }

    fn volume(file: &fs::File) -> io::Result<(u32, bool)> {
        let (mut serial, mut flags) = (0, 0);
        // SAFETY: the handle is open, and the call writes only the two
        // integers passed; every other buffer is null with a zero length.
        let ok = unsafe {
            GetVolumeInformationByHandleW(
                file.as_raw_handle(), std::ptr::null_mut(), 0, &mut serial,
                std::ptr::null_mut(), &mut flags, std::ptr::null_mut(), 0,
            )
        };
        if ok == 0 { return Err(io::Error::last_os_error()); }
        Ok((serial, flags & FILE_SUPPORTS_BLOCK_REFCOUNTING != 0))
    }

    pub(super) fn path_volume(path: &Path) -> Option<(u32, bool)> {
        let dir = std::path::absolute(path).ok()?.ancestors().find_map(|p| super::open_attributes(p).ok())?;
        volume(&dir).ok()
    }

    fn integrity(file: &fs::File) -> io::Result<IntegrityInformation> {
        let mut info = IntegrityInformation::default();
        control::<(), _>(file, FSCTL_GET_INTEGRITY_INFORMATION, None, Some(&mut info))?;
        Ok(info)
    }

    pub(super) fn clone(src: &Path, dst: &Path) -> io::Result<()> {
        let from = fs::File::options().read(true).custom_flags(FILE_FLAG_OPEN_REPARSE_POINT).open(src)?;
        let md = from.metadata()?;
        if !md.is_file() { return Err(super::invalid_data("not a regular file")); }
        let (serial, shares_blocks) = volume(&from)?;
        if !shares_blocks { return Err(io::ErrorKind::Unsupported.into()); }
        let source = integrity(&from)?;
        let to = fs::File::options().read(true).write(true).create_new(true).open(dst)?;
        let result = (|| {
            let (to_serial, to_shares_blocks) = volume(&to)?;
            if to_serial != serial {
                return Err(if to_shares_blocks { io::Error::from_raw_os_error(ERROR_NOT_SAME_DEVICE) } else { io::ErrorKind::Unsupported.into() });
            }
            if md.file_attributes() & FILE_ATTRIBUTE_SPARSE_FILE != 0 {
                control::<(), ()>(&to, FSCTL_SET_SPARSE, None, None)?;
            }
            let target = integrity(&to)?;
            if (target.checksum_algorithm, target.flags) != (source.checksum_algorithm, source.flags) {
                let set = SetIntegrityInformation { checksum_algorithm: source.checksum_algorithm, reserved: 0, flags: source.flags };
                control::<_, ()>(&to, FSCTL_SET_INTEGRITY_INFORMATION, Some(&set), None)?;
            }
            let len = md.len();
            to.set_len(len)?;
            let cluster = u64::from(source.cluster_size);
            if !CHUNK.is_multiple_of(cluster) { return Err(io::ErrorKind::Unsupported.into()); }
            let (end, mut offset) = (len.div_ceil(cluster) * cluster, 0);
            while offset < end {
                let count = (end - offset).min(CHUNK);
                let req = DuplicateExtentsData { file_handle: from.as_raw_handle(), source_offset: offset as i64, target_offset: offset as i64, byte_count: count as i64 };
                control::<_, ()>(&to, FSCTL_DUPLICATE_EXTENTS_TO_FILE, Some(&req), None)?;
                offset += count;
            }
            to.set_modified(md.modified()?)?;
            to.set_permissions(md.permissions())
        })();
        if result.is_err() {
            drop(to);
            let _ = fs::remove_file(dst);
        }
        result
    }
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
    // SAFETY: path is NUL-terminated and the query passes no output buffer.
    unsafe {
        if listxattr(path.as_ptr(), std::ptr::null_mut(), 0, XATTR_NOFOLLOW) != 0 { return false; }
        let acl = acl_get_link_np(path.as_ptr(), ACL_TYPE_EXTENDED);
        if acl.is_null() { return io::Error::last_os_error().kind() == io::ErrorKind::NotFound; }
        acl_free(acl);
        false
    }
}

#[cfg(target_os = "linux")]
fn can_replace_clone(path: &Path) -> bool {
    let Ok(path) = CString::new(path.as_os_str().as_bytes()) else { return false };
    // SAFETY: path is NUL-terminated and the query passes no output buffer.
    match unsafe { libc::llistxattr(path.as_ptr(), std::ptr::null_mut(), 0) } {
        0 => true,
        n if n < 0 => io::Error::last_os_error().raw_os_error() == Some(libc::EOPNOTSUPP),
        _ => false,
    }
}

#[cfg(target_os = "macos")]
fn no_file_flags(md: &fs::Metadata) -> bool { std::os::macos::fs::MetadataExt::st_flags(md) == 0 }

#[cfg(all(unix, not(target_os = "macos")))]
fn no_file_flags(_md: &fs::Metadata) -> bool { true }

#[cfg(unix)]
pub fn clone_or_copy(src: &Path, dst: &Path) -> io::Result<Method> {
    clone_or_copy_with(src, dst, || clone_file(src, dst), || {})
}

#[cfg(unix)]
fn is_exdev(err: &io::Error) -> bool { err.raw_os_error() == Some(libc::EXDEV) }

#[cfg(windows)]
fn is_exdev(err: &io::Error) -> bool { err.raw_os_error() == Some(block_clone::ERROR_NOT_SAME_DEVICE) }

#[cfg(not(any(unix, windows)))]
fn is_exdev(_err: &io::Error) -> bool { false }

#[cfg(any(unix, test))]
fn clone_or_copy_with(src: &Path, dst: &Path, clone: impl FnOnce() -> io::Result<()>, on_exdev: impl FnOnce()) -> io::Result<Method> {
    if fs::symlink_metadata(src).is_ok_and(|md| md.is_file()) {
        match clone() {
            Ok(()) => return Ok(Method::Clone),
            Err(e) if is_exdev(&e) => on_exdev(),
            Err(_) => {}
        }
    }
    copy_new(src, dst)?;
    Ok(Method::Copy)
}

/// Copies `src` to a brand-new file `dst` (`create_new`, never following a symlink at `dst`).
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

#[cfg(unix)]
fn clear_nonblock(file: &fs::File) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    let fd = file.as_raw_fd();
    // SAFETY: `fd` is open for the lifetime of `file`.
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if flags < 0 || unsafe { libc::fcntl(fd, libc::F_SETFL, flags & !libc::O_NONBLOCK) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Opens an existing regular store file without following a symlink at the final component.
pub(crate) fn open_regular(path: &Path) -> io::Result<fs::File> {
    open_nonblocking(path, true)
}

/// Opens `path` with `O_NONBLOCK` (avoiding FIFO hangs), verifies regular file on fd, then clears `O_NONBLOCK`.
fn open_nonblocking(path: &Path, no_follow: bool) -> io::Result<fs::File> {
    let mut options = fs::File::options();
    options.read(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::custom_flags(&mut options, libc::O_NONBLOCK | if no_follow { libc::O_NOFOLLOW } else { 0 });
    #[cfg(not(unix))]
    let _ = no_follow;
    let file = options.open(path);
    #[cfg(unix)]
    let file = file.map_err(|e| if no_follow && e.raw_os_error() == Some(libc::ELOOP) { invalid_data("store entry is a symbolic link") } else { e });
    let file = file?;
    if !file.metadata()?.is_file() {
        return Err(invalid_data("not a regular store file"));
    }
    #[cfg(unix)]
    clear_nonblock(&file)?;
    Ok(file)
}

/// `mkdir -p` creating new directories as `0700` on Unix while leaving existing modes intact.
pub(crate) fn create_private_dir_all(dir: &Path) -> io::Result<()> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.create(dir)
}

/// Creates a brand-new `0600` file (`O_EXCL`), never opening an existing entry or symlink.
pub(crate) fn create_private_file(path: &Path) -> io::Result<fs::File> {
    let mut options = fs::File::options();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    options.open(path)
}

pub fn verify_on_read() -> bool {
    std::env::var_os("FORGE_STORE_VERIFY").is_some_and(|v| !v.is_empty() && v != "0")
}

/// Whether `md` had settled before `at` so a later write must change its timestamp.
pub fn settled(md: &fs::Metadata, at: SystemTime) -> bool {
    #[cfg(unix)]
    let changed = {
        let Ok(secs) = u64::try_from(md.ctime()) else { return false };
        UNIX_EPOCH + Duration::new(secs, md.ctime_nsec() as u32)
    };
    #[cfg(not(unix))]
    let Ok(changed) = md.modified() else { return false };
    settled_time(changed, at)
}

fn settled_time(changed: SystemTime, at: SystemTime) -> bool {
    let nanos = changed.duration_since(UNIX_EPOCH).map_or(0, |d| d.subsec_nanos());
    let margin = match nanos {
        0 => Duration::from_secs(2),
        _ if cfg!(target_os = "macos") => Duration::ZERO,
        _ => Duration::from_millis(20),
    };
    changed + margin < at
}

/// Stable per-file identity (`dev`, 128-bit `ino`/file-id, `len`, `mtime`, `ctime`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct FileIdentity {
    pub dev: u64,
    pub ino: u128,
    pub len: u64,
    pub mtime: i64,
    pub mtime_nsec: i64,
    pub ctime: i64,
    pub ctime_nsec: i64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum DirIdentity {
    Dir(Option<FileIdentity>),
    NotDir,
    NotFound,
    OtherError,
}

impl FileIdentity {
    #[cfg(unix)]
    pub(crate) fn from_metadata(md: &fs::Metadata) -> Option<Self> {
        Some(Self { dev: md.dev(), ino: md.ino() as u128, len: md.len(), mtime: md.mtime(), mtime_nsec: md.mtime_nsec(), ctime: md.ctime(), ctime_nsec: md.ctime_nsec() })
    }

    pub(crate) fn from_file(file: &fs::File) -> Option<Self> {
        #[cfg(unix)] { Self::from_metadata(&file.metadata().ok()?) }
        #[cfg(windows)] { win_file_id::from_file(file) }
        #[cfg(not(any(unix, windows)))] { let _ = file; None }
    }

    pub(crate) fn from_path(path: &Path) -> Option<Self> {
        #[cfg(unix)] { Self::from_metadata(&fs::metadata(path).ok()?) }
        #[cfg(windows)] { win_file_id::from_path(path) }
        #[cfg(not(any(unix, windows)))] { let _ = path; None }
    }

    pub(crate) fn dir_from_path(path: &Path) -> DirIdentity {
        #[cfg(windows)] { win_file_id::dir_from_path(path) }
        #[cfg(not(windows))]
        match fs::metadata(path) {
            #[cfg(unix)]
            Ok(md) if md.is_dir() => DirIdentity::Dir(Self::from_metadata(&md)),
            #[cfg(not(unix))]
            Ok(md) if md.is_dir() => DirIdentity::Dir(None),
            Ok(_) => DirIdentity::NotDir,
            Err(e) if e.kind() == io::ErrorKind::NotFound => DirIdentity::NotFound,
            Err(_) => DirIdentity::OtherError,
        }
    }

    pub(crate) fn from_path_with_metadata(path: &Path, md: &fs::Metadata) -> Option<Self> {
        #[cfg(unix)] { let _ = path; Self::from_metadata(md) }
        #[cfg(not(unix))] { let _ = md; Self::from_path(path) }
    }

    pub(crate) fn same_file(&self, other: &Self) -> bool {
        self.dev == other.dev && self.ino == other.ino
    }

    pub(crate) fn stamp_string(&self) -> String {
        #[cfg(windows)]
        { format!("{}:{:032x}:{}:{}:{}:{}:{}", self.dev, self.ino, self.len, self.mtime, self.mtime_nsec, self.ctime, self.ctime_nsec) }
        #[cfg(not(windows))]
        { format!("{}:{}:{}:{}:{}:{}:{}", self.dev, self.ino, self.len, self.mtime, self.mtime_nsec, self.ctime, self.ctime_nsec) }
    }

    pub(crate) fn settled(&self, at: SystemTime) -> bool {
        let to_time = |secs: i64, nsec: i64| Some(UNIX_EPOCH + Duration::new(u64::try_from(secs).ok()?, u32::try_from(nsec).ok()?));
        let Some(ctime) = to_time(self.ctime, self.ctime_nsec) else { return false };
        #[cfg(windows)]
        let Some(changed) = to_time(self.mtime, self.mtime_nsec).map(|m| ctime.max(m)) else { return false };
        #[cfg(not(windows))]
        let changed = ctime;
        settled_time(changed, at)
    }
}

#[cfg(windows)]
mod win_file_id {
    use std::ffi::c_void;
    use std::fs;
    use std::io;
    use std::os::windows::io::AsRawHandle;
    use std::path::Path;
    use super::{DirIdentity, FileIdentity};

    const FILE_BASIC_INFO_CLASS: u32 = 0;
    const FILE_STANDARD_INFO_CLASS: u32 = 1;
    const FILE_ID_INFO_CLASS: u32 = 18;
    const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x10;
    const WINDOWS_TO_UNIX_EPOCH_TICKS: i64 = 116_444_736_000_000_000;

    #[repr(C)] #[derive(Default)]
    struct FileBasicInfo { creation_time: i64, last_access_time: i64, last_write_time: i64, change_time: i64, file_attributes: u32, _pad: u32 }

    #[repr(C)] #[derive(Default)]
    struct FileStandardInfo { allocation_size: i64, end_of_file: i64, number_of_links: u32, delete_pending: u8, directory: u8, _pad: [u8; 2] }

    #[repr(C)] #[derive(Default)]
    struct FileIdInfo { volume_serial_number: u64, file_id: [u8; 16] }

    unsafe extern "system" {
        fn GetFileInformationByHandleEx(file: *mut c_void, info_class: u32, info: *mut c_void, buffer_size: u32) -> i32;
    }

    /// # Safety
    /// `T` must match the exact Win32 structure layout expected by `info_class`.
    unsafe fn query<T: Default>(file: &fs::File, info_class: u32) -> Option<T> {
        let mut out = T::default();
        // SAFETY: `file` is a valid open handle, the caller guarantees `T`
        // matches `info_class`, and `out` lives for the synchronous Win32 call.
        let ok = unsafe { GetFileInformationByHandleEx(file.as_raw_handle(), info_class, (&mut out as *mut T).cast::<c_void>(), size_of::<T>() as u32) };
        (ok != 0).then_some(out)
    }

    fn filetime_to_unix(ticks: i64) -> Option<(i64, i64)> {
        if ticks <= 0 { return None; }
        let u = ticks.checked_sub(WINDOWS_TO_UNIX_EPOCH_TICKS)?;
        Some((u.div_euclid(10_000_000), u.rem_euclid(10_000_000) * 100))
    }

    fn finish_identity(file: &fs::File, basic: &FileBasicInfo, is_dir: bool) -> Option<FileIdentity> {
        // SAFETY: `FILE_ID_INFO_CLASS` (18) fills `FILE_ID_INFO`, matching `FileIdInfo`.
        let id_info: FileIdInfo = unsafe { query(file, FILE_ID_INFO_CLASS)? };
        let ino = u128::from_le_bytes(id_info.file_id);
        if id_info.volume_serial_number == 0 || ino == 0 { return None; }
        let (mtime, mtime_nsec) = filetime_to_unix(basic.last_write_time)?;
        let (ctime, ctime_nsec) = filetime_to_unix(basic.change_time)?;
        let len = if is_dir {
            0
        } else {
            // SAFETY: `FILE_STANDARD_INFO_CLASS` (1) fills `FILE_STANDARD_INFO`, matching `FileStandardInfo`.
            let standard: FileStandardInfo = unsafe { query(file, FILE_STANDARD_INFO_CLASS)? };
            u64::try_from(standard.end_of_file).ok()?
        };
        Some(FileIdentity { dev: id_info.volume_serial_number, ino, len, mtime, mtime_nsec, ctime, ctime_nsec })
    }

    pub(super) fn from_file(file: &fs::File) -> Option<FileIdentity> {
        // SAFETY: `FILE_BASIC_INFO_CLASS` (0) fills `FILE_BASIC_INFO`, matching `FileBasicInfo`.
        let basic: FileBasicInfo = unsafe { query(file, FILE_BASIC_INFO_CLASS)? };
        finish_identity(file, &basic, basic.file_attributes & FILE_ATTRIBUTE_DIRECTORY != 0)
    }

    pub(super) fn from_path(path: &Path) -> Option<FileIdentity> {
        from_file(&super::open_attributes(path).ok()?)
    }

    pub(super) fn dir_from_path(path: &Path) -> DirIdentity {
        let file = match super::open_attributes(path) {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return DirIdentity::NotFound,
            Err(_) => return DirIdentity::OtherError,
        };
        // SAFETY: `FILE_BASIC_INFO_CLASS` (0) fills `FILE_BASIC_INFO`, matching `FileBasicInfo`.
        let Some(basic) = (unsafe { query::<FileBasicInfo>(&file, FILE_BASIC_INFO_CLASS) }) else { return DirIdentity::OtherError };
        if basic.file_attributes & FILE_ATTRIBUTE_DIRECTORY == 0 { return DirIdentity::NotDir; }
        DirIdentity::Dir(finish_identity(&file, &basic, true))
    }
}

/// Exclusive (non-CoW-shared) bytes of `path`, or `None` when unsupported by the OS.
#[cfg(target_os = "macos")]
pub fn private_size(path: &Path) -> Option<u64> {
    use std::os::fd::AsRawFd;
    const MAY_SHARE_BLOCKS: u64 = 0x1;
    const IS_SPARSE: u64 = 0x10;
    let (size, flags) = private_size_and_flags(path)?;
    // Flush pending APFS delayed allocation when a forked child still holds an inherited write fd.
    if flags & MAY_SHARE_BLOCKS == 0
        && (size == 0 || flags & IS_SPARSE != 0)
        && let Ok(file) = open_regular(path)
        && file.metadata().is_ok_and(|md| md.len() > 0)
        // SAFETY: `file` is an open descriptor.
        && unsafe { libc::fsync(file.as_raw_fd()) } == 0
        && let Some((settled, _)) = private_size_and_flags(path)
    {
        return Some(settled);
    }
    Some(size)
}

#[cfg(target_os = "macos")]
fn private_size_and_flags(path: &Path) -> Option<(u64, u64)> {
    use std::ffi::{c_char, c_int, c_void};
    #[repr(C)]
    struct AttrList { bitmapcount: u16, reserved: u16, commonattr: u32, volattr: u32, dirattr: u32, fileattr: u32, forkattr: u32 }
    #[repr(C, packed(4))]
    struct Buf { len: u32, size: i64, flags: u64 }
    unsafe extern "C" {
        fn getattrlist(path: *const c_char, list: *mut c_void, buf: *mut c_void, size: usize, options: u32) -> c_int;
    }
    const ATTR_CMNEXT_PRIVATESIZE: u32 = 0x8;
    const ATTR_CMNEXT_EXT_FLAGS: u32 = 0x200;
    const FSOPT_NOFOLLOW: u32 = 0x1;
    const FSOPT_ATTR_CMN_EXTENDED: u32 = 0x20;
    let p = CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut list = AttrList { bitmapcount: 5, reserved: 0, commonattr: 0, volattr: 0, dirattr: 0, fileattr: 0, forkattr: ATTR_CMNEXT_PRIVATESIZE | ATTR_CMNEXT_EXT_FLAGS };
    let mut buf = Buf { len: 0, size: 0, flags: 0 };
    // SAFETY: the buffers are valid for the sizes passed.
    let r = unsafe { getattrlist(p.as_ptr(), (&raw mut list).cast(), (&raw mut buf).cast(), size_of::<Buf>(), FSOPT_NOFOLLOW | FSOPT_ATTR_CMN_EXTENDED) };
    let (len, size, flags) = (buf.len, buf.size, buf.flags);
    (r == 0 && len as usize >= size_of::<Buf>() && size >= 0).then_some((size as u64, flags))
}

#[cfg(target_os = "linux")]
pub fn private_size(path: &Path) -> Option<u64> {
    use std::os::fd::AsRawFd;
    const FS_IOC_FIEMAP: u64 = 0xC020_660B;
    const FIEMAP_FLAG_SYNC: u32 = 0x0000_0001;
    const FIEMAP_EXTENT_LAST: u32 = 0x0001;
    const FIEMAP_EXTENT_SHARED: u32 = 0x2000;
    const BATCH: usize = 64;
    #[repr(C)] #[derive(Clone, Copy, Default)]
    struct FiemapExtent { fe_logical: u64, fe_physical: u64, fe_length: u64, fe_reserved64: [u64; 2], fe_flags: u32, fe_reserved: [u32; 3] }
    #[repr(C)]
    struct Fiemap { fm_start: u64, fm_length: u64, fm_flags: u32, fm_mapped_extents: u32, fm_extent_count: u32, fm_reserved: u32, fm_extents: [FiemapExtent; BATCH] }
    let file = open_nonblocking(path, true).ok()?;
    if file.metadata().ok()?.blocks() == 0 { return Some(0); }
    let (mut private, mut shared, mut start) = (0u64, 0u64, 0u64);
    loop {
        let mut fm = Fiemap {
            fm_start: start, fm_length: u64::MAX, fm_flags: if start == 0 { FIEMAP_FLAG_SYNC } else { 0 },
            fm_mapped_extents: 0, fm_extent_count: BATCH as u32, fm_reserved: 0, fm_extents: [FiemapExtent::default(); BATCH],
        };
        // SAFETY: `fm` holds room for the `fm_extent_count` extents it asks for.
        if unsafe { libc::ioctl(file.as_raw_fd(), FS_IOC_FIEMAP as libc::Ioctl, &raw mut fm) } != 0 { return None; }
        let extents = &fm.fm_extents[..(fm.fm_mapped_extents as usize).min(BATCH)];
        let Some(last) = extents.last() else { break };
        for e in extents {
            if e.fe_flags & FIEMAP_EXTENT_SHARED != 0 { shared = shared.saturating_add(e.fe_length); } else { private = private.saturating_add(e.fe_length); }
        }
        let next = last.fe_logical.saturating_add(last.fe_length);
        if last.fe_flags & FIEMAP_EXTENT_LAST != 0 || next <= start { break; }
        start = next;
    }
    let allocated = file.metadata().ok()?.blocks().saturating_mul(512);
    Some(match (private, shared) {
        (_, 0) => allocated,
        (0, _) => 0,
        (private, shared) => (u128::from(allocated) * u128::from(private) / (u128::from(private) + u128::from(shared))) as u64,
    })
}

#[cfg(all(unix, not(any(target_os = "macos", target_os = "linux"))))]
pub fn private_size(_path: &Path) -> Option<u64> { None }

pub fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

pub(crate) fn esc(s: &str) -> Cow<'_, str> {
    let mut chars = s.match_indices(['\\', '\n', '\t', '\r']).peekable();
    if chars.peek().is_none() { return Cow::Borrowed(s); }
    let (mut escaped, mut start) = (String::with_capacity(s.len() + 1), 0);
    for (i, m) in chars {
        escaped.push_str(&s[start..i]);
        escaped.push_str(match m.as_bytes()[0] { b'\\' => "\\\\", b'\n' => "\\n", b'\t' => "\\t", _ => "\\r" });
        start = i + 1;
    }
    escaped.push_str(&s[start..]);
    Cow::Owned(escaped)
}

pub(crate) fn unesc(s: &str) -> String {
    if !s.contains('\\') { return s.to_owned(); }
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars();
    while let Some(c) = it.next() {
        if c != '\\' { out.push(c); continue; }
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

/// Validates 64 lowercase hex digits (BLAKE3 digest) so keys can never escape their shard.
pub(crate) fn valid_blob_id(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

const COMPRESSED_BLOB_SUFFIX: &str = ".zst";
const LOCAL_ZSTD_LEVEL: i32 = crate::s3::ZSTD_LEVEL;
const MAX_LOCAL_ZSTD_WINDOW_LOG: u32 = crate::s3::MAX_BLOB_ZSTD_WINDOW_LOG;
const MIN_COMPRESS_BLOB_BYTES: u64 = 4096;
const MIN_COMPRESS_SAVINGS_BYTES: u64 = 1024;
const MAX_COMPRESS_BLOB_BYTES: u64 = crate::s3::MAX_BLOB_DECOMPRESSED as u64;
const MAX_LOCAL_BLOB_DECOMPRESSED: u64 = 1 << 30;
pub const COLD_BLOB_AGE: Duration = Duration::from_secs(24 * 3600);
pub const DEFAULT_INCR_MAX_BYTES: u64 = 384 << 20;
const MAX_INCREMENTAL_SESSION_BYTES: u64 = 256 << 20;
pub(crate) const MAX_INCREMENTAL_RAW_BYTES: u64 = chunks::RAW_LIMIT;
pub const MAX_INCR_FILES: u32 = 4096;
const MAX_INCR_NAME_LEN: usize = 4096;
pub const INCR_ZSTD_LEVEL: i32 = 1;
const INCR_PACK_MAGIC: [u8; 8] = *b"FINCR002";
const INCR_GC_INTERVAL: Duration = Duration::from_secs(30);

pub fn max_incremental_pack_bytes(incr_max_bytes: u64) -> u64 {
    if incr_max_bytes == 0 { 0 } else { (incr_max_bytes / 4).clamp(16 << 20, 128 << 20) }
}

pub fn incr_gc_target(max_bytes: u64) -> u64 {
    ((max_bytes as u128 * 85) / 100) as u64
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BlobEntry<'a> {
    Raw(&'a str),
    Compressed(&'a str),
}

impl<'a> BlobEntry<'a> {
    fn sha(self) -> &'a str {
        match self {
            BlobEntry::Raw(sha) | BlobEntry::Compressed(sha) => sha,
        }
    }
}

fn parse_blob_entry_name(name: &str) -> Option<BlobEntry<'_>> {
    if valid_blob_id(name) {
        return Some(BlobEntry::Raw(name));
    }
    name.strip_suffix(COMPRESSED_BLOB_SUFFIX).filter(|s| valid_blob_id(s)).map(BlobEntry::Compressed)
}

fn parse_blob_path(path: &Path) -> Option<(bool, String)> {
    match parse_blob_entry_name(path.file_name()?.to_str()?)? {
        BlobEntry::Raw(sha) => Some((false, sha.to_owned())),
        BlobEntry::Compressed(sha) => Some((true, sha.to_owned())),
    }
}

const MAX_INLINE: usize = 256 << 10;
const MAX_INLINE_HEX: usize = 32 << 10;

pub(crate) fn inline_parts(reference: &str) -> Option<(&str, &str)> {
    let (sha, hex) = reference.strip_prefix("lz4:")?.split_once(':')?;
    (valid_blob_id(sha) && (8..=MAX_INLINE_HEX).contains(&hex.len())
        && hex.len().is_multiple_of(2) && hex.bytes().all(|b| b.is_ascii_hexdigit()))
        .then_some((sha, hex))
}

pub(crate) fn valid_replay(reference: &str) -> bool {
    valid_blob_id(reference) || inline_parts(reference).is_some()
}

const BLOB_TRANSITION_ATTEMPTS: usize = 3;

/// True on `NotFound`, or on Windows `PermissionDenied` (`STATUS_DELETE_PENDING` during `<sha>` <-> `<sha>.zst` transitions).
fn is_missing_or_delete_pending(err: &io::Error, allow_delete_pending: bool) -> bool {
    err.kind() == io::ErrorKind::NotFound || (allow_delete_pending && err.kind() == io::ErrorKind::PermissionDenied)
}

fn is_missing_or_win_delete_pending(err: &io::Error) -> bool {
    is_missing_or_delete_pending(err, cfg!(windows))
}

/// True when a failed `.zst` promotion still allows streaming directly from `<sha>.zst` (excludes data corruption).
fn promotion_failure_can_stream(err: &io::Error) -> bool {
    matches!(err.kind(), io::ErrorKind::PermissionDenied | io::ErrorKind::ReadOnlyFilesystem | io::ErrorKind::StorageFull | io::ErrorKind::QuotaExceeded)
}

fn merge_retryable_blob_err(slot: &mut Option<io::Error>, err: io::Error) {
    if slot.as_ref().is_none_or(|prev| prev.kind() == io::ErrorKind::NotFound) {
        *slot = Some(err);
    }
}

fn backoff_blob_retry(last_err: Option<&io::Error>, allow_delete_pending: bool) {
    if allow_delete_pending && last_err.is_some_and(|e| e.kind() == io::ErrorKind::PermissionDenied) {
        std::thread::sleep(Duration::from_millis(1));
    } else {
        std::thread::yield_now();
    }
}

/// Tries `try_raw` then `try_zst` across concurrent `<sha>` <-> `<sha>.zst` transitions,
/// preserving non-`NotFound` errors if all attempts fail.
fn retry_raw_or_compressed<T>(
    mut try_raw: impl FnMut() -> io::Result<T>,
    mut try_zst: impl FnMut() -> io::Result<T>,
    allow_delete_pending: bool,
) -> io::Result<T> {
    let mut last_err = None;
    for attempt in 0..BLOB_TRANSITION_ATTEMPTS {
        let mut iter_err = None;
        match try_raw() {
            Ok(val) => return Ok(val),
            Err(e) if is_missing_or_delete_pending(&e, allow_delete_pending) => merge_retryable_blob_err(&mut iter_err, e),
            Err(e) => return Err(e),
        }
        match try_zst() {
            Ok(val) => return Ok(val),
            Err(e) if is_missing_or_delete_pending(&e, allow_delete_pending) => merge_retryable_blob_err(&mut iter_err, e),
            Err(e) => return Err(e),
        }
        last_err = iter_err;
        if attempt + 1 < BLOB_TRANSITION_ATTEMPTS {
            backoff_blob_retry(last_err.as_ref(), allow_delete_pending);
        }
    }
    Err(last_err.unwrap_or_else(|| io::Error::new(io::ErrorKind::NotFound, "blob not found")))
}

/// Retries a directory rename on transient `PermissionDenied` (Windows AV/indexer) up to 3 times while `retry()`.
fn retry_denied(retry: impl Fn() -> bool, mut rename: impl FnMut() -> io::Result<()>) -> io::Result<()> {
    for _ in 0..3 {
        match rename() {
            Err(e) if e.kind() == io::ErrorKind::PermissionDenied && retry() => std::thread::sleep(Duration::from_millis(50)),
            done => return done,
        }
    }
    rename()
}

fn raw_blob_live(raw: &Path, expected_size: Option<u64>) -> bool {
    let md = if cfg!(windows) { open_regular(raw).and_then(|f| f.metadata()) } else { fs::symlink_metadata(raw) };
    md.is_ok_and(|md| md.is_file() && expected_size.is_none_or(|sz| md.len() == sz))
}

fn store_file_metadata(path: &Path, size: Option<u64>) -> io::Result<fs::Metadata> {
    let md = fs::symlink_metadata(path)?;
    if !md.is_file() {
        return Err(invalid_data("not a regular store file"));
    }
    if size.is_some_and(|s| s != md.len()) {
        return Err(invalid_data("store file truncated or incorrect size"));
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
        return Err(invalid_data("store file truncated or incorrect size"));
    }
    verify_file_contents(&mut file, sha, size, bytes)?;
    Ok(file)
}

const STREAM_BUF_SIZE: usize = 64 * 1024;

fn stream_and_verify(
    from: &mut fs::File,
    sha: &str,
    size: u64,
    buf: &mut Vec<u8>,
    mut sink: impl FnMut(&[u8]) -> io::Result<()>,
) -> io::Result<()> {
    buf.resize(STREAM_BUF_SIZE, 0);
    let mut hasher = blake3::Hasher::new();
    let mut total: u64 = 0;
    loop {
        let n = from.read(buf)?;
        if n == 0 { break; }
        total = total.saturating_add(n as u64);
        if total > size { return Err(invalid_data("stored blob does not match its hash")); }
        hasher.update(&buf[..n]);
        sink(&buf[..n])?;
    }
    if total != size || hasher.finalize().to_hex().as_str() != sha {
        return Err(invalid_data("stored blob does not match its hash"));
    }
    Ok(())
}

fn verify_file_stream(file: &mut fs::File, sha: &str, size: u64, buf: &mut Vec<u8>) -> io::Result<()> {
    stream_and_verify(file, sha, size, buf, |_| Ok(()))
}

fn copy_and_verify(from: &mut fs::File, to: &mut fs::File, sha: &str, size: u64, buf: &mut Vec<u8>) -> io::Result<()> {
    stream_and_verify(from, sha, size, buf, |chunk| to.write_all(chunk))
}

fn verify_file_contents(file: &mut fs::File, sha: &str, size: u64, bytes: &mut Vec<u8>) -> io::Result<()> {
    bytes.clear();
    let len = usize::try_from(size).map_err(io::Error::other)?;
    bytes.try_reserve_exact(len).map_err(io::Error::other)?;
    file.take(size.saturating_add(1)).read_to_end(bytes)?;
    if bytes.len() != len || !hash::matches(bytes, sha) {
        return Err(invalid_data("stored blob does not match its hash"));
    }
    Ok(())
}

const MAX_MANIFEST: u64 = 64 << 20;

fn read_manifest_text(path: &Path) -> io::Result<String> {
    let mut text = String::new();
    open_regular(path)?.take(MAX_MANIFEST).read_to_string(&mut text)?;
    Ok(text)
}

/// Captures underlying OS read errors so zstd framing errors map cleanly to `InvalidData`.
struct TrackReadError<R> {
    inner: R,
    io_err: Option<io::Error>,
}

impl<R> TrackReadError<R> {
    fn new(inner: R) -> Self { Self { inner, io_err: None } }
}

impl<R: Read> Read for TrackReadError<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.inner.read(buf).map_err(|e| {
            let (kind, msg) = (e.kind(), e.to_string());
            self.io_err = Some(e);
            io::Error::new(kind, msg)
        })
    }
}

fn decompress_and_verify<R: Read>(
    reader: R,
    sha: &str,
    expected_size: Option<u64>,
    max_uncompressed: u64,
    buf: &mut Vec<u8>,
    mut on_chunk: impl FnMut(&[u8]) -> io::Result<()>,
) -> io::Result<u64> {
    let cap = expected_size.map_or(max_uncompressed, |sz| sz.min(max_uncompressed));
    if expected_size.is_some_and(|sz| sz > max_uncompressed) {
        return Err(invalid_data("compressed blob exceeds maximum size"));
    }
    let mut decoder = zstd::stream::read::Decoder::with_buffer(io::BufReader::new(TrackReadError::new(reader)))
        .map_err(|e| invalid_data(format!("corrupt compressed blob: {e}")))?;
    decoder.window_log_max(MAX_LOCAL_ZSTD_WINDOW_LOG)
        .map_err(|e| invalid_data(format!("invalid zstd window limit: {e}")))?;
    buf.resize(STREAM_BUF_SIZE, 0);
    let mut hasher = blake3::Hasher::new();
    let mut total: u64 = 0;
    loop {
        let n = decoder.read(buf).map_err(|e| {
            decoder.get_mut().get_mut().io_err.take().unwrap_or_else(|| invalid_data(format!("corrupt compressed blob: {e}")))
        })?;
        if n == 0 { break; }
        total = total.saturating_add(n as u64);
        if total > cap { return Err(invalid_data("compressed blob exceeds expected size")); }
        hasher.update(&buf[..n]);
        on_chunk(&buf[..n])?;
    }
    if expected_size.is_some_and(|sz| total != sz) || hasher.finalize().to_hex().as_str() != sha {
        return Err(invalid_data("stored blob does not match its hash"));
    }
    Ok(total)
}

fn verify_compressed_blob(path: &Path, sha: &str, expected_size: Option<u64>, buf: &mut Vec<u8>) -> io::Result<u64> {
    let file = open_regular(path)?;
    if file.metadata()?.len() == 0 { return Err(invalid_data("empty compressed blob")); }
    decompress_and_verify(file, sha, expected_size, MAX_LOCAL_BLOB_DECOMPRESSED, buf, |_| Ok(()))
}

fn compressed_blob_size(path: &Path, sha: &str) -> io::Result<u64> {
    let mut file = open_regular(path)?;
    if file.metadata()?.len() == 0 { return Err(invalid_data("empty compressed blob")); }
    let (mut hdr, mut filled) = ([0u8; 18], 0);
    while filled < hdr.len() {
        let n = file.read(&mut hdr[filled..])?;
        if n == 0 { break; }
        filled += n;
    }
    match zstd::zstd_safe::get_frame_content_size(&hdr[..filled]) {
        Ok(Some(size)) if size <= MAX_LOCAL_BLOB_DECOMPRESSED => Ok(size),
        Ok(Some(_)) => Err(invalid_data("compressed blob exceeds maximum size")),
        Ok(None) => {
            file.seek(io::SeekFrom::Start(0))?;
            decompress_and_verify(file, sha, None, MAX_LOCAL_BLOB_DECOMPRESSED, &mut Vec::new(), |_| Ok(()))
        }
        Err(_) => Err(invalid_data("corrupt compressed blob header")),
    }
}

struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self { Self { path, armed: true } }
    fn disarm(&mut self) { self.armed = false; }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed { let _ = fs::remove_file(&self.path); }
    }
}

fn read_verified_compressed_bytes(path: &Path, sha: &str, expected_size: Option<u64>) -> io::Result<Vec<u8>> {
    let file = open_regular(path)?;
    if file.metadata()?.len() == 0 { return Err(invalid_data("empty compressed blob")); }
    let mut out = Vec::new();
    if let Some(cap) = expected_size.and_then(|sz| usize::try_from(sz).ok()) {
        out.try_reserve_exact(cap).map_err(io::Error::other)?;
    }
    decompress_and_verify(file, sha, expected_size, MAX_LOCAL_BLOB_DECOMPRESSED, &mut Vec::new(), |c| {
        out.extend_from_slice(c);
        Ok(())
    })?;
    Ok(out)
}

fn compress_and_verify(from: &mut fs::File, to: fs::File, sha: &str, expected_size: u64, buf: &mut Vec<u8>) -> io::Result<(fs::File, u64)> {
    let mut encoder = zstd::stream::write::Encoder::new(io::BufWriter::new(to), LOCAL_ZSTD_LEVEL)?;
    encoder.set_pledged_src_size(Some(expected_size))?;
    stream_and_verify(from, sha, expected_size, buf, |chunk| encoder.write_all(chunk))?;
    let mut writer = encoder.finish()?;
    writer.flush()?;
    let to = writer.into_inner().map_err(io::IntoInnerError::into_error)?;
    let compressed_len = to.metadata()?.len();
    Ok((to, compressed_len))
}

fn verified_bytes(path: &Path, sha: &str) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    read_verified(path, sha, None, &mut bytes)?;
    Ok(bytes)
}

pub(crate) fn decode_inline(sha: &str, hex: &str) -> io::Result<Vec<u8>> {
    let invalid = || invalid_data("invalid inline store data");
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
    if bytes.len() != size || !hash::matches(&bytes, sha) {
        return Err(invalid());
    }
    Ok(bytes)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Output {
    pub rel: String,
    pub sha: String,
    pub size: u64,
    pub exec: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IncrementalPack {
    pub sha: String,
    pub compressed_bytes: u64,
    pub raw_bytes: u64,
    pub file_count: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IncrementalPayload {
    V2(IncrementalPack),
    V3(IncrementalPack, Vec<String>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IncrementalSession {
    pub crate_dir: String,
    pub session_dir: String,
    pub payload: IncrementalPayload,
}

pub struct StagedIncrementalPack {
    data: StagedData,
    pub crate_dir: String,
    pub session_dir: String,
    pub pack: IncrementalPack,
}

enum PackFormat<'a> {
    Auto(&'a str),
    #[cfg(test)]
    Forced(bool),
}

enum StagedData {
    Solid(TempFileGuard),
    Chunked(chunks::Staged),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackRefusal {
    Leak,
    TooLarge,
    Unusable,
}

const INCR_RECORD_HEADER_V2: &str = "forge-incr\t2";
const INCR_RECORD_HEADER_V3: &str = "forge-incr\t3";
const MAX_CHUNK_RECORD: u64 = 256 << 10;

fn read_incremental_text(path: &Path) -> io::Result<String> {
    let mut text = String::new();
    open_regular(path)?.take(MAX_CHUNK_RECORD + 1).read_to_string(&mut text)?;
    if text.len() as u64 > MAX_CHUNK_RECORD {
        return Err(invalid_data("oversized incremental record"));
    }
    Ok(text)
}

fn valid_incr_rel_path(name: &str) -> bool {
    name.len() <= MAX_INCR_NAME_LEN
        && valid_rel_subpath(name)
        && name.split('/').all(|c| !c.ends_with(".lock") && !c.ends_with("-working"))
}

impl IncrementalSession {
    pub fn is_valid(&self) -> bool {
        if !valid_single_component(&self.crate_dir)
            || !valid_single_component(&self.session_dir)
            || !is_finalized_session_name(&self.session_dir)
        {
            return false;
        }
        match &self.payload {
            IncrementalPayload::V3(pack, ids) => {
                valid_blob_id(&pack.sha)
                    && self.crate_dir.len() <= MAX_INCR_NAME_LEN
                    && self.session_dir.len() <= MAX_INCR_NAME_LEN
                    && (1..=chunks::MAX_COMPRESSED).contains(&pack.compressed_bytes)
                    && pack.raw_bytes <= chunks::RAW_LIMIT
                    && (1..=MAX_INCR_FILES).contains(&pack.file_count)
                    && (1..=chunks::MAX_BLOCKS).contains(&ids.len())
                    && ids.iter().all(|id| valid_blob_id(id))
            }
            IncrementalPayload::V2(pack) => {
                valid_blob_id(&pack.sha)
                    && pack.compressed_bytes > 0
                    && pack.raw_bytes <= MAX_INCREMENTAL_SESSION_BYTES
                    && (1..=MAX_INCR_FILES).contains(&pack.file_count)
            }
        }
    }

    pub fn to_text(&self) -> String {
        let (header, pack, ids) = match &self.payload {
            IncrementalPayload::V2(pack) => (INCR_RECORD_HEADER_V2, pack, &[][..]),
            IncrementalPayload::V3(pack, ids) => (INCR_RECORD_HEADER_V3, pack, ids.as_slice()),
        };
        let mut s = String::with_capacity(256);
        writeln!(s, "{header}\ncrate-dir\t{}\nsession-dir\t{}\npack\t{}\t{}\t{}\t{}", esc(&self.crate_dir), esc(&self.session_dir), pack.sha, pack.compressed_bytes, pack.raw_bytes, pack.file_count).unwrap();
        for id in ids {
            writeln!(s, "chunk\t{id}").unwrap();
        }
        writeln!(s, "end").unwrap();
        s
    }

    pub fn parse(text: &str) -> Option<Self> {
        let mut lines = text.lines();
        let chunked = match lines.next()? {
            INCR_RECORD_HEADER_V2 => false,
            INCR_RECORD_HEADER_V3 => true,
            _ => return None,
        };
        let (mut ids, mut crate_dir, mut session_dir, mut pack, mut ended) = (Vec::new(), None, None, None, false);
        for line in lines {
            if ended { return None; }
            let mut fields = line.split('\t');
            match fields.next()? {
                "crate-dir" if crate_dir.is_none() => {
                    let dir = unesc(fields.next()?);
                    if !valid_single_component(&dir) { return None; }
                    crate_dir = Some(dir);
                }
                "session-dir" if session_dir.is_none() => {
                    let dir = unesc(fields.next()?);
                    if !valid_single_component(&dir) || !is_finalized_session_name(&dir) { return None; }
                    session_dir = Some(dir);
                }
                "chunk" if chunked && pack.is_some() => {
                    let id = fields.next()?;
                    if ids.len() >= chunks::MAX_BLOCKS || !valid_blob_id(id) { return None; }
                    ids.push(id.to_owned());
                }
                "pack" if pack.is_none() => {
                    pack = Some(IncrementalPack {
                        sha: fields.next()?.to_string(),
                        compressed_bytes: fields.next()?.parse().ok()?,
                        raw_bytes: fields.next()?.parse().ok()?,
                        file_count: fields.next()?.parse().ok()?,
                    });
                }
                "end" => ended = true,
                _ => return None,
            }
            if fields.next().is_some() { return None; }
        }
        if !ended { return None; }
        let payload = if chunked { IncrementalPayload::V3(pack?, ids) } else { IncrementalPayload::V2(pack?) };
        let session = Self { crate_dir: crate_dir?, session_dir: session_dir?, payload };
        session.is_valid().then_some(session)
    }

    #[cfg(test)]
    pub fn pack_sha(&self) -> Option<&str> {
        match &self.payload {
            IncrementalPayload::V2(pack) => Some(&pack.sha),
            IncrementalPayload::V3(..) => None,
        }
    }

    fn pack_names(&self) -> Vec<String> {
        match &self.payload {
            IncrementalPayload::V2(pack) => vec![format!("{}{COMPRESSED_BLOB_SUFFIX}", pack.sha)],
            IncrementalPayload::V3(_, ids) => {
                let mut names: Vec<_> = ids.iter().map(|id| format!("{id}{}", chunks::SUFFIX)).collect();
                names.sort_unstable();
                names.dedup();
                names
            }
        }
    }
}

fn pack_name(path: &Path) -> Option<String> {
    let name = path.file_name()?.to_str()?;
    let id = name.strip_suffix(COMPRESSED_BLOB_SUFFIX).or_else(|| name.strip_suffix(chunks::SUFFIX))?;
    (valid_blob_id(id) && path.parent()?.file_name()? == &id[..2]).then(|| name.to_owned())
}

#[derive(Default)]
struct PackRefs(HashMap<String, (usize, u64)>);

impl PackRefs {
    fn add(&mut self, names: &[String], disk: &HashMap<String, (PathBuf, u64)>) {
        for name in names {
            self.0.entry(name.clone()).or_insert((0, disk[name].1)).0 += 1;
        }
    }

    fn bytes(&self) -> u64 { self.0.values().map(|(_, size)| size).sum() }

    fn release(&mut self, names: &[String]) -> u64 {
        let mut freed = 0;
        for name in names {
            let (count, size) = self.0.get_mut(name).unwrap();
            *count -= 1;
            if *count == 0 { freed += *size; }
        }
        freed
    }
}

enum PackSink<'a> {
    VerifyOnly,
    ExtractTo(&'a Path),
}

const MAX_INCR_FRAMING: u64 = (MAX_INCR_FILES as u64) * (MAX_INCR_NAME_LEN as u64 + 16) + 64;

struct HashingLimitedReader<R> {
    inner: R,
    hasher: blake3::Hasher,
    total_read: u64,
    limit: u64,
}

impl<R: Read> HashingLimitedReader<R> {
    fn new(inner: R, limit: u64) -> Self {
        Self { inner, hasher: blake3::Hasher::new(), total_read: 0, limit }
    }

    fn read_exact_checked(&mut self, mut buf: &mut [u8]) -> io::Result<()> {
        while !buf.is_empty() {
            let n = self.read(buf)?;
            if n == 0 { return Err(invalid_data("unexpected EOF in incremental pack")); }
            buf = &mut buf[n..];
        }
        Ok(())
    }
}

impl<R: Read> Read for HashingLimitedReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        if n > 0 {
            self.total_read = self.total_read.saturating_add(n as u64);
            if self.total_read > self.limit {
                return Err(invalid_data("incremental pack exceeds maximum decompressed stream size"));
            }
            self.hasher.update(&buf[..n]);
        }
        Ok(n)
    }
}

fn decode_incremental_pack_stream(
    file: fs::File,
    expected_sha: &str,
    expected_raw_bytes: Option<u64>,
    expected_file_count: Option<u32>,
    sink: PackSink<'_>,
) -> io::Result<(u64, u32)> {
    if !valid_blob_id(expected_sha) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid incremental pack hash"));
    }
    if expected_raw_bytes.is_some_and(|r| r > MAX_INCREMENTAL_SESSION_BYTES) {
        return Err(invalid_data("incremental pack exceeds maximum session size"));
    }
    if expected_file_count.is_some_and(|c| c == 0 || c > MAX_INCR_FILES) {
        return Err(invalid_data("incremental pack exceeds maximum file count"));
    }
    if file.metadata()?.len() == 0 {
        return Err(invalid_data("empty incremental pack"));
    }
    let mut decoder = zstd::stream::read::Decoder::with_buffer(io::BufReader::new(TrackReadError::new(file)))
        .map_err(|e| invalid_data(format!("corrupt incremental pack: {e}")))?;
    decoder.window_log_max(MAX_LOCAL_ZSTD_WINDOW_LOG)
        .map_err(|e| invalid_data(format!("invalid zstd window limit: {e}")))?;

    struct SolidReader<'a>(zstd::stream::read::Decoder<'a, io::BufReader<TrackReadError<fs::File>>>);
    impl Read for SolidReader<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.0.read(buf).map_err(|e| {
                self.0.get_mut().get_mut().io_err.take().unwrap_or_else(|| invalid_data(format!("corrupt incremental pack: {e}")))
            })
        }
    }
    extract_incremental_stream(SolidReader(decoder), expected_sha, expected_raw_bytes, expected_file_count, MAX_INCREMENTAL_SESSION_BYTES, sink)
}

fn extract_incremental_stream(
    input: impl Read,
    expected_sha: &str,
    expected_raw_bytes: Option<u64>,
    expected_file_count: Option<u32>,
    raw_limit: u64,
    sink: PackSink<'_>,
) -> io::Result<(u64, u32)> {
    let mut reader = HashingLimitedReader::new(input, raw_limit + MAX_INCR_FRAMING);
    let mut magic = [0u8; 8];
    reader.read_exact_checked(&mut magic)?;
    if magic != INCR_PACK_MAGIC { return Err(invalid_data("bad incremental pack magic")); }

    let mut count_buf = [0u8; 4];
    reader.read_exact_checked(&mut count_buf)?;
    let file_count = u32::from_le_bytes(count_buf);
    if file_count == 0 || file_count > MAX_INCR_FILES { return Err(invalid_data("invalid incremental pack file count")); }
    if expected_file_count.is_some_and(|c| c != file_count) { return Err(invalid_data("incremental pack file count mismatch")); }

    let (mut prev_name, mut total_raw, mut buf) = (None::<String>, 0u64, vec![0u8; STREAM_BUF_SIZE]);
    for _ in 0..file_count {
        let mut name_len_buf = [0u8; 2];
        reader.read_exact_checked(&mut name_len_buf)?;
        let name_len = u16::from_le_bytes(name_len_buf) as usize;
        if name_len == 0 || name_len > MAX_INCR_NAME_LEN { return Err(invalid_data("invalid incremental pack filename length")); }
        let mut name_bytes = vec![0u8; name_len];
        reader.read_exact_checked(&mut name_bytes)?;
        let name = String::from_utf8(name_bytes).map_err(|_| invalid_data("non-UTF-8 incremental pack filename"))?;
        if !valid_incr_rel_path(&name) { return Err(invalid_data("invalid incremental pack subpath")); }
        if prev_name.as_deref().is_some_and(|prev| name.as_str() <= prev) {
            return Err(invalid_data("incremental pack entries are unsorted or duplicated"));
        }

        let mut data_len_buf = [0u8; 8];
        reader.read_exact_checked(&mut data_len_buf)?;
        let data_len = u64::from_le_bytes(data_len_buf);
        total_raw = total_raw.checked_add(data_len).ok_or_else(|| invalid_data("incremental pack size overflow"))?;
        if total_raw > raw_limit || expected_raw_bytes.is_some_and(|r| total_raw > r) {
            return Err(invalid_data("incremental pack exceeds maximum session size"));
        }

        let mut out_file = match sink {
            PackSink::VerifyOnly => None,
            PackSink::ExtractTo(dir) => {
                let dest = dir.join(&name);
                if let Some(parent) = dest.parent() { fs::create_dir_all(parent)?; }
                let mut opts = fs::File::options();
                opts.write(true).create_new(true);
                #[cfg(unix)]
                std::os::unix::fs::OpenOptionsExt::mode(&mut opts, 0o644);
                Some(io::BufWriter::new(opts.open(&dest)?))
            }
        };

        let mut remaining = data_len;
        while remaining > 0 {
            let chunk = remaining.min(buf.len() as u64) as usize;
            let n = reader.read(&mut buf[..chunk])?;
            if n == 0 { return Err(invalid_data("truncated file payload in incremental pack")); }
            if let Some(w) = out_file.as_mut() { w.write_all(&buf[..n])?; }
            remaining -= n as u64;
        }
        if let Some(mut w) = out_file { w.flush()?; }
        prev_name = Some(name);
    }

    let mut trailing = [0u8; 1];
    if reader.read(&mut trailing)? != 0 { return Err(invalid_data("trailing bytes after incremental pack entries")); }
    if expected_raw_bytes.is_some_and(|r| total_raw != r) { return Err(invalid_data("incremental pack raw byte count mismatch")); }
    if reader.hasher.finalize().to_hex().as_str() != expected_sha {
        return Err(invalid_data("incremental pack does not match its BLAKE3 digest"));
    }
    Ok((total_raw, file_count))
}

fn verify_incremental_pack(path: &Path, sha: &str, expected_compressed: Option<u64>, expected_raw: Option<u64>, expected_files: Option<u32>) -> io::Result<(u64, u64, u32)> {
    let file = open_regular(path)?;
    let compressed_len = file.metadata()?.len();
    if compressed_len == 0 { return Err(invalid_data("empty incremental pack")); }
    if expected_compressed.is_some_and(|c| c != compressed_len) { return Err(invalid_data("incremental pack compressed size mismatch")); }
    let (raw_bytes, file_count) = decode_incremental_pack_stream(file, sha, expected_raw, expected_files, PackSink::VerifyOnly)?;
    Ok((compressed_len, raw_bytes, file_count))
}

pub(crate) fn is_finalized_session_name(name: &str) -> bool {
    name.starts_with("s-") && !name.ends_with(".lock") && !name.ends_with("-working")
}

pub(crate) fn incremental_session_lock_name(session_dir: &str) -> Option<String> {
    if !is_finalized_session_name(session_dir) { return None; }
    let (prefix, hash) = session_dir.rsplit_once('-')?;
    (!hash.is_empty() && prefix.starts_with("s-") && prefix[2..].contains('-')).then(|| format!("{prefix}.lock"))
}

pub(crate) fn has_finalized_incremental_session(crate_dir: &Path) -> bool {
    fs::read_dir(crate_dir).ok().into_iter().flatten().flatten().any(|e| {
        e.file_type().is_ok_and(|t| t.is_dir()) && e.file_name().to_str().is_some_and(is_finalized_session_name)
    })
}

pub(crate) fn cleanup_stale_temp_dirs(parent: &Path, prefix: &str, max_age: Duration) {
    let now = SystemTime::now();
    for entry in fs::read_dir(parent).into_iter().flatten().flatten() {
        let Some(name) = entry.file_name().into_string().ok() else { continue };
        if !name.starts_with(prefix) { continue; }
        let path = entry.path();
        if let Ok(md) = fs::symlink_metadata(&path) && md.is_dir() && md.modified().ok().and_then(|t| now.duration_since(t).ok()).is_some_and(|age| age >= max_age) {
            let _ = fs::remove_dir_all(&path);
        }
    }
}

pub(crate) fn valid_single_component(s: &str) -> bool {
    if s.is_empty() || s.contains(['/', '\\']) { return false; }
    let mut comps = Path::new(s).components();
    matches!(comps.next(), Some(Component::Normal(_))) && comps.next().is_none()
}

fn valid_rel_subpath(s: &str) -> bool {
    !s.is_empty() && !s.contains('\\') && {
        let mut any = false;
        Path::new(s).components().all(|c| { any = true; matches!(c, Component::Normal(_)) }) && any
    }
}

/// Manifest of one compiled unit (`v2/units/<ab>/<K1>/<K2>`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Manifest {
    pub crate_name: String,
    pub created: u64,
    pub compile_ms: u64,
    pub final_link: bool,
    pub inputs: Vec<(String, String)>,
    pub env: Vec<(String, Option<String>)>,
    pub outputs: Vec<Output>,
    pub depinfo: Option<(String, String)>,
    pub stderr: String,
    pub stdout: String,
}

impl Manifest {
    pub fn to_text(&self) -> String {
        let mut s = String::from("forge-manifest\t2\n");
        writeln!(s, "crate\t{}\ncreated\t{}\nms\t{}", esc(&self.crate_name), self.created, self.compile_ms).unwrap();
        if self.final_link { s.push_str("final-link\n"); }
        for (path, sha) in &self.inputs { writeln!(s, "in\t{sha}\t{}", esc(path)).unwrap(); }
        for (name, value) in &self.env {
            match value {
                Some(v) => {
                    let kind = if v.contains(['\r', '\n']) { "env-multiline" } else { "env" };
                    writeln!(s, "{kind}\t{}\t{}", esc(name), esc(v)).unwrap();
                }
                None => writeln!(s, "unset\t{}", esc(name)).unwrap(),
            }
        }
        for o in &self.outputs { writeln!(s, "out\t{}\t{}\t{}\t{}", o.sha, o.size, o.exec as u8, esc(&o.rel)).unwrap(); }
        if let Some((name, sha)) = &self.depinfo { writeln!(s, "dep\t{sha}\t{}", esc(name)).unwrap(); }
        writeln!(s, "stderr\t{}\nstdout\t{}\nend", self.stderr, self.stdout).unwrap();
        s
    }

    pub fn parse(text: &str) -> Option<Manifest> {
        let mut m = Manifest::default();
        let mut lines = text.lines();
        if lines.next()? != "forge-manifest\t2" { return None; }
        let mut ended = false;
        for line in lines {
            let mut fields = line.split('\t');
            match fields.next()? {
                "crate" => m.crate_name = unesc(fields.next()?),
                "created" => m.created = fields.next()?.parse().ok()?,
                "ms" => m.compile_ms = fields.next()?.parse().ok()?,
                "final-link" => m.final_link = true,
                "in" => {
                    let sha = fields.next()?;
                    m.inputs.push((unesc(fields.next()?), sha.to_string()));
                }
                kind @ ("env" | "env-multiline") => {
                    let (name, value) = (unesc(fields.next()?), unesc(fields.next()?));
                    if kind == "env" && value.contains(['\r', '\n']) { return None; }
                    m.env.push((name, Some(value)));
                }
                "unset" => m.env.push((unesc(fields.next()?), None)),
                "out" => {
                    let (sha, size) = (fields.next()?.to_string(), fields.next()?.parse().ok()?);
                    let exec = match fields.next()? { "0" => false, "1" => true, _ => return None };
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
            if fields.next().is_some() { return None; }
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

/// File bytes paired with their BLAKE3 hex digest (guaranteed in sync).
pub struct HashedBytes {
    bytes: Vec<u8>,
    sha: String,
}

impl HashedBytes {
    pub fn new(bytes: Vec<u8>) -> Self {
        let sha = hash::hex_of(&bytes);
        Self { bytes, sha }
    }
    pub fn bytes(&self) -> &[u8] { &self.bytes }
    pub fn sha(&self) -> &str { &self.sha }
    pub fn len(&self) -> usize { self.bytes.len() }
    pub fn into_bytes(self) -> Vec<u8> { self.bytes }
}

const INFLIGHT_WAIT_MIN_BACKOFF: Duration = Duration::from_millis(2);
const INFLIGHT_WAIT_MAX_BACKOFF: Duration = Duration::from_millis(50);
const INFLIGHT_STOPPED_CHECK_INTERVAL: Duration = Duration::from_millis(250);
const INFLIGHT_STOPPED_GRACE: Duration = Duration::from_millis(500);
const INFLIGHT_MAX_WAIT: Duration = Duration::from_secs(120);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InflightOutcome {
    Shared,
    Unshareable,
    Failed,
}

impl InflightOutcome {
    fn as_str(self) -> &'static str {
        match self {
            Self::Shared => "shared",
            Self::Unshareable => "unshareable",
            Self::Failed => "failed",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitResult {
    Finished(InflightOutcome),
    LeaderCrashed,
    TimedOutOrStopped,
}

fn write_inflight_state(file: &mut fs::File, pid: u32, state: &str) {
    let text = format!("pid={pid}\nstate={state}\n");
    let _ = file.rewind();
    let _ = file.write_all(text.as_bytes());
    let _ = file.set_len(text.len() as u64);
    let _ = file.flush();
}

fn parse_inflight_meta(text: &str) -> (Option<u32>, Option<InflightOutcome>) {
    let (mut pid, mut outcome) = (None, None);
    for line in text.lines() {
        if let Some(v) = line.strip_prefix("pid=") {
            pid = v.trim().parse::<u32>().ok().filter(|&p| p > 0);
        } else if let Some(v) = line.strip_prefix("state=") {
            outcome = match v.trim() {
                "shared" => Some(InflightOutcome::Shared),
                "unshareable" => Some(InflightOutcome::Unshareable),
                "failed" => Some(InflightOutcome::Failed),
                _ => None,
            };
        }
    }
    (pid, outcome)
}

fn read_inflight_meta(file: &mut fs::File) -> (Option<u32>, Option<InflightOutcome>) {
    if file.rewind().is_err() { return (None, None); }
    let mut text = String::new();
    if Read::by_ref(file).take(256).read_to_string(&mut text).is_err() { return (None, None); }
    parse_inflight_meta(&text)
}

/// Exclusive single-flight leader lock (never unlinked on drop to avoid flock unlink races; swept by `gc`).
#[derive(Debug)]
pub struct InflightGuard {
    file: fs::File,
    pid: u32,
}

impl InflightGuard {
    pub fn finish(mut self, outcome: InflightOutcome) {
        write_inflight_state(&mut self.file, self.pid, outcome.as_str());
        drop(self);
    }
}

impl Drop for InflightGuard {
    fn drop(&mut self) { let _ = self.file.unlock(); }
}

#[derive(Debug)]
pub struct InflightWaiter {
    file: fs::File,
}

impl InflightWaiter {
    pub fn wait(self) -> io::Result<WaitResult> {
        self.wait_with_timeouts(INFLIGHT_MAX_WAIT, INFLIGHT_STOPPED_CHECK_INTERVAL, INFLIGHT_STOPPED_GRACE)
    }

    pub(crate) fn wait_with_timeouts(
        mut self,
        max_wait: Duration,
        stopped_check_interval: Duration,
        stopped_grace: Duration,
    ) -> io::Result<WaitResult> {
        let started = Instant::now();
        let (mut last_check, mut stopped_since, mut pause) = (started, None::<Instant>, INFLIGHT_WAIT_MIN_BACKOFF);
        loop {
            match self.file.try_lock_shared() {
                Ok(()) => {
                    let (_, outcome) = read_inflight_meta(&mut self.file);
                    let _ = self.file.unlock();
                    return Ok(outcome.map_or(WaitResult::LeaderCrashed, WaitResult::Finished));
                }
                Err(fs::TryLockError::WouldBlock) => {}
                Err(fs::TryLockError::Error(e)) => return Err(e),
            }
            if started.elapsed() >= max_wait { return Ok(WaitResult::TimedOutOrStopped); }
            if last_check.elapsed() >= stopped_check_interval {
                last_check = Instant::now();
                let (pid, _) = read_inflight_meta(&mut self.file);
                if pid.is_some_and(|p| crate::scheduler::stopped(&[p])) {
                    if stopped_since.get_or_insert_with(Instant::now).elapsed() >= stopped_grace {
                        return Ok(WaitResult::TimedOutOrStopped);
                    }
                } else {
                    stopped_since = None;
                }
            }
            let remaining = max_wait.saturating_sub(started.elapsed());
            if remaining.is_zero() { return Ok(WaitResult::TimedOutOrStopped); }
            std::thread::sleep(pause.min(remaining));
            pause = (pause * 2).min(INFLIGHT_WAIT_MAX_BACKOFF);
        }
    }
}

#[derive(Debug)]
pub enum InflightLock {
    Leader(InflightGuard),
    Waiter(InflightWaiter),
}

pub struct Store {
    root: PathBuf,
    verify_reads: bool,
    saw_invalid_data: AtomicBool,
    note_exdev: bool,
    exdev_logged: AtomicBool,
    #[cfg(windows)]
    store_volume: std::sync::OnceLock<Option<(u32, bool)>>,
    #[cfg(windows)]
    project_volumes: std::sync::Mutex<Vec<(PathBuf, block_clone::Volume)>>,
    #[cfg(windows)]
    project_volume_checked: AtomicBool,
}

pub(super) struct StagedOutput {
    tmp: PathBuf,
    dest: PathBuf,
    method: Method,
    published: bool,
    #[cfg(unix)]
    verified_metadata: Option<fs::Metadata>,
    #[cfg(windows)]
    verified_identity: Option<FileIdentity>,
}

#[cfg(unix)]
fn same_file_version(a: &fs::Metadata, b: &fs::Metadata) -> bool {
    a.dev() == b.dev() && a.ino() == b.ino() && a.len() == b.len()
        && a.mtime() == b.mtime() && a.mtime_nsec() == b.mtime_nsec()
        && a.ctime() == b.ctime() && a.ctime_nsec() == b.ctime_nsec()
}

/// Checks verified read-only hardlink identity, ignoring `st_ctime` (which peer `link`/`unlink` advances).
#[cfg(unix)]
fn same_readonly_hardlink(a: &fs::Metadata, b: &fs::Metadata) -> bool {
    let (a_mode, b_mode) = (a.permissions().mode() & 0o7777, b.permissions().mode() & 0o7777);
    a.dev() == b.dev() && a.ino() == b.ino() && a.len() == b.len()
        && a.uid() == b.uid() && a.gid() == b.gid()
        && a.mtime() == b.mtime() && a.mtime_nsec() == b.mtime_nsec()
        && b.is_file() && a_mode == b_mode && (b_mode == 0o444 || b_mode == 0o555)
}

/// Explicitly unlocks on drop so forked children holding inherited fds do not prolong the lock.
#[derive(Debug)]
pub struct FileLock(fs::File);

impl std::ops::Deref for FileLock {
    type Target = fs::File;
    fn deref(&self) -> &fs::File { &self.0 }
}

impl Drop for FileLock {
    fn drop(&mut self) { let _ = self.0.unlock(); }
}

#[cfg(unix)]
fn try_lock_blob_bounded(file: fs::File, timeout: Duration) -> Option<FileLock> {
    try_lock_bounded(file, timeout).ok().flatten()
}

fn try_lock_bounded(file: fs::File, timeout: Duration) -> io::Result<Option<FileLock>> {
    try_lock_bounded_with(file, timeout, std::thread::sleep)
}

fn try_lock_bounded_with(file: fs::File, timeout: Duration, sleep: impl FnMut(Duration)) -> io::Result<Option<FileLock>> {
    try_lock_bounded_mode(file, true, timeout, sleep)
}

fn try_lock_bounded_mode(file: fs::File, exclusive: bool, timeout: Duration, mut sleep: impl FnMut(Duration)) -> io::Result<Option<FileLock>> {
    let started = Instant::now();
    let mut backoff = Duration::from_millis(1);
    loop {
        let attempt = if exclusive { file.try_lock() } else { file.try_lock_shared() };
        match attempt {
            Ok(()) => return Ok(Some(FileLock(file))),
            Err(fs::TryLockError::WouldBlock) => {}
            Err(fs::TryLockError::Error(e)) => return Err(e),
        }
        let remaining = timeout.saturating_sub(started.elapsed());
        if remaining.is_zero() { return Ok(None); }
        sleep(backoff.min(remaining));
        backoff = (backoff * 2).min(Duration::from_millis(20));
        if started.elapsed() >= timeout { return Ok(None); }
    }
}

impl StagedOutput {
    #[cfg(unix)]
    pub(crate) fn method(&self) -> Method { self.method }

    #[cfg(unix)]
    pub(crate) fn verified_mtime(&self) -> Option<SystemTime> { self.verified_metadata.as_ref()?.modified().ok() }

    #[cfg(unix)]
    pub(crate) fn set_copied_mtime(&mut self, mtime: SystemTime) -> io::Result<()> {
        if self.method != Method::Copy { return Ok(()); }
        let mut opts = fs::File::options();
        opts.write(true);
        std::os::unix::fs::OpenOptionsExt::custom_flags(&mut opts, libc::O_NOFOLLOW);
        let file = opts.open(&self.tmp)?;
        let current = file.metadata()?;
        if !current.is_file() || current.nlink() != 1 || self.verified_metadata.as_ref().is_some_and(|v| !same_file_version(v, &current)) {
            return Err(invalid_data("staged output changed before setting mtime"));
        }
        file.set_times(fs::FileTimes::new().set_modified(mtime))?;
        self.verified_metadata = Some(file.metadata()?);
        Ok(())
    }

    #[cfg(any(unix, test))]
    pub fn publish(self) -> io::Result<(PathBuf, Method)> {
        self.publish_with_metadata().map(|(dest, method, _)| (dest, method))
    }

    pub fn publish_with_metadata(mut self) -> io::Result<(PathBuf, Method, Option<fs::Metadata>)> {
        #[cfg(unix)]
        let md = if let Some(verified) = self.verified_metadata.take() && let Ok(current) = fs::symlink_metadata(&self.tmp) {
            if self.method == Method::Hardlink {
                if !same_readonly_hardlink(&verified, &current) {
                    return Err(invalid_data("staged output changed before publication"));
                }
                same_file_version(&verified, &current).then_some(verified)
            } else {
                if !same_file_version(&verified, &current) {
                    return Err(invalid_data("staged output changed before publication"));
                }
                Some(verified)
            }
        } else {
            None
        };
        #[cfg(windows)]
        if let Some(verified) = self.verified_identity.take() && FileIdentity::from_path(&self.tmp) != Some(verified) {
            return Err(invalid_data("staged output changed before publication"));
        }
        #[cfg(not(unix))]
        let md = None;
        fs::rename(&self.tmp, &self.dest)?;
        self.published = true;
        Ok((std::mem::take(&mut self.dest), self.method, md))
    }

    #[cfg_attr(not(windows), allow(unused_mut))]
    pub(crate) fn publish_with_identity(mut self) -> io::Result<(PathBuf, Method, Option<FileIdentity>)> {
        #[cfg(unix)]
        {
            let (dest, method, md) = self.publish_with_metadata()?;
            Ok((dest, method, md.as_ref().and_then(FileIdentity::from_metadata)))
        }
        #[cfg(windows)]
        {
            let verified = self.verified_identity.take();
            if let Some(v) = verified && FileIdentity::from_path(&self.tmp) != Some(v) {
                return Err(invalid_data("staged output changed before publication"));
            }
            fs::rename(&self.tmp, &self.dest)?;
            self.published = true;
            let dest = std::mem::take(&mut self.dest);
            let identity = verified.and_then(|v| {
                FileIdentity::from_path(&dest).filter(|now| now.same_file(&v) && now.len == v.len && now.mtime == v.mtime && now.mtime_nsec == v.mtime_nsec)
            });
            Ok((dest, self.method, identity))
        }
        #[cfg(not(any(unix, windows)))]
        {
            let (dest, method, _) = self.publish_with_metadata()?;
            Ok((dest, method, None))
        }
    }
}

impl Drop for StagedOutput {
    fn drop(&mut self) {
        if !self.published { let _ = fs::remove_file(&self.tmp); }
    }
}

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StoreSource {
    Env,
    ProjectConfig(PathBuf),
    GlobalConfig,
    Default,
}

impl StoreSource {
    pub fn label(&self) -> String {
        match self {
            StoreSource::Env => "env FORGE_STORE".to_string(),
            StoreSource::ProjectConfig(dir) => format!("project config ({})", dir.display()),
            StoreSource::GlobalConfig => "global config".to_string(),
            StoreSource::Default => "default".to_string(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedStore {
    pub path: PathBuf,
    pub source: StoreSource,
}

/// Persistent configuration stored strictly in `$FORGE_HOME/config.toml` (never repo-local).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StoreConfig {
    pub path: Option<String>,
    pub projects: BTreeMap<String, String>,
    pub max_size: Option<u64>,
    pub incr_max_size: Option<u64>,
    pub s3: Option<crate::s3::S3StoreConfig>,
    pub s3_error: Option<String>,
    pub build_linker: Option<String>,
    pub build_error: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IncrMaxSizeSource {
    Env,
    Config,
    Default,
}

impl IncrMaxSizeSource {
    pub fn label(self) -> &'static str {
        match self {
            Self::Env => "env FORGE_STORE_INCR_MAX_SIZE",
            Self::Config => "config",
            Self::Default => "default",
        }
    }
}

pub fn resolve_incr_max_size_with(home: &Path, env_val: Option<&str>) -> (u64, IncrMaxSizeSource) {
    if let Some(bytes) = env_val.map(str::trim).filter(|s| !s.is_empty()).and_then(parse_size) {
        return (bytes, IncrMaxSizeSource::Env);
    }
    if let Ok(Some((_, cfg))) = load_trusted_config_strict(home) && let Some(bytes) = cfg.incr_max_size {
        return (bytes, IncrMaxSizeSource::Config);
    }
    (DEFAULT_INCR_MAX_BYTES, IncrMaxSizeSource::Default)
}

pub fn resolve_incr_max_size(home: &Path) -> u64 {
    resolve_incr_max_size_with_source(home).0
}

pub fn resolve_incr_max_size_with_source(home: &Path) -> (u64, IncrMaxSizeSource) {
    let env_val = std::env::var("FORGE_STORE_INCR_MAX_SIZE").ok();
    resolve_incr_max_size_with(home, env_val.as_deref())
}

/// `N[K|M|G]` (decimal units, fractions allowed) in bytes.
pub fn parse_size(s: &str) -> Option<u64> {
    let s = s.trim();
    let (num, mult) = match s.chars().last()?.to_ascii_uppercase() {
        'K' => (&s[..s.len() - 1], 1_000),
        'M' => (&s[..s.len() - 1], 1_000_000),
        'G' => (&s[..s.len() - 1], 1_000_000_000),
        _ => (s, 1),
    };
    if let Ok(n) = num.parse::<u64>() { return n.checked_mul(mult); }
    let bytes = num.parse::<f64>().ok()? * mult as f64;
    (!bytes.is_sign_negative() && bytes < u64::MAX as f64).then_some(bytes as u64)
}

pub fn format_size(bytes: u64) -> String {
    match [(1_000_000_000, 'G'), (1_000_000, 'M'), (1_000, 'K')].into_iter().find(|(u, _)| bytes >= *u && bytes.is_multiple_of(*u)) {
        Some((unit, suffix)) => format!("{}{suffix}", bytes / unit),
        None => bytes.to_string(),
    }
}

const MAX_CONFIG_BYTES: u64 = 1 << 20;

pub fn config_path(home: &Path) -> PathBuf { home.join("config.toml") }

fn escape_toml_basic_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\u{0008}' => out.push_str("\\b"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\u{000C}' => out.push_str("\\f"),
            '\r' => out.push_str("\\r"),
            c if (c as u32) < 0x20 || c == '\u{007F}' => { let _ = write!(out, "\\u{:04X}", c as u32); }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn parse_toml_size_item(item: &toml_edit::Item) -> Option<u64> {
    match (item.as_str(), item.as_integer()) {
        (Some(text), _) => parse_size(text),
        (_, Some(n)) => u64::try_from(n).ok(),
        _ => None,
    }
}

impl StoreConfig {
    pub fn parse(text: &str) -> Result<StoreConfig, String> {
        let doc = toml_edit::Document::parse(text).map_err(|e| format!("invalid TOML: {e}"))?;
        let mut cfg = StoreConfig::default();
        if let Some(build_item) = doc.get("build") {
            match build_item.as_table_like() {
                Some(t) => if let Some(l) = t.get("linker") {
                    match l.as_str() {
                        Some(s) if !s.trim().is_empty() => cfg.build_linker = Some(s.trim().to_string()),
                        Some(_) => {}
                        None => cfg.build_error = Some("`build.linker` must be a string".to_string()),
                    }
                },
                None => cfg.build_error = Some("`[build]` must be a table".to_string()),
            }
        }
        let Some(store_item) = doc.get("store") else { return Ok(cfg); };
        let Some(store_table) = store_item.as_table_like() else { return Err("`[store]` must be a table".to_string()); };
        if let Some(item) = store_table.get("path") {
            let Some(path) = item.as_str() else { return Err("`store.path` must be a string".to_string()); };
            if !path.trim().is_empty() { cfg.path = Some(path.to_string()); }
        }
        if let Some(item) = store_table.get("projects") {
            let Some(tbl) = item.as_table_like() else { return Err("`[store.projects]` must be a table".to_string()); };
            for (k, v) in tbl.iter() {
                let Some(val) = v.as_str() else { return Err(format!("`store.projects.{k}` must be a string")); };
                if !k.trim().is_empty() && !val.trim().is_empty() {
                    cfg.projects.insert(k.to_string(), val.to_string());
                }
            }
        }
        if let Some(item) = store_table.get("max_size") {
            match parse_toml_size_item(item) {
                Some(bytes) if bytes > 0 => cfg.max_size = Some(bytes),
                _ => return Err("`store.max_size` must be a size above 0 such as \"8G\", \"500M\" or a number of bytes".to_string()),
            }
        }
        if let Some(item) = store_table.get("incr_max_size") {
            match parse_toml_size_item(item) {
                Some(bytes) => cfg.incr_max_size = Some(bytes),
                None => return Err("`store.incr_max_size` must be a size such as \"384M\", \"1G\", \"0\" or a number of bytes".to_string()),
            }
        }
        if let Some(s3_item) = store_table.get("s3") {
            match s3_item.as_table_like() {
                Some(t) => match crate::s3::S3StoreConfig::parse_table(t) {
                    Ok(s3_cfg) if !s3_cfg.is_empty() => cfg.s3 = Some(s3_cfg),
                    Ok(_) => {}
                    Err(err) => cfg.s3_error = Some(err),
                },
                None => cfg.s3_error = Some("`[store.s3]` must be a table".to_string()),
            }
        }
        Ok(cfg)
    }

    pub fn to_toml(&self) -> String {
        let mut out = String::new();
        if self.path.is_some() || self.max_size.is_some() || self.incr_max_size.is_some() {
            out.push_str("[store]\n");
        }
        if let Some(path) = &self.path { let _ = writeln!(out, "path = {}", escape_toml_basic_string(path)); }
        if let Some(bytes) = self.max_size { let _ = writeln!(out, "max_size = \"{}\"", format_size(bytes)); }
        if let Some(bytes) = self.incr_max_size { let _ = writeln!(out, "incr_max_size = \"{}\"", format_size(bytes)); }
        if !self.projects.is_empty() {
            if !out.is_empty() { out.push('\n'); }
            out.push_str("[store.projects]\n");
            for (dir, path) in &self.projects {
                let _ = writeln!(out, "{} = {}", escape_toml_basic_string(dir), escape_toml_basic_string(path));
            }
        }
        if let Some(s3) = &self.s3 { s3.write_toml(&mut out, escape_toml_basic_string); }
        if let Some(linker) = &self.build_linker {
            if !out.is_empty() { out.push('\n'); }
            let _ = writeln!(out, "[build]\nlinker = {}", escape_toml_basic_string(linker));
        }
        out
    }
}

/// Reads `$FORGE_HOME/config.toml` verifying owner-only parent/file permissions, `O_NOFOLLOW | O_NONBLOCK`, and `nlink == 1`.
pub fn read_trusted_config(path: &Path) -> Result<Option<String>, String> {
    #[cfg(unix)]
    return read_trusted_config_for(path, crate::trust::Writers::current());
    #[cfg(not(unix))]
    read_trusted_config_for(path)
}

fn read_trusted_config_for(path: &Path, #[cfg(unix)] writers: &crate::trust::Writers) -> Result<Option<String>, String> {
    let mut options = fs::File::options();
    options.read(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::custom_flags(&mut options, libc::O_NONBLOCK | libc::O_NOFOLLOW);
    let mut file = match options.open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        #[cfg(unix)]
        Err(e) if e.raw_os_error() == Some(libc::ELOOP) => return Err(format!("ignoring {}: symbolic link is not allowed", path.display())),
        Err(e) => return Err(format!("cannot read {}: {e}", path.display())),
    };
    #[cfg(not(unix))]
    if fs::symlink_metadata(path).is_ok_and(|md| md.file_type().is_symlink()) {
        return Err(format!("ignoring {}: symbolic link is not allowed", path.display()));
    }
    let md = file.metadata().map_err(|e| format!("cannot inspect {}: {e}", path.display()))?;
    if !md.is_file() { return Err(format!("ignoring {}: not a regular file", path.display())); }
    #[cfg(unix)]
    {
        let euid = writers.euid;
        let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
        let dir_md = fs::metadata(parent).map_err(|e| format!("cannot inspect {}: {e}", parent.display()))?;
        if dir_md.uid() != euid {
            return Err(format!("ignoring {}: directory {} is owned by uid {}, expected uid {euid}", path.display(), parent.display(), dir_md.uid()));
        }
        let dir_mode = dir_md.mode() & 0o7777;
        if writers.others_can_write(dir_mode, dir_md.gid()) {
            return Err(format!("ignoring {}: directory {} is group- or world-writable (mode {:04o}; fix with `chmod 700 {}`)", path.display(), parent.display(), dir_mode, parent.display()));
        }
        if md.uid() != euid {
            return Err(format!("ignoring {}: owned by uid {}, expected uid {euid}", path.display(), md.uid()));
        }
        if md.nlink() != 1 {
            return Err(format!("ignoring {}: hard links are not allowed (link count {})", path.display(), md.nlink()));
        }
        let mode = md.mode() & 0o7777;
        if writers.others_can_write(mode, md.gid()) {
            return Err(format!("ignoring {}: group- or world-writable (mode {:04o}; fix with `chmod 600 {}`)", path.display(), mode, path.display()));
        }
        clear_nonblock(&file).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    }
    let mut bytes = Vec::new();
    (&mut file).take(MAX_CONFIG_BYTES + 1).read_to_end(&mut bytes).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    if bytes.len() as u64 > MAX_CONFIG_BYTES {
        return Err(format!("ignoring {}: exceeds {MAX_CONFIG_BYTES} bytes", path.display()));
    }
    String::from_utf8(bytes).map(Some).map_err(|_| format!("ignoring {}: file is not valid UTF-8", path.display()))
}

pub fn load_trusted_config_strict(home: &Path) -> Result<Option<(String, StoreConfig)>, String> {
    let path = config_path(home);
    if !home.is_absolute() {
        return match fs::symlink_metadata(&path) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            _ => Err(format!("ignoring {}: FORGE_HOME ({}) must be an absolute path", path.display(), home.display())),
        };
    }
    let Some(text) = read_trusted_config(&path)? else { return Ok(None); };
    let cfg = StoreConfig::parse(&text).map_err(|e| format!("ignoring {}: {e}", path.display()))?;
    Ok(Some((text, cfg)))
}

fn read_trusted_toml_text(home: &Path) -> Option<String> {
    home.is_absolute().then(|| read_trusted_config(&config_path(home)).ok().flatten()).flatten()
}

pub fn load_trusted_s3_config(home: &Path) -> Result<Option<crate::s3::S3StoreConfig>, String> {
    let Some(text) = read_trusted_toml_text(home) else { return Ok(None); };
    let Ok(doc) = toml_edit::Document::parse(&text) else { return Ok(None); };
    let Some(s3_item) = doc.get("store").and_then(|s| s.as_table_like()).and_then(|t| t.get("s3")) else { return Ok(None); };
    match s3_item.as_table_like() {
        Some(t) => {
            let s3_cfg = crate::s3::S3StoreConfig::parse_table(t)?;
            Ok((!s3_cfg.is_empty()).then_some(s3_cfg))
        }
        None => Err("`[store.s3]` must be a table".to_string()),
    }
}

pub fn load_trusted_build_linker(home: &Path) -> Result<Option<String>, String> {
    let Some(text) = read_trusted_toml_text(home) else { return Ok(None); };
    let Ok(doc) = toml_edit::Document::parse(&text) else { return Ok(None); };
    let Some(build_item) = doc.get("build") else { return Ok(None); };
    let Some(build_table) = build_item.as_table_like() else { return Err("`[build]` must be a table".to_string()); };
    let Some(linker_item) = build_table.get("linker") else { return Ok(None); };
    let Some(linker) = linker_item.as_str() else { return Err("`build.linker` must be a string".to_string()); };
    let trimmed = linker.trim();
    Ok((!trimmed.is_empty()).then(|| trimmed.to_string()))
}

/// Atomically writes `$FORGE_HOME/config.toml` (`0600`), tightening `$FORGE_HOME` to `0700` on Unix.
pub fn save_store_config(home: &Path, cfg: &StoreConfig) -> io::Result<()> {
    create_private_dir_all(home)?;
    #[cfg(unix)]
    {
        // SAFETY: `geteuid` has no preconditions and cannot fail.
        let euid = unsafe { libc::geteuid() };
        let bad_owner = |uid: u32| {
            io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("directory {} is owned by uid {uid}, expected uid {euid} (fix ownership and run `chmod 700 {}`)", home.display(), home.display()),
            )
        };
        let md = fs::symlink_metadata(home)?;
        let dir_md = if md.file_type().is_symlink() {
            if md.uid() != euid { return Err(bad_owner(md.uid())); }
            fs::metadata(home)?
        } else {
            md
        };
        if dir_md.uid() != euid { return Err(bad_owner(dir_md.uid())); }
        let mode = dir_md.mode() & 0o7777;
        if mode & 0o022 != 0 {
            fs::set_permissions(home, fs::Permissions::from_mode(0o700)).map_err(|e| {
                io::Error::new(
                    e.kind(),
                    format!("directory {} is group- or world-writable (mode {:04o}) and could not be tightened to 0700: {e} (fix with `chmod 700 {}`)", home.display(), mode, home.display()),
                )
            })?;
        }
    }
    write_private_file_atomic(&config_path(home), cfg.to_toml().as_bytes())?;
    load_trusted_config_strict(home).map_err(io::Error::other)?;
    Ok(())
}

fn expand_tilde(raw: &str) -> PathBuf {
    if raw == "~" { return std::env::home_dir().unwrap_or_else(|| PathBuf::from(raw)); }
    #[cfg(windows)]
    let rest = raw.strip_prefix("~/").or_else(|| raw.strip_prefix("~\\"));
    #[cfg(not(windows))]
    let rest = raw.strip_prefix("~/");
    if let Some(rest) = rest && let Some(home) = std::env::home_dir() {
        return home.join(rest);
    }
    PathBuf::from(raw)
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !matches!(out.components().next_back(), None | Some(Component::RootDir | Component::Prefix(_) | Component::ParentDir)) {
                    out.pop();
                } else if !out.is_absolute() {
                    out.push(comp);
                }
            }
            other => out.push(other),
        }
    }
    out
}

pub(crate) fn canonicalize_existing_prefix(path: &Path) -> PathBuf {
    if let Ok(canon) = fs::canonicalize(path) { return canon; }
    let (mut tail, mut cur) = (Vec::new(), path);
    loop {
        if let Ok(mut out) = fs::canonicalize(cur) {
            for comp in tail.into_iter().rev() {
                match comp {
                    Component::ParentDir => { out.pop(); }
                    Component::Normal(part) => out.push(part),
                    _ => {}
                }
            }
            return out;
        }
        match cur.components().next_back() {
            Some(comp @ (Component::Normal(_) | Component::CurDir | Component::ParentDir)) => {
                tail.push(comp);
                match cur.parent() {
                    Some(parent) if !parent.as_os_str().is_empty() => cur = parent,
                    _ => break,
                }
            }
            _ => break,
        }
    }
    normalize_lexical(path)
}

pub(crate) fn resolve_cli_path(raw: &str, cwd: &Path) -> PathBuf {
    let expanded = expand_tilde(raw);
    canonicalize_existing_prefix(&if expanded.is_absolute() { expanded } else { cwd.join(expanded) })
}

fn resolve_config_path(raw: &str, home: &Path) -> PathBuf {
    let expanded = expand_tilde(raw);
    normalize_lexical(&if expanded.is_absolute() { expanded } else { home.join(expanded) })
}

pub(crate) fn canonicalize_project_key(raw: &str, home: &Path) -> PathBuf {
    let expanded = expand_tilde(raw);
    canonicalize_existing_prefix(&if expanded.is_absolute() { expanded } else { home.join(expanded) })
}

pub fn resolve_from_config(home: &Path, cwd: &Path, cfg: &StoreConfig) -> ResolvedStore {
    if !cfg.projects.is_empty() {
        let cwd_canon = canonicalize_existing_prefix(cwd);
        let cwd_lex = std::path::absolute(cwd).map_or_else(|_| normalize_lexical(cwd), |p| normalize_lexical(&p));
        let mut best: Option<(usize, usize, PathBuf, &str)> = None;
        for (proj, store_val) in &cfg.projects {
            let key = resolve_config_path(proj, home);
            if cwd_canon.starts_with(&key) || cwd_lex.starts_with(&key) {
                let (comps, len) = (key.components().count(), key.as_os_str().len());
                if best.as_ref().is_none_or(|(bc, bl, _, _)| (comps, len) > (*bc, *bl)) {
                    best = Some((comps, len, key, store_val.as_str()));
                }
            }
        }
        if let Some((_, _, matched_dir, store_val)) = best {
            return ResolvedStore { path: resolve_config_path(store_val, home), source: StoreSource::ProjectConfig(matched_dir) };
        }
    }
    match &cfg.path {
        Some(path) => ResolvedStore { path: resolve_config_path(path, home), source: StoreSource::GlobalConfig },
        None => ResolvedStore { path: home.join("store"), source: StoreSource::Default },
    }
}

/// Precedence: `FORGE_STORE` > longest `[store.projects]` prefix > `[store] path` > `$FORGE_HOME/store`.
pub fn resolve_root_with_env(home: &Path, cwd: &Path, env_store: Option<&OsStr>) -> ResolvedStore {
    if let Some(s) = env_store.filter(|s| !s.is_empty()) {
        return ResolvedStore { path: PathBuf::from(s), source: StoreSource::Env };
    }
    match load_trusted_config_strict(home) {
        Ok(Some((_, cfg))) => resolve_from_config(home, cwd, &cfg),
        Ok(None) => ResolvedStore { path: home.join("store"), source: StoreSource::Default },
        Err(why) => {
            eprintln!("forge: warning: {why}; falling back to default store");
            ResolvedStore { path: home.join("store"), source: StoreSource::Default }
        }
    }
}

#[cfg(unix)]
pub fn different_filesystems(a: &Path, b: &Path) -> bool {
    let dev = |path: &Path| std::path::absolute(path).ok()?.ancestors().find_map(|p| fs::metadata(p).ok().map(|m| m.dev()));
    matches!((dev(a), dev(b)), (Some(da), Some(db)) if da != db)
}

#[cfg(windows)]
pub fn different_filesystems(a: &Path, b: &Path) -> bool {
    matches!((block_clone::path_volume(a), block_clone::path_volume(b)), (Some((va, _)), Some((vb, true))) if va != vb)
}

#[cfg(not(any(unix, windows)))]
pub fn different_filesystems(_a: &Path, _b: &Path) -> bool { false }

pub(crate) fn temp_sibling(path: &Path) -> PathBuf {
    path.with_file_name(format!(".forge-tmp-{}-{}", std::process::id(), TMP_COUNTER.fetch_add(1, Ordering::Relaxed)))
}

fn write_atomic_with(path: &Path, bytes: &[u8], mut create: impl FnMut(&Path) -> io::Result<fs::File>) -> io::Result<()> {
    let (tmp, mut file) = loop {
        let tmp = temp_sibling(path);
        if tmp == path { continue; }
        match create(&tmp) {
            Ok(file) => break (tmp, file),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    };
    let res = file.write_all(bytes);
    drop(file);
    if let Err(e) = res.and_then(|_| fs::rename(&tmp, path)) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

pub(crate) fn write_file_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    write_atomic_with(path, bytes, |tmp| with_parent(tmp, || fs::File::create_new(tmp)))
}

pub(crate) fn write_private_file_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    write_atomic_with(path, bytes, |tmp| with_private_parent(tmp, || create_private_file(tmp)))
}

pub(super) fn with_parent<T>(path: &Path, mut op: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    match op() {
        Err(e) if e.kind() == io::ErrorKind::NotFound && let Some(parent) = path.parent() => {
            fs::create_dir_all(parent)?;
            op()
        }
        result => result,
    }
}

pub(crate) fn with_private_parent<T>(path: &Path, mut op: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    match op() {
        Err(e) if e.kind() == io::ErrorKind::NotFound && let Some(parent) = path.parent() => {
            create_private_dir_all(parent)?;
            op()
        }
        result => result,
    }
}

impl Store {
    pub fn resolve_root(cwd: &Path) -> ResolvedStore {
        resolve_root_with_env(&forge_home(), cwd, std::env::var_os("FORGE_STORE").as_deref())
    }

    pub fn resolve_default() -> ResolvedStore {
        Self::resolve_root(&std::env::current_dir().unwrap_or_default())
    }

    pub fn default_root() -> PathBuf {
        Self::resolve_default().path
    }

    fn store_dir(&self) -> &Path {
        self.root.parent().unwrap_or(&self.root)
    }

    fn sharded(&self, kind: &str, id: &str, name: &str) -> PathBuf {
        let shard = id.get(..2).filter(|_| valid_blob_id(id)).unwrap_or("invalid");
        self.root.join(kind).join(shard).join(name)
    }

    #[cfg(unix)]
    fn clone_into(&self, src: &Path, dst: &Path, _project: &Path) -> io::Result<()> {
        if link_mode() == LinkMode::Copy {
            return Err(io::ErrorKind::Unsupported.into());
        }
        let devs = path_dev(src).zip(dst.parent().and_then(path_dev));
        if let Some((src_dev, dst_dev)) = devs {
            if src_dev != dst_dev {
                return Err(io::Error::from_raw_os_error(libc::EXDEV));
            }
            if reflink_cache::get(src_dev, dst_dev) == Some(false) {
                return Err(io::ErrorKind::Unsupported.into());
            }
        }
        match clone_file(src, dst) {
            Ok(()) => {
                if let Some((sd, dd)) = devs { reflink_cache::set(sd, dd, true); }
                Ok(())
            }
            Err(e) => {
                if let Some((sd, dd)) = devs && sd == dd && reflink_cache::is_unsupported_error(&e) {
                    reflink_cache::set(sd, dd, false);
                }
                Err(e)
            }
        }
    }

    #[cfg(not(any(unix, windows)))]
    fn clone_into(&self, src: &Path, dst: &Path, _project: &Path) -> io::Result<()> {
        clone_file(src, dst)
    }

    #[cfg(windows)]
    fn clone_into(&self, src: &Path, dst: &Path, project: &Path) -> io::Result<()> {
        if link_mode() == LinkMode::Copy {
            return Err(io::ErrorKind::Unsupported.into());
        }
        let dir = project.parent().unwrap_or(project);
        let other_device = || io::Error::from_raw_os_error(block_clone::ERROR_NOT_SAME_DEVICE);
        match *self.store_volume.get_or_init(|| block_clone::path_volume(&self.root)) {
            Some((store, true)) => match self.project_volume(dir) {
                Some((serial, true)) if serial == store => clone_file(src, dst),
                Some((_, true)) => Err(other_device()),
                _ => Err(io::ErrorKind::Unsupported.into()),
            },
            _ if !self.project_volume_checked.swap(true, Ordering::Relaxed)
                && block_clone::path_volume(dir).is_some_and(|(_, shares)| shares) => Err(other_device()),
            _ => Err(io::ErrorKind::Unsupported.into()),
        }
    }

    #[cfg(windows)]
    fn project_volume(&self, dir: &Path) -> Option<(u32, bool)> {
        let mut seen = self.project_volumes.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((_, volume)) = seen.iter().find(|(known, _)| known == dir) {
            return *volume;
        }
        let volume = block_clone::path_volume(dir);
        seen.push((dir.to_path_buf(), volume));
        volume
    }

    fn note_cross_device(&self) {
        if !self.note_exdev || self.exdev_logged.swap(true, Ordering::Relaxed) {
            return;
        }
        let Some(session) = std::env::var_os("__FORGE_SESSION") else { return };
        let path = self.store_dir().to_string_lossy().replace(['\t', '\r', '\n'], " ");
        if let Ok(mut f) = fs::File::options().create(!cfg!(windows)).append(true).open(session) {
            let _ = f.write_all(format!("exdev\t{path}\n").as_bytes());
        }
    }

    #[cfg(unix)]
    pub fn without_exdev_note(mut self) -> Self {
        self.note_exdev = false;
        self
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

    /// Rejects any non-directory (e.g. symlink) component along `self.root..=dir`; missing dirs are allowed.
    fn check_dirs(&self, dir: &Path) -> io::Result<()> {
        let rel = dir.strip_prefix(&self.root).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path outside the store"))?;
        let mut current = self.root.clone();
        for part in std::iter::once(None).chain(rel.components().map(Some)) {
            match part {
                None => {}
                Some(Component::Normal(name)) => current.push(name),
                Some(_) => return Err(io::Error::new(io::ErrorKind::InvalidInput, "path outside the store")),
            }
            match fs::symlink_metadata(&current) {
                Ok(md) if md.is_dir() => {}
                Ok(_) => return Err(invalid_data(format!("{} is not a directory of the store (a symbolic link?)", current.display()))),
                Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    fn check_parent(&self, path: &Path) -> io::Result<()> {
        self.check_dirs(path.parent().unwrap_or(&self.root))
    }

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

    pub fn new(root: &Path) -> Store {
        Store {
            root: root.join(STORE_VERSION),
            verify_reads: verify_on_read(),
            saw_invalid_data: AtomicBool::new(false),
            note_exdev: true,
            exdev_logged: AtomicBool::new(false),
            #[cfg(windows)]
            store_volume: std::sync::OnceLock::new(),
            #[cfg(windows)]
            project_volumes: std::sync::Mutex::new(Vec::new()),
            #[cfg(windows)]
            project_volume_checked: AtomicBool::new(false),
        }
    }

    pub fn prefers_buffered_ingest(&self, out_dir: &Path) -> bool {
        if link_mode() == LinkMode::Copy || different_filesystems(&self.root, out_dir) {
            return true;
        }
        #[cfg(unix)]
        if let Some((sd, td)) = path_dev(&self.root).zip(path_dev(out_dir))
            && reflink_cache::get(sd, td) == Some(false)
        {
            return true;
        }
        !cfg!(target_os = "macos")
    }

    pub fn lto_dir(&self) -> PathBuf {
        self.root.join("lto")
    }

    /// Non-blocking shared `gc.lock` for unit writers; returns `None` if `gc` holds it exclusively.
    pub fn write_lock(&self) -> io::Result<Option<FileLock>> {
        self.lock(false, false)
    }

    fn lock(&self, exclusive: bool, wait: bool) -> io::Result<Option<FileLock>> {
        self.lock_control("gc.lock", exclusive, wait)
    }

    /// Guards `v2/incr/` and `v2/incr-packs/`. Lock order invariant: always acquire `gc.lock` before `incr.lock`.
    fn incr_lock(&self, exclusive: bool, wait: bool) -> io::Result<Option<FileLock>> {
        self.lock_control("incr.lock", exclusive, wait)
    }

    fn lock_control(&self, name: &str, exclusive: bool, wait: bool) -> io::Result<Option<FileLock>> {
        let file = self.open_control_file(name)?;
        let locked = match (exclusive, wait) {
            (true, true) => file.lock(),
            (false, true) => file.lock_shared(),
            (true, false) => match file.try_lock() {
                Err(fs::TryLockError::WouldBlock) => return Ok(None),
                result => result.map_err(io::Error::from),
            },
            (false, false) => match file.try_lock_shared() {
                Err(fs::TryLockError::WouldBlock) => return Ok(None),
                result => result.map_err(io::Error::from),
            },
        };
        locked.map(|()| Some(FileLock(file)))
    }

    fn try_incr_lock_shared_bounded(&self, timeout: Duration) -> io::Result<Option<FileLock>> {
        try_lock_bounded_mode(self.open_control_file("incr.lock")?, false, timeout, std::thread::sleep)
    }

    fn open_control_file(&self, name: &str) -> io::Result<fs::File> {
        self.open_private_file(&self.root.join(name), Create::IfMissing, &format!("the store's {name}"))
    }

    pub fn inflight_lock_path(&self, k1: &str) -> PathBuf {
        self.sharded("inflight", k1, &format!("{k1}.lock"))
    }

    fn open_private_file(&self, path: &Path, create: Create, what: &str) -> io::Result<fs::File> {
        self.open_private_file_with(path, create, false, what)
    }

    fn open_private_file_with(&self, path: &Path, create: Create, append: bool, what: &str) -> io::Result<fs::File> {
        let mut options = fs::File::options();
        options.read(true).write(true).append(append);
        match create {
            Create::No => {}
            Create::IfMissing => { options.create(true); }
            Create::New => { options.create_new(true); }
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600).custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            options.custom_flags(0x0020_0000); // FILE_FLAG_OPEN_REPARSE_POINT
        }
        let file = if create != Create::No {
            self.with_store_parent(path, || options.open(path))
        } else {
            self.check_parent(path)?;
            options.open(path)
        };
        #[cfg(unix)]
        let file = file.map_err(|e| if e.raw_os_error() == Some(libc::ELOOP) { invalid_data(format!("{what} is a symbolic link")) } else { e });
        let file = file?;
        let md = file.metadata()?;
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            if (md.file_attributes() & 0x0400) != 0 {
                return Err(invalid_data(format!("{what} is a reparse point")));
            }
        }
        if !md.is_file() {
            return Err(invalid_data(format!("{what} is not a regular file")));
        }
        Ok(file)
    }

    /// Cross-worktree single-flight lock for `k1` (acquire before scheduler slots).
    pub fn try_inflight_lock(&self, k1: &str) -> io::Result<InflightLock> {
        if !valid_blob_id(k1) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "bad store key"));
        }
        let path = self.inflight_lock_path(k1);
        for _ in 0..3 {
            let mut file = self.open_private_file(&path, Create::IfMissing, "in-flight lock")?;
            match file.try_lock() {
                Ok(()) => {
                    #[cfg(unix)]
                    let still_linked = {
                        let fd_md = file.metadata()?;
                        fs::symlink_metadata(&path).is_ok_and(|p_md| p_md.dev() == fd_md.dev() && p_md.ino() == fd_md.ino())
                    };
                    #[cfg(not(unix))]
                    let still_linked = true;
                    if !still_linked {
                        let _ = file.unlock();
                        continue;
                    }
                    let pid = std::process::id();
                    write_inflight_state(&mut file, pid, "running");
                    return Ok(InflightLock::Leader(InflightGuard { file, pid }));
                }
                Err(fs::TryLockError::WouldBlock) => return Ok(InflightLock::Waiter(InflightWaiter { file })),
                Err(fs::TryLockError::Error(e)) => return Err(e),
            }
        }
        Err(io::Error::new(io::ErrorKind::WouldBlock, "in-flight lock file rotated concurrently"))
    }

    fn sweep_inflight(&self) {
        let inflight = self.root.join("inflight");
        if self.check_dirs(&inflight).is_err() || fs::symlink_metadata(&inflight).is_err() {
            return;
        }
        for shard in root_entries(&inflight).into_iter().filter(is_directory) {
            let shard_path = shard.path();
            if self.check_dirs(&shard_path).is_err() { continue; }
            for entry in read_dir_entries(&shard_path) {
                let path = entry.path();
                if !entry.file_type().is_ok_and(|t| t.is_file()) { continue; }
                let Ok(file) = self.open_private_file(&path, Create::No, "in-flight lock") else { continue };
                if file.try_lock().is_ok() {
                    #[cfg(unix)]
                    {
                        let _ = fs::remove_file(&path);
                        let _ = file.unlock();
                    }
                    #[cfg(not(unix))]
                    {
                        let _ = file.unlock();
                        drop(file);
                        let _ = fs::remove_file(&path);
                    }
                }
            }
            let _ = fs::remove_dir(&shard_path);
        }
        let _ = fs::remove_dir(&inflight);
    }

    pub fn unit_report_path(&self, id: &str) -> io::Result<PathBuf> {
        let path = self.root.join("tmp").join(format!("unit-{id}.report"));
        self.check_parent(&path)?;
        create_private_dir_all(path.parent().unwrap_or(&self.root))?;
        self.check_parent(&path)?;
        Ok(path)
    }

    fn tmp_path(&self) -> PathBuf {
        self.root.join("tmp").join(format!("{}-{}", std::process::id(), TMP_COUNTER.fetch_add(1, Ordering::Relaxed)))
    }

    pub fn check_writable(&self) -> io::Result<()> {
        loop {
            let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
            let probe = self.root.join("tmp").join(format!("probe-{}-{nanos}-{}", std::process::id(), TMP_COUNTER.fetch_add(1, Ordering::Relaxed)));
            self.check_parent(&probe)?;
            match create_private_file(&probe) {
                Ok(mut file) => {
                    let written = file.write_all(b"forge");
                    drop(file);
                    let removed = fs::remove_file(&probe).or_else(|e| if e.kind() == io::ErrorKind::NotFound { Ok(()) } else { Err(e) });
                    return written.and(removed);
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(e),
            }
        }
    }

    pub fn blob_path(&self, sha: &str) -> PathBuf { self.sharded("blobs", sha, sha) }

    pub fn compressed_blob_path(&self, sha: &str) -> PathBuf {
        self.sharded("blobs", sha, &format!("{sha}{COMPRESSED_BLOB_SUFFIX}"))
    }

    pub fn incr_pack_path(&self, sha: &str) -> PathBuf {
        self.sharded("incr-packs", sha, &format!("{sha}{COMPRESSED_BLOB_SUFFIX}"))
    }

    pub fn quarantine_dir(&self) -> PathBuf { self.root.join("quarantine") }

    pub fn quarantine(&self, path: &Path) -> io::Result<PathBuf> {
        self.check_parent(path)?;
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        loop {
            let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
            let dest = self.quarantine_dir().join(format!("{name}.{nanos}-{}-{}", std::process::id(), TMP_COUNTER.fetch_add(1, Ordering::Relaxed)));
            self.check_parent(&dest)?;
            if fs::symlink_metadata(&dest).is_ok() { continue; }
            return self.with_store_parent(&dest, || fs::rename(path, &dest)).map(|()| dest);
        }
    }

    fn on_read_failure(&self, sha: &str, error: &io::Error) {
        if error.kind() != io::ErrorKind::InvalidData { return; }
        self.saw_invalid_data.store(true, Ordering::Relaxed);
        if !self.verify_reads || !valid_blob_id(sha) { return; }
        let blob = self.blob_path(sha);
        if self.check_parent(&blob).is_err() { return; }
        match verified_bytes(&blob, sha) {
            Err(e) if e.kind() == io::ErrorKind::InvalidData => {
                if let Ok(dest) = self.quarantine(&blob) {
                    eprintln!("forge: store: blob {sha} failed verification; quarantined at {}", dest.display());
                }
                return;
            }
            Ok(_) => return,
            Err(_) => {}
        }
        let zst = self.compressed_blob_path(sha);
        if verify_compressed_blob(&zst, sha, None, &mut Vec::new()).is_err_and(|e| e.kind() == io::ErrorKind::InvalidData)
            && let Ok(dest) = self.quarantine(&zst)
        {
            eprintln!("forge: store: blob {sha}{COMPRESSED_BLOB_SUFFIX} failed verification; quarantined at {}", dest.display());
        }
    }

    pub fn ingest_file_with_policy(&self, file: &Path, sha: &str, policy: IngestPolicy, expected_md: Option<&fs::Metadata>) -> io::Result<Method> {
        self.ingest_file_inner(file, sha, None, policy, expected_md)
    }

    pub fn ingest_hashed_file_with_policy(&self, file: &Path, data: &HashedBytes, policy: IngestPolicy, expected_md: Option<&fs::Metadata>) -> io::Result<Method> {
        self.ingest_file_inner(file, data.sha(), Some(data.bytes()), policy, expected_md)
    }

    fn ingest_file_inner(
        &self,
        file: &Path,
        sha: &str,
        verified_data: Option<&[u8]>,
        policy: IngestPolicy,
        expected_md: Option<&fs::Metadata>,
    ) -> io::Result<Method> {
        if !valid_blob_id(sha) { return Err(io::Error::other("bad blob name")); }
        let blob = self.blob_path(sha);
        self.check_parent(&blob)?;
        let expected_len = verified_data.map(|d| d.len() as u64);
        if let Ok(method) = self.share_existing(file, &blob, sha, expected_len, policy, expected_md) {
            return Ok(method);
        }
        let tmp = self.tmp_path();
        let result = (|| {
            let mode = link_mode();
            let try_clone = if cfg!(unix) { mode == LinkMode::Auto } else { mode != LinkMode::Copy };
            let mut cloned = false;
            if try_clone && fs::symlink_metadata(file).is_ok_and(|md| md.is_file()) {
                match self.with_store_parent(&tmp, || self.clone_into(file, &tmp, file)) {
                    Ok(()) => cloned = true,
                    Err(e) if is_exdev(&e) => self.note_cross_device(),
                    Err(_) => {}
                }
            }
            if !cloned {
                #[cfg(unix)]
                if let Some(method) = self.try_relink_new_output(file, &blob, &tmp, sha, expected_len, policy, expected_md) {
                    return Ok(method);
                }
            }
            let (method, needs_verify) = if cloned {
                (Method::Clone, true)
            } else {
                match verified_data {
                    Some(data) => self.with_store_parent(&tmp, || {
                        let mut out = create_private_file(&tmp)?;
                        if let Err(e) = out.write_all(data) {
                            drop(out);
                            let _ = fs::remove_file(&tmp);
                            return Err(e);
                        }
                        Ok((Method::Copy, false))
                    })?,
                    None => {
                        self.with_store_parent(&tmp, || copy_new(file, &tmp))?;
                        (Method::Copy, true)
                    }
                }
            };
            if needs_verify { verified_bytes(&tmp, sha)?; }
            if let Err(e) = self.with_store_parent(&blob, || fs::hard_link(&tmp, &blob)) {
                if e.kind() == io::ErrorKind::AlreadyExists
                    && let Ok(existing) = self.share_existing(file, &blob, sha, expected_len, policy, expected_md)
                {
                    return Ok(existing);
                }
                fs::rename(&tmp, &blob)?;
            }
            Ok(method)
        })();
        let _ = fs::remove_file(&tmp);
        if result.is_ok() {
            let _ = fs::remove_file(self.compressed_blob_path(sha));
        }
        result
    }

    fn share_existing(
        &self,
        file: &Path,
        blob: &Path,
        sha: &str,
        expected_len: Option<u64>,
        policy: IngestPolicy,
        expected_md: Option<&fs::Metadata>,
    ) -> io::Result<Method> {
        self.check_parent(blob)?;
        let src = fs::symlink_metadata(blob)?;
        if !src.is_file() { return Err(invalid_data("not a regular store file")); }
        let expected_len = expected_len.or_else(|| fs::metadata(file).ok().filter(|md| md.is_file()).map(|md| md.len()));
        if expected_len.is_some_and(|len| src.len() != len) {
            return Err(invalid_data("store file truncated or incorrect size"));
        }
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        if link_mode() == LinkMode::Auto {
            match self.reclone_output(file, blob, sha, &src) {
                Ok(()) => return Ok(Method::Clone),
                Err(e) if e.kind() == io::ErrorKind::InvalidData => {
                    self.saw_invalid_data.store(true, Ordering::Relaxed);
                    return Err(e);
                }
                Err(_) => {}
            }
        }
        #[cfg(unix)]
        match self.relink_output(file, blob, sha, &src, policy, expected_md) {
            Ok(true) => return Ok(Method::Hardlink),
            Ok(false) => {}
            Err(e) if e.kind() == io::ErrorKind::InvalidData => {
                self.saw_invalid_data.store(true, Ordering::Relaxed);
                return Err(e);
            }
            Err(_) => {}
        }
        #[cfg(not(unix))]
        let _ = (file, policy, expected_md);
        if self.verify_reads || self.saw_invalid_data.load(Ordering::Relaxed) {
            read_verified_file(blob, sha, src.len(), &mut Vec::new())?;
        } else if open_regular(blob)?.metadata()?.len() != src.len() {
            return Err(invalid_data("store file truncated or incorrect size"));
        }
        Ok(Method::Copy)
    }

    #[cfg(unix)]
    fn ingest_hardlink_spec(file: &Path, mode: LinkMode, policy: IngestPolicy) -> Option<(u32, bool)> {
        if mode == LinkMode::Copy || running_as_root() { return None; }
        match policy {
            IngestPolicy::NoHardlink => None,
            IngestPolicy::AllowSharedHardlink | IngestPolicy::ExclusiveHardlinkOnly => hardlink_eligible_path(file).then_some((0o444, false)),
            IngestPolicy::AllowSharedExecHardlink(_) => (mode == LinkMode::Hardlink && hardlink_exec_eligible_path(file)).then_some((0o555, true)),
        }
    }

    #[cfg(unix)]
    #[allow(clippy::too_many_arguments)]
    fn hardlink_verified_blob(
        blob: &Path,
        dest: &Path,
        create_parent: bool,
        sha: &str,
        expected_len: u64,
        expected_dev: u64,
        desired_mode: u32,
        allow_shared: bool,
        refresh_exclusive_mtime: bool,
        min_mtime: Option<SystemTime>,
        bytes: &mut Vec<u8>,
    ) -> io::Result<Option<(PathBuf, fs::Metadata)>> {
        let blob_file = match open_regular(blob) {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
        let Some(blob_file) = try_lock_blob_bounded(blob_file, Duration::from_secs(2)) else { return Ok(None) };
        let bmd = blob_file.metadata()?;
        if !bmd.is_file() || bmd.len() != expected_len {
            return Err(invalid_data("store file truncated or incorrect size"));
        }
        if bmd.dev() != expected_dev || bmd.nlink() == 0 { return Ok(None); }
        let Ok(path_md) = fs::symlink_metadata(blob) else { return Ok(None) };
        if path_md.dev() != bmd.dev() || path_md.ino() != bmd.ino() { return Ok(None); }
        let cur_mode = bmd.permissions().mode() & 0o7777;
        if min_mtime.is_some_and(|min| (!refresh_exclusive_mtime || bmd.nlink() > 1) && bmd.modified().ok().is_none_or(|bm| bm < min)) {
            return Ok(None);
        }
        if bmd.nlink() > 1 {
            if !allow_shared || cur_mode != desired_mode { return Ok(None); }
        } else {
            if (cur_mode & 0o7000) != 0
                || (refresh_exclusive_mtime && touch_file_now(&blob_file).is_err())
                || (cur_mode != desired_mode && blob_file.set_permissions(fs::Permissions::from_mode(desired_mode)).is_err())
            {
                return Ok(None);
            }
        }
        let tmp = loop {
            let candidate = temp_sibling(dest);
            if candidate == dest { continue; }
            let res = if create_parent { with_parent(&candidate, || fs::hard_link(blob, &candidate)) } else { fs::hard_link(blob, &candidate) };
            match res {
                Ok(()) => break candidate,
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(_) => return Ok(None),
            }
        };
        drop(blob_file);

        let verify = (|| -> io::Result<Option<fs::Metadata>> {
            let mut file = open_regular(&tmp)?;
            let before = file.metadata()?;
            if before.dev() != bmd.dev() || before.ino() != bmd.ino() || before.len() != expected_len || (before.permissions().mode() & 0o7777) != desired_mode {
                return Ok(None);
            }
            verify_file_stream(&mut file, sha, expected_len, bytes)?;
            let after = file.metadata()?;
            if !same_readonly_hardlink(&before, &after) {
                return Err(invalid_data("staged output changed during verification"));
            }
            Ok(Some(before))
        })();
        match verify {
            Ok(Some(meta)) => Ok(Some((tmp, meta))),
            Ok(None) => { let _ = fs::remove_file(&tmp); Ok(None) }
            Err(e) => { let _ = fs::remove_file(&tmp); Err(e) }
        }
    }

    #[cfg(unix)]
    #[allow(clippy::too_many_arguments)]
    fn try_relink_new_output(
        &self,
        file: &Path,
        blob: &Path,
        tmp: &Path,
        sha: &str,
        expected_len: Option<u64>,
        policy: IngestPolicy,
        expected_md: Option<&fs::Metadata>,
    ) -> Option<Method> {
        let mode = link_mode();
        let (desired_mode, want_exec) = Self::ingest_hardlink_spec(file, mode, policy)?;
        let mut f = open_regular(file).ok()?;
        let md = f.metadata().ok()?;
        let src_mode = md.permissions().mode() & 0o7777;
        if !md.is_file() || md.len() == 0 || expected_len.is_some_and(|len| md.len() != len) || md.nlink() != 1
            || ((src_mode & 0o111) != 0) != want_exec || (src_mode & 0o7000) != 0 || !no_file_flags(&md)
            || expected_md.is_some_and(|exp| !same_file_version(&md, exp))
        {
            return None;
        }
        let path_md = fs::symlink_metadata(file).ok()?;
        let store_dev = path_dev(&self.root)?;
        if !path_md.is_file() || !same_file_version(&md, &path_md) || md.dev() != store_dev
            || (mode == LinkMode::Auto && reflink_cache::get(md.dev(), store_dev) != Some(false))
        {
            return None;
        }
        let orig_mode = src_mode & 0o777;
        if orig_mode != desired_mode && f.set_permissions(fs::Permissions::from_mode(desired_mode)).is_err() {
            return None;
        }
        let restore_perms = |f: &fs::File| {
            if orig_mode != desired_mode { let _ = f.set_permissions(fs::Permissions::from_mode(orig_mode)); }
        };
        let same_inode = |a: &fs::Metadata| {
            a.is_file() && a.dev() == md.dev() && a.ino() == md.ino() && a.len() == md.len()
                && a.mtime() == md.mtime() && a.mtime_nsec() == md.mtime_nsec()
                && (a.permissions().mode() & 0o7777) == desired_mode
        };
        let verified = f.metadata().ok().filter(|m| same_inode(m) && m.nlink() == 1).and_then(|after_chmod| {
            verify_file_stream(&mut f, sha, md.len(), &mut Vec::new()).ok()?;
            same_readonly_hardlink(&after_chmod, &f.metadata().ok()?).then_some(())
        });
        if verified.is_none() || self.with_store_parent(tmp, || fs::hard_link(file, tmp)).is_err()
            || !fs::symlink_metadata(tmp).is_ok_and(|tmd| same_inode(&tmd))
        {
            let _ = fs::remove_file(tmp);
            restore_perms(&f);
            return None;
        }
        match self.with_store_parent(blob, || fs::hard_link(tmp, blob)) {
            Ok(()) => { let _ = fs::remove_file(tmp); Some(Method::Hardlink) }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                let _ = fs::remove_file(tmp);
                restore_perms(&f);
                let refreshed = f.metadata().ok();
                drop(f);
                self.share_existing(file, blob, sha, expected_len, policy, refreshed.as_ref()).ok()
            }
            Err(_) => { let _ = fs::remove_file(tmp); restore_perms(&f); None }
        }
    }

    #[cfg(unix)]
    fn relink_output(&self, file: &Path, blob: &Path, sha: &str, src: &fs::Metadata, policy: IngestPolicy, expected_md: Option<&fs::Metadata>) -> io::Result<bool> {
        let mode = link_mode();
        let Some((desired_mode, want_exec)) = Self::ingest_hardlink_spec(file, mode, policy) else { return Ok(false) };
        if src.len() == 0 { return Ok(false); }
        let Ok(md) = fs::symlink_metadata(file) else { return Ok(false) };
        let src_mode = md.permissions().mode() & 0o7777;
        if !md.is_file() || md.len() != src.len() || md.dev() != src.dev() || md.uid() != src.uid() || md.gid() != src.gid()
            || ((src_mode & 0o111) != 0) != want_exec || (src_mode & 0o7000) != 0 || !no_file_flags(&md) || !no_file_flags(src)
            || (mode == LinkMode::Auto && reflink_cache::get(src.dev(), md.dev()) != Some(false))
            || expected_md.is_some_and(|exp| !same_file_version(&md, exp))
        {
            return Ok(false);
        }
        if md.ino() == src.ino() {
            if (src.permissions().mode() & 0o7777) != desired_mode { return Ok(false); }
            if self.verify_reads || self.saw_invalid_data.load(Ordering::Relaxed) {
                verify_file_stream(&mut open_regular(blob)?, sha, src.len(), &mut Vec::new())?;
            }
            return Ok(true);
        }
        if md.nlink() != 1 { return Ok(false); }
        let min_mtime = match policy {
            IngestPolicy::AllowSharedHardlink => None,
            IngestPolicy::AllowSharedExecHardlink(m) => Some(m),
            IngestPolicy::ExclusiveHardlinkOnly => Some(md.modified().map_err(|_| io::Error::other("mtime"))?),
            IngestPolicy::NoHardlink => return Ok(false),
        };
        let Some((tmp, _)) = Self::hardlink_verified_blob(blob, file, false, sha, md.len(), md.dev(), desired_mode, true, false, min_mtime, &mut Vec::new())? else {
            return Ok(false);
        };
        let replaced = fs::symlink_metadata(file).ok()
            .filter(|cur| same_file_version(&md, cur) && cur.nlink() == md.nlink())
            .is_some_and(|_| fs::rename(&tmp, file).is_ok());
        if !replaced { let _ = fs::remove_file(&tmp); }
        Ok(replaced)
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    fn reclone_output(&self, file: &Path, blob: &Path, sha: &str, src: &fs::Metadata) -> io::Result<()> {
        if link_mode() == LinkMode::Copy { return Err(io::ErrorKind::Unsupported.into()); }
        let md = fs::symlink_metadata(file)?;
        if !md.is_file() || md.len() != src.len() || md.dev() != src.dev() || md.nlink() != 1
            || md.uid() != src.uid() || md.gid() != src.gid() || !no_file_flags(&md) || !no_file_flags(src)
            || !can_replace_clone(file) || !can_replace_clone(blob)
        {
            return Err(io::Error::other("file cannot be safely replaced with a clone"));
        }
        if reflink_cache::get(src.dev(), md.dev()) == Some(false) { return Err(io::ErrorKind::Unsupported.into()); }
        let tmp = self.tmp_path();
        self.with_store_parent(&tmp, || self.clone_into(blob, &tmp, file))?;
        let result = (|| {
            let clone = read_verified(&tmp, sha, Some(md.len()), &mut Vec::new())?;
            let cloned = clone.metadata()?;
            if cloned.uid() != md.uid() || cloned.gid() != md.gid() || !no_file_flags(&cloned) || !can_replace_clone(&tmp) {
                return Err(io::Error::other("clone metadata differs"));
            }
            clone.set_permissions(md.permissions())?;
            clone.set_times(fs::FileTimes::new().set_accessed(md.accessed()?).set_modified(md.modified()?))?;
            let current = fs::symlink_metadata(file)?;
            if (current.ino(), current.ctime(), current.ctime_nsec(), current.nlink()) != (md.ino(), md.ctime(), md.ctime_nsec(), md.nlink()) {
                return Err(io::Error::other("compiler output changed"));
            }
            fs::rename(&tmp, file)
        })();
        if result.is_err() { let _ = fs::remove_file(&tmp); }
        result
    }

    pub fn ingest_bytes(&self, data: &[u8]) -> io::Result<String> {
        let sha = hash::hex_of(data);
        self.ingest_bytes_at(&sha, data)?;
        Ok(sha)
    }

    pub fn create_staged_blob(&self) -> io::Result<(PathBuf, fs::File)> {
        let tmp = self.tmp_path();
        let file = self.with_store_parent(&tmp, || create_private_file(&tmp))?;
        Ok((tmp, file))
    }

    pub fn publish_staged_blob(&self, sha: &str, staged_path: &Path) -> io::Result<()> {
        if !valid_blob_id(sha) {
            let _ = fs::remove_file(staged_path);
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "bad blob name"));
        }
        let blob = self.blob_path(sha);
        if let Err(e) = self.check_parent(&blob) {
            let _ = fs::remove_file(staged_path);
            return Err(e);
        }
        let result = self.with_store_parent(&blob, || fs::rename(staged_path, &blob));
        if result.is_err() {
            let _ = fs::remove_file(staged_path);
        } else {
            let _ = fs::remove_file(self.compressed_blob_path(sha));
        }
        result
    }

    fn ingest_bytes_at(&self, sha: &str, data: &[u8]) -> io::Result<()> {
        let blob = self.blob_path(sha);
        self.check_parent(&blob)?;
        let present = fs::symlink_metadata(&blob).is_ok_and(|md| md.is_file() && md.len() == data.len() as u64)
            && open_regular(&blob).and_then(|mut f| {
                let mut existing = Vec::with_capacity(data.len());
                f.read_to_end(&mut existing).map(|_| existing)
            }).is_ok_and(|existing| existing == data);
        if !present {
            self.write_file(&blob, data)?;
            let _ = fs::remove_file(self.compressed_blob_path(sha));
        }
        Ok(())
    }

    pub fn has_blob(&self, sha: &str, expected_size: Option<u64>) -> bool {
        if !valid_blob_id(sha) { return false; }
        let blob = self.blob_path(sha);
        if self.check_parent(&blob).is_err() { return false; }
        let zst = self.compressed_blob_path(sha);
        let verify = self.verify_reads || self.saw_invalid_data.load(Ordering::Relaxed);
        retry_raw_or_compressed(
            || {
                let md = fs::symlink_metadata(&blob)?;
                if !md.is_file() || expected_size.is_some_and(|sz| md.len() != sz) { return Err(invalid_data("blob metadata mismatch")); }
                if verify { verified_bytes(&blob, sha)?; }
                Ok(())
            },
            || {
                let md = fs::symlink_metadata(&zst)?;
                if !md.is_file() || md.len() == 0 { return Err(invalid_data("compressed blob metadata mismatch")); }
                if verify { verify_compressed_blob(&zst, sha, expected_size, &mut Vec::new())?; }
                Ok(())
            },
            cfg!(windows),
        ).is_ok()
    }

    pub fn blob_size(&self, sha: &str) -> Option<u64> {
        if !valid_blob_id(sha) { return None; }
        let blob = self.blob_path(sha);
        if self.check_parent(&blob).is_err() { return None; }
        let zst = self.compressed_blob_path(sha);
        retry_raw_or_compressed(
            || {
                let md = fs::symlink_metadata(&blob)?;
                if md.is_file() { Ok(md.len()) } else { Err(invalid_data("not a regular store file")) }
            },
            || compressed_blob_size(&zst, sha),
            cfg!(windows),
        ).ok()
    }

    pub fn ingest_replay(&self, bytes: &[u8]) -> io::Result<String> {
        if bytes.len() <= MAX_INLINE {
            let packed = lz4_flex::block::compress_prepend_size(bytes);
            if packed.len() <= MAX_INLINE_HEX / 2 {
                return Ok(format!("lz4:{}:{}", hash::hex_of(bytes), hash::hex(&packed)));
            }
        }
        self.ingest_bytes(bytes)
    }

    pub fn read_replay(&self, reference: &str) -> io::Result<Vec<u8>> {
        match inline_parts(reference) {
            Some((sha, hex)) => decode_inline(sha, hex),
            None => self.read_blob(reference),
        }
    }

    pub fn read_blob(&self, sha: &str) -> io::Result<Vec<u8>> {
        if !valid_blob_id(sha) { return Err(io::Error::other("bad blob name")); }
        let blob = self.blob_path(sha);
        self.check_parent(&blob)?;
        let zst = self.compressed_blob_path(sha);
        retry_raw_or_compressed(|| verified_bytes(&blob, sha), || read_verified_compressed_bytes(&zst, sha, None), cfg!(windows))
            .inspect_err(|e| if e.kind() != io::ErrorKind::NotFound { self.on_read_failure(sha, e); })
    }

    /// Returns verified `.zst` frame bytes when `sha` is stored only compressed, so S3 uploads skip re-compression.
    pub fn read_verified_compressed_blob(&self, sha: &str, max_decompressed: usize, max_compressed: u64) -> io::Result<Option<Vec<u8>>> {
        if !valid_blob_id(sha) { return Err(io::Error::other("bad blob name")); }
        let raw = self.blob_path(sha);
        self.check_parent(&raw)?;
        if if cfg!(windows) { raw_blob_live(&raw, None) } else { fs::symlink_metadata(&raw).is_ok() } {
            return Ok(None);
        }
        let zst = self.compressed_blob_path(sha);
        let file = match open_regular(&zst) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) if is_missing_or_win_delete_pending(&e) && raw_blob_live(&raw, None) => return Ok(None),
            Err(e) => { self.on_read_failure(sha, &e); return Err(e); }
        };
        let len = file.metadata()?.len();
        if len == 0 || len > max_compressed {
            let err = invalid_data(if len == 0 { "empty compressed blob" } else { "compressed blob exceeds cap" });
            self.on_read_failure(sha, &err);
            return Err(err);
        }
        let mut compressed = Vec::new();
        compressed.try_reserve_exact(usize::try_from(len).map_err(io::Error::other)?).map_err(io::Error::other)?;
        file.take(max_compressed.saturating_add(1)).read_to_end(&mut compressed)?;
        if compressed.len() as u64 > max_compressed {
            let err = invalid_data("compressed blob exceeds cap");
            self.on_read_failure(sha, &err);
            return Err(err);
        }
        decompress_and_verify(io::Cursor::new(&compressed), sha, None, max_decompressed as u64, &mut Vec::new(), |_| Ok(()))
            .inspect_err(|e| self.on_read_failure(sha, e))?;
        Ok(Some(compressed))
    }

    /// Promotes a cold `<sha>.zst` blob back to raw `<sha>` under shared `gc.lock` so future hits resume hardlink/reflink sharing.
    fn promote_compressed_blob(&self, sha: &str, expected_size: Option<u64>) -> io::Result<PromoteResult> {
        if !valid_blob_id(sha) { return Err(io::Error::other("bad blob name")); }
        let (raw, zst) = (self.blob_path(sha), self.compressed_blob_path(sha));
        self.check_parent(&zst)?;
        let (mut saw_zst, mut last_err) = (false, None);
        for attempt in 0..BLOB_TRANSITION_ATTEMPTS {
            match fs::symlink_metadata(&zst) {
                Ok(md) if md.is_file() => { saw_zst = true; break; }
                Ok(_) => return Err(invalid_data("not a regular store file")),
                Err(e) if is_missing_or_win_delete_pending(&e) => {
                    if raw_blob_live(&raw, None) { return Ok(PromoteResult::Promoted); }
                    last_err = Some(e);
                    if attempt + 1 < BLOB_TRANSITION_ATTEMPTS { backoff_blob_retry(last_err.as_ref(), cfg!(windows)); }
                }
                Err(e) => return Err(e),
            }
        }
        if !saw_zst {
            if let Some(e) = last_err && e.kind() != io::ErrorKind::NotFound { return Err(e); }
            return Ok(PromoteResult::NotFound);
        }
        let Some(_lock) = self.write_lock()? else { return Ok(PromoteResult::GcBusy) };
        if raw_blob_live(&raw, expected_size) {
            let _ = fs::remove_file(&zst);
            return Ok(PromoteResult::Promoted);
        }
        let zst_file = match open_regular(&zst) {
            Ok(f) => f,
            Err(e) if is_missing_or_win_delete_pending(&e) => {
                if raw_blob_live(&raw, None) { return Ok(PromoteResult::Promoted); }
                if e.kind() != io::ErrorKind::NotFound { return Err(e); }
                return Ok(PromoteResult::NotFound);
            }
            Err(e) => return Err(e),
        };
        if zst_file.metadata()?.len() == 0 { return Err(invalid_data("empty compressed blob")); }
        let tmp = self.tmp_path();
        let tmp_file = self.with_store_parent(&tmp, || create_private_file(&tmp))?;
        let decode_res = (|| -> io::Result<()> {
            let mut writer = io::BufWriter::new(tmp_file);
            decompress_and_verify(zst_file, sha, expected_size, MAX_LOCAL_BLOB_DECOMPRESSED, &mut Vec::new(), |c| writer.write_all(c))?;
            writer.flush()
        })();
        if let Err(e) = decode_res {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        let publish_res = match self.with_store_parent(&raw, || fs::hard_link(&tmp, &raw)) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists && raw_blob_live(&raw, expected_size) => Ok(()),
            Err(_) => self.with_store_parent(&raw, || fs::rename(&tmp, &raw)),
        };
        let _ = fs::remove_file(&tmp);
        if cfg!(windows) && publish_res.as_ref().is_err_and(|e| e.kind() == io::ErrorKind::PermissionDenied) {
            return Ok(PromoteResult::GcBusy);
        }
        publish_res?;
        let _ = fs::remove_file(&zst);
        Ok(PromoteResult::Promoted)
    }

    pub fn stage_output_with_policy(&self, output: &Output, dest: PathBuf, bytes: &mut Vec<u8>, policy: RestorePolicy, min_mtime: Option<SystemTime>) -> io::Result<StagedOutput> {
        if !valid_blob_id(&output.sha) { return Err(io::Error::other("bad blob name")); }
        self.stage_verified_with_policy(output, dest, bytes, policy, min_mtime)
            .inspect_err(|e| self.on_read_failure(&output.sha, e))
    }

    pub fn restore_incremental_session(&self, session: &IncrementalSession, incremental_dir: &Path) -> io::Result<bool> {
        if !session.is_valid() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid incremental session"));
        }
        let crate_path = incremental_dir.join(&session.crate_dir);
        if has_finalized_incremental_session(&crate_path) { return Ok(false); }
        fs::create_dir_all(&crate_path)?;
        if has_finalized_incremental_session(&crate_path) { return Ok(false); }
        cleanup_stale_temp_dirs(&crate_path, ".forge-incr-tmp-", Duration::from_secs(3600));

        struct StagingDir { path: PathBuf, published: bool }
        impl Drop for StagingDir {
            fn drop(&mut self) { if !self.published { let _ = fs::remove_dir_all(&self.path); } }
        }
        let staging_path = loop {
            let candidate = crate_path.join(format!(".forge-incr-tmp-{}-{}", std::process::id(), TMP_COUNTER.fetch_add(1, Ordering::Relaxed)));
            match fs::create_dir(&candidate) {
                Ok(()) => break candidate,
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        };
        let mut staging = StagingDir { path: staging_path, published: false };
        let Some(_incr_lock) = self.try_incr_lock_shared_bounded(Duration::from_secs(2))? else { return Ok(false) };
        match &session.payload {
            IncrementalPayload::V3(pack, ids) => chunks::decode(self, pack, ids, PackSink::ExtractTo(&staging.path))?,
            IncrementalPayload::V2(pack) => {
                let pack_path = self.incr_pack_path(&pack.sha);
                self.check_parent(&pack_path)?;
                let file = open_regular(&pack_path)?;
                if file.metadata()?.len() != pack.compressed_bytes {
                    return Err(invalid_data("incremental pack compressed size mismatch"));
                }
                decode_incremental_pack_stream(file, &pack.sha, Some(pack.raw_bytes), Some(pack.file_count), PackSink::ExtractTo(&staging.path))?;
            }
        }
        if has_finalized_incremental_session(&crate_path) { return Ok(false); }
        if let Some(lock_name) = incremental_session_lock_name(&session.session_dir) {
            let mut opts = fs::File::options();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            std::os::unix::fs::OpenOptionsExt::mode(&mut opts, 0o644);
            match opts.open(crate_path.join(lock_name)) {
                Ok(_) => {}
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(e),
            }
        }
        let final_dir = crate_path.join(&session.session_dir);
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        crate::cache_disk::record_install(&staging.path, &final_dir);
        match retry_denied(|| cfg!(windows) && !final_dir.exists(), || fs::rename(&staging.path, &final_dir)) {
            Ok(()) => { staging.published = true; Ok(true) }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists || final_dir.exists() => Ok(false),
            Err(e) => Err(e),
        }
    }

    fn stream_blob_to_file(&self, blob: &Path, sha: &str, expected_size: u64, to: &mut fs::File, bytes: &mut Vec<u8>) -> io::Result<()> {
        let zst = self.compressed_blob_path(sha);
        enum OpenedBlob { Raw(fs::File), Compressed(fs::File) }
        match retry_raw_or_compressed(|| open_regular(blob).map(OpenedBlob::Raw), || open_regular(&zst).map(OpenedBlob::Compressed), cfg!(windows))? {
            OpenedBlob::Raw(mut from) => {
                if from.metadata()?.len() != expected_size {
                    return Err(invalid_data("store file truncated or incorrect size"));
                }
                copy_and_verify(&mut from, to, sha, expected_size, bytes)
            }
            OpenedBlob::Compressed(zst_file) => {
                if zst_file.metadata()?.len() == 0 { return Err(invalid_data("empty compressed blob")); }
                let mut writer = io::BufWriter::new(&mut *to);
                decompress_and_verify(zst_file, sha, Some(expected_size), MAX_LOCAL_BLOB_DECOMPRESSED, bytes, |c| writer.write_all(c))?;
                writer.flush()
            }
        }
    }

    fn resolve_raw_blob(&self, blob: &Path, sha: &str, size: u64) -> io::Result<Option<fs::Metadata>> {
        let missing = |e: &io::Error| if cfg!(unix) { e.kind() == io::ErrorKind::NotFound } else { is_missing_or_win_delete_pending(e) };
        match store_file_metadata(blob, Some(size)) {
            Ok(md) => Ok(Some(md)),
            Err(e) if missing(&e) => match self.promote_compressed_blob(sha, Some(size)) {
                Ok(PromoteResult::Promoted) => match store_file_metadata(blob, Some(size)) {
                    Ok(md) => Ok(Some(md)),
                    Err(e) if missing(&e) => Ok(None),
                    Err(e) => Err(e),
                },
                Ok(PromoteResult::GcBusy) => Ok(None),
                Err(pe) if promotion_failure_can_stream(&pe) => Ok(None),
                Ok(PromoteResult::NotFound) => Err(e),
                Err(pe) => Err(pe),
            },
            Err(e) => Err(e),
        }
    }

    fn try_clone_sibling(&self, blob: &Path, dest: &Path) -> Option<PathBuf> {
        loop {
            let tmp = temp_sibling(dest);
            if tmp == dest { continue; }
            match with_parent(&tmp, || self.clone_into(blob, &tmp, dest)) {
                Ok(()) => return Some(tmp),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) if is_exdev(&e) => { self.note_cross_device(); return None; }
                Err(_) => return None,
            }
        }
    }

    fn stage_verified_with_policy(
        &self,
        output: &Output,
        dest: PathBuf,
        bytes: &mut Vec<u8>,
        #[cfg_attr(not(unix), allow(unused_variables))] policy: RestorePolicy,
        #[cfg_attr(not(unix), allow(unused_variables))] min_mtime: Option<SystemTime>,
    ) -> io::Result<StagedOutput> {
        let blob = self.blob_path(&output.sha);
        self.check_parent(&blob)?;
        let blob_md = self.resolve_raw_blob(&blob, &output.sha, output.size)?;

        #[cfg(unix)]
        if let Some(blob_md) = blob_md {
            let (blob_dev, mode) = (blob_md.dev(), link_mode());
            let parent = dest.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
            let target_dev = match fs::metadata(parent) {
                Ok(md) => md.dev(),
                Err(e) if e.kind() == io::ErrorKind::NotFound => { fs::create_dir_all(parent)?; fs::metadata(parent)?.dev() }
                Err(e) => return Err(e),
            };
            let same_fs = blob_dev == target_dev;
            if !same_fs && mode != LinkMode::Copy { self.note_cross_device(); }

            if mode == LinkMode::Auto && same_fs && reflink_cache::get(blob_dev, target_dev) != Some(false)
                && let Some(tmp) = self.try_clone_sibling(&blob, &dest)
            {
                let mut staged = StagedOutput { tmp, dest, method: Method::Clone, published: false, verified_metadata: None };
                store_file_metadata(&staged.tmp, Some(output.size))?;
                let mut file = open_regular(&staged.tmp)?;
                file.set_permissions(fs::Permissions::from_mode(if output.exec { 0o755 } else { 0o644 }))?;
                touch_file_now(&file)?;
                let before = file.metadata().ok();
                verify_file_stream(&mut file, &output.sha, output.size, bytes)?;
                if let (Some(before), Ok(after)) = (before, file.metadata()) {
                    if before.len() != output.size || !same_file_version(&before, &after) {
                        return Err(invalid_data("staged output changed during verification"));
                    }
                    staged.verified_metadata = Some(before);
                }
                return Ok(staged);
            }

            let hardlink_spec = match policy {
                RestorePolicy::NoHardlink => None,
                RestorePolicy::AllowSharedHardlink if !output.exec && hardlink_eligible_path(&dest) => Some((0o444u32, true, false)),
                RestorePolicy::ExclusiveHardlinkOnly if !output.exec && hardlink_eligible_path(&dest) => Some((0o444u32, false, false)),
                RestorePolicy::AllowSharedExecHardlink if mode == LinkMode::Hardlink && output.exec && hardlink_exec_eligible_path(&dest) => Some((0o555u32, true, true)),
                _ => None,
            };
            let allow_hardlink = mode == LinkMode::Hardlink || (mode == LinkMode::Auto && !running_as_root());
            if allow_hardlink && same_fs && output.size > 0
                && let Some((desired_mode, allow_shared, enforce_min_mtime)) = hardlink_spec
                && let Some((tmp, meta)) = Self::hardlink_verified_blob(
                    &blob, &dest, true, &output.sha, output.size, target_dev, desired_mode, allow_shared, true,
                    enforce_min_mtime.then_some(min_mtime).flatten(), bytes,
                )?
            {
                return Ok(StagedOutput { tmp, dest, method: Method::Hardlink, published: false, verified_metadata: Some(meta) });
            }
        }

        #[cfg(not(unix))]
        if blob_md.is_some() && let Some(tmp) = self.try_clone_sibling(&blob, &dest) {
            #[cfg_attr(not(windows), allow(unused_mut))]
            let mut staged = StagedOutput { tmp, dest, method: Method::Clone, published: false, #[cfg(windows)] verified_identity: None };
            let mut file = open_regular(&staged.tmp)?;
            if file.metadata()?.len() != output.size {
                return Err(invalid_data("store file truncated or incorrect size"));
            }
            #[cfg(windows)]
            let before_id = FileIdentity::from_file(&file);
            verify_file_stream(&mut file, &output.sha, output.size, bytes)?;
            drop(file);
            #[cfg(windows)]
            {
                let f = fs::File::options().read(true).write(true).open(&staged.tmp)?;
                if before_id.is_some() && FileIdentity::from_file(&f) != before_id {
                    return Err(invalid_data("staged output changed during verification"));
                }
                touch_file_now(&f)?;
                drop(f);
                staged.verified_identity = FileIdentity::from_path(&staged.tmp).filter(|id| id.len == output.size);
            }
            return Ok(staged);
        }

        #[cfg(unix)]
        let copy_mode = if output.exec { 0o755 } else { 0o644 };
        let (tmp, mut to) = loop {
            let tmp = temp_sibling(&dest);
            if tmp == dest { continue; }
            match with_parent(&tmp, || {
                let mut opts = fs::File::options();
                opts.write(true).create_new(true);
                #[cfg(unix)]
                std::os::unix::fs::OpenOptionsExt::mode(&mut opts, copy_mode);
                opts.open(&tmp)
            }) {
                Ok(file) => break (tmp, file),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        };
        #[cfg_attr(not(any(unix, windows)), allow(unused_mut))]
        let mut staged = StagedOutput {
            tmp, dest, method: Method::Copy, published: false,
            #[cfg(unix)] verified_metadata: None,
            #[cfg(windows)] verified_identity: None,
        };
        self.stream_blob_to_file(&blob, &output.sha, output.size, &mut to, bytes)?;
        #[cfg(unix)]
        {
            to.set_permissions(fs::Permissions::from_mode(copy_mode))?;
            touch_file_now(&to)?;
            let md = to.metadata()?;
            if md.len() != output.size {
                return Err(invalid_data("staged output changed during verification"));
            }
            staged.verified_metadata = Some(md);
        }
        #[cfg(windows)]
        {
            touch_file_now(&to)?;
            drop(to);
            staged.verified_identity = FileIdentity::from_path(&staged.tmp).filter(|id| id.len == output.size);
        }
        Ok(staged)
    }

    fn unit_dir(&self, k1: &str) -> PathBuf { self.sharded("units", k1, k1) }

    pub fn unit_manifest_path(&self, k1: &str, k2: &str) -> PathBuf { self.unit_dir(k1).join(k2) }

    pub fn manifests(&self, k1: &str) -> impl Iterator<Item = (PathBuf, Manifest)> {
        let dir = valid_blob_id(k1).then(|| self.unit_dir(k1)).filter(|dir| self.check_dirs(dir).is_ok());
        dir.and_then(|dir| fs::read_dir(dir).ok()).into_iter().flatten().filter_map(|entry| {
            let entry = entry.ok()?;
            if !entry.file_name().to_str().is_some_and(valid_blob_id) || !entry.file_type().ok()?.is_file() { return None; }
            let path = entry.path();
            Some((path.clone(), Manifest::parse(&read_manifest_text(&path).ok()?)?))
        })
    }

    fn keys_dir(&self, package: &str) -> PathBuf { self.root.join("keys").join(hash::hex_of(package.as_bytes())) }

    pub fn write_key_record(&self, package: &str, k1: &str, text: &str) -> io::Result<()> {
        if !valid_blob_id(k1) { return Err(io::Error::new(io::ErrorKind::InvalidInput, "bad store key")); }
        self.write_file(&self.keys_dir(package).join(k1), text.as_bytes())
    }

    pub fn has_key_record(&self, package: &str, k1: &str) -> bool {
        let dir = self.keys_dir(package);
        valid_blob_id(k1) && self.check_dirs(&dir).is_ok() && fs::symlink_metadata(dir.join(k1)).is_ok_and(|md| md.is_file())
    }

    pub fn key_records(&self, package: &str, limit: usize) -> Vec<(String, SystemTime, String)> {
        let dir = self.keys_dir(package);
        if self.check_dirs(&dir).is_err() { return Vec::new(); }
        let mut found: Vec<(String, SystemTime)> = read_dir_entries(&dir).into_iter()
            .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
            .filter_map(|e| Some((e.file_name().into_string().ok().filter(|n| valid_blob_id(n))?, e.metadata().ok()?.modified().ok()?)))
            .collect();
        found.sort_by_key(|(_, time)| std::cmp::Reverse(*time));
        found.truncate(limit);
        found.into_iter().filter_map(|(k1, time)| Some((k1.clone(), time, read_manifest_text(&dir.join(&k1)).ok()?))).collect()
    }

    pub fn write_manifest(&self, k1: &str, k2: &str, m: &Manifest) -> io::Result<()> {
        if !valid_blob_id(k1) || !valid_blob_id(k2) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "bad store key"));
        }
        self.write_file(&self.unit_dir(k1).join(k2), m.to_text().as_bytes())
    }

    #[cfg(unix)]
    fn direct_path(&self, key: &str) -> PathBuf { self.sharded("direct", key, key) }

    #[cfg(unix)]
    pub(crate) fn read_direct(&self, key: &str, max_bytes: usize) -> Option<String> {
        if !valid_blob_id(key) { return None; }
        let path = self.direct_path(key);
        self.check_dirs(path.parent()?).ok()?;
        let md = fs::symlink_metadata(&path).ok()?;
        if !md.is_file() || md.len() > max_bytes as u64 { return None; }
        let mut buf = Vec::with_capacity(md.len().min(max_bytes as u64) as usize);
        open_regular(&path).ok()?.take((max_bytes as u64).saturating_add(1)).read_to_end(&mut buf).ok()?;
        (buf.len() <= max_bytes).then(|| String::from_utf8(buf).ok()).flatten()
    }

    #[cfg(unix)]
    pub(crate) fn write_direct(&self, key: &str, text: &str) -> io::Result<()> {
        if !valid_blob_id(key) { return Err(io::Error::new(io::ErrorKind::InvalidInput, "bad store key")); }
        self.write_file(&self.direct_path(key), text.as_bytes())
    }

    fn incr_dir(&self, k1: &str) -> PathBuf { self.sharded("incr", k1, k1) }

    pub fn incr_path(&self, k1: &str, k2: &str) -> PathBuf { self.incr_dir(k1).join(k2) }

    fn unit_incr_path(&self, unit_path: &Path) -> Option<PathBuf> {
        let k2 = unit_path.file_name()?.to_str()?;
        let k1 = unit_path.parent()?.file_name()?.to_str()?;
        (valid_blob_id(k1) && valid_blob_id(k2)).then(|| self.incr_path(k1, k2))
    }

    /// Stages a compressed `FINCR002` (V2 or V3) incremental pack in `v2/tmp/` outside all locks.
    #[allow(clippy::too_many_arguments)]
    pub fn stage_incremental_pack(
        &self,
        k1: &str,
        crate_dir: &str,
        session_dir: &str,
        files: &[(String, PathBuf, u64)],
        max_pack_bytes: u64,
        max_needle_len: usize,
        has_leak: impl Fn(&[u8]) -> bool,
    ) -> io::Result<Result<StagedIncrementalPack, PackRefusal>> {
        match self.stage_pack(crate_dir, session_dir, files, (max_pack_bytes, PackFormat::Auto(k1)), max_needle_len, has_leak) {
            Err(e) if e.kind() == io::ErrorKind::FileTooLarge => Ok(Err(PackRefusal::TooLarge)),
            result => result,
        }
    }

    fn stage_pack(
        &self,
        crate_dir: &str,
        session_dir: &str,
        files: &[(String, PathBuf, u64)],
        (max_pack_bytes, format): (u64, PackFormat<'_>),
        max_needle_len: usize,
        has_leak: impl Fn(&[u8]) -> bool,
    ) -> io::Result<Result<StagedIncrementalPack, PackRefusal>> {
        if max_pack_bytes == 0 || !valid_single_component(crate_dir) || !valid_single_component(session_dir)
            || !is_finalized_session_name(session_dir) || files.is_empty()
        {
            return Ok(Err(PackRefusal::Unusable));
        }
        if files.len() > MAX_INCR_FILES as usize { return Ok(Err(PackRefusal::TooLarge)); }

        let mut sorted: Vec<(&str, &Path, u64)> = Vec::with_capacity(files.len());
        let (mut raw_bytes, mut stream_bytes) = (0u64, 12u64);
        for (rel, path, size) in files {
            if !valid_incr_rel_path(rel) || rel.len() > u16::MAX as usize {
                return Ok(Err(PackRefusal::Unusable));
            }
            let Some(next_raw) = raw_bytes.checked_add(*size).filter(|&r| r <= chunks::RAW_LIMIT) else {
                return Ok(Err(PackRefusal::TooLarge));
            };
            let Some(next_stream) = stream_bytes.checked_add(10u64.saturating_add(rel.len() as u64)).and_then(|s| s.checked_add(*size)) else {
                return Ok(Err(PackRefusal::TooLarge));
            };
            (raw_bytes, stream_bytes) = (next_raw, next_stream);
            sorted.push((rel.as_str(), path.as_path(), *size));
        }
        sorted.sort_unstable_by(|a, b| a.0.cmp(b.0));
        if sorted.windows(2).any(|w| w[0].0 == w[1].0) { return Ok(Err(PackRefusal::Unusable)); }

        let chunked = match format {
            PackFormat::Auto(_) if chunks::far_over_budget(&sorted, raw_bytes, max_pack_bytes) => return Ok(Err(PackRefusal::TooLarge)),
            PackFormat::Auto(k1) => chunks::select(self, k1, raw_bytes, &sorted),
            #[cfg(test)]
            PackFormat::Forced(chunked) => chunked,
        };
        if !chunked && raw_bytes > MAX_INCREMENTAL_SESSION_BYTES { return Ok(Err(PackRefusal::TooLarge)); }

        enum Encoder<'a> {
            Solid(zstd::stream::write::Encoder<'static, io::BufWriter<fs::File>>, TempFileGuard),
            Chunked(chunks::Encoder<'a>),
        }
        let mut encoder = if chunked {
            Encoder::Chunked(chunks::Encoder::new(self, max_pack_bytes))
        } else {
            let tmp = self.tmp_path();
            let file = self.with_store_parent(&tmp, || create_private_file(&tmp))?;
            let guard = TempFileGuard::new(tmp);
            let mut writer = zstd::stream::write::Encoder::new(io::BufWriter::new(file), INCR_ZSTD_LEVEL)?;
            writer.set_pledged_src_size(Some(stream_bytes))?;
            Encoder::Solid(writer, guard)
        };
        let mut hasher = blake3::Hasher::new();
        let mut write_both = |encoder: &mut Encoder<'_>, bytes: &[u8]| -> io::Result<()> {
            hasher.update(bytes);
            match encoder {
                Encoder::Solid(w, _) => w.write_all(bytes),
                Encoder::Chunked(w) => w.push(bytes),
            }
        };
        write_both(&mut encoder, &INCR_PACK_MAGIC)?;
        write_both(&mut encoder, &(sorted.len() as u32).to_le_bytes())?;

        const CHUNK: usize = 256 * 1024;
        let overlap = max_needle_len.saturating_sub(1);
        let Some(buf_len) = overlap.checked_add(CHUNK).filter(|&n| n <= 2 * CHUNK) else {
            return Ok(Err(PackRefusal::Unusable));
        };
        let mut buf = vec![0u8; buf_len];

        for &(rel, path, expected_size) in &sorted {
            write_both(&mut encoder, &(rel.len() as u16).to_le_bytes())?;
            write_both(&mut encoder, rel.as_bytes())?;
            write_both(&mut encoder, &expected_size.to_le_bytes())?;
            if let Encoder::Chunked(w) = &mut encoder { w.start_payload(expected_size)?; }

            let Ok(mut src) = open_regular(path) else { return Ok(Err(PackRefusal::Unusable)) };
            let before = FileIdentity::from_file(&src);
            let (mut read_total, mut carry) = (0u64, 0usize);
            loop {
                let n = src.read(&mut buf[carry..carry + CHUNK])?;
                if n == 0 { break; }
                let filled = carry + n;
                if has_leak(&buf[..filled]) { return Ok(Err(PackRefusal::Leak)); }
                read_total = read_total.saturating_add(n as u64);
                if read_total > expected_size { return Ok(Err(PackRefusal::Unusable)); }
                write_both(&mut encoder, &buf[carry..filled])?;
                let next_carry = filled.min(overlap);
                buf.copy_within(filled - next_carry..filled, 0);
                carry = next_carry;
            }
            if read_total != expected_size || (before.is_some() && FileIdentity::from_file(&src) != before) {
                return Ok(Err(PackRefusal::Unusable));
            }
        }

        let (data, compressed_bytes) = match encoder {
            Encoder::Solid(enc, guard) => {
                let mut w = enc.finish()?;
                w.flush()?;
                (StagedData::Solid(guard), w.get_ref().metadata()?.len())
            }
            Encoder::Chunked(enc) => {
                let staged = enc.finish()?;
                let bytes = staged.bytes;
                (StagedData::Chunked(staged), bytes)
            }
        };
        if compressed_bytes == 0 || compressed_bytes > max_pack_bytes { return Ok(Err(PackRefusal::TooLarge)); }

        Ok(Ok(StagedIncrementalPack {
            data,
            crate_dir: crate_dir.to_owned(),
            session_dir: session_dir.to_owned(),
            pack: IncrementalPack { sha: hasher.finalize().to_hex().to_string(), compressed_bytes, raw_bytes, file_count: sorted.len() as u32 },
        }))
    }

    /// Publishes a staged pack under non-blocking shared `v2/incr.lock` (returns `Ok(false)` if GC holds it).
    pub fn write_incremental_pack(&self, k1: &str, k2: &str, mut staged: StagedIncrementalPack) -> io::Result<bool> {
        if !valid_blob_id(k1) || !valid_blob_id(k2) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "bad incremental store key"));
        }
        let Some(mut lock) = self.incr_lock(false, false)? else { return Ok(false) };
        let payload = match staged.data {
            StagedData::Chunked(data) => match data.publish(self, &mut staged.pack)? {
                Some(ids) => IncrementalPayload::V3(staged.pack, ids),
                None => {
                    drop(lock);
                    let tmp = data.solid(self, &mut staged.pack)?;
                    let Some(reacquired) = self.incr_lock(false, false)? else { return Ok(false) };
                    lock = reacquired;
                    self.publish_solid(tmp, staged.pack)?
                }
            },
            StagedData::Solid(tmp) => self.publish_solid(tmp, staged.pack)?,
        };
        self.write_incremental(k1, k2, &IncrementalSession { crate_dir: staged.crate_dir, session_dir: staged.session_dir, payload })?;
        drop(lock);
        Ok(true)
    }

    fn publish_solid(&self, mut tmp: TempFileGuard, pack: IncrementalPack) -> io::Result<IncrementalPayload> {
        let pack_dest = self.incr_pack_path(&pack.sha);
        match self.with_store_parent(&pack_dest, || fs::hard_link(&tmp.path, &pack_dest)) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists && fs::symlink_metadata(&pack_dest).is_ok_and(|md| md.is_file() && md.len() > 0) => {}
            Err(_) => {
                self.with_store_parent(&pack_dest, || fs::rename(&tmp.path, &pack_dest))?;
                tmp.disarm();
            }
        }
        Ok(IncrementalPayload::V2(pack))
    }

    pub fn write_incremental(&self, k1: &str, k2: &str, session: &IncrementalSession) -> io::Result<()> {
        if !valid_blob_id(k1) || !valid_blob_id(k2) || !session.is_valid() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "bad incremental store record"));
        }
        self.write_file(&self.incr_dir(k1).join(k2), session.to_text().as_bytes())
    }

    pub fn read_incremental(&self, k1: &str, k2: &str) -> Option<IncrementalSession> {
        if !valid_blob_id(k1) || !valid_blob_id(k2) { return None; }
        let dir = self.incr_dir(k1);
        self.check_dirs(&dir).ok()?;
        IncrementalSession::parse(&read_incremental_text(&dir.join(k2)).ok()?)
    }

    pub fn peek_incremental_crate_dir(&self, k1: &str, k2: &str) -> Option<String> {
        if !valid_blob_id(k1) || !valid_blob_id(k2) { return None; }
        let dir = self.incr_dir(k1);
        self.check_dirs(&dir).ok()?;
        let mut reader = io::BufReader::new(open_regular(&dir.join(k2)).ok()?.take(4096));
        let (mut line1, mut line2) = (String::new(), String::new());
        reader.read_line(&mut line1).ok()?;
        if !matches!(line1.trim_end_matches(['\r', '\n']), INCR_RECORD_HEADER_V2 | INCR_RECORD_HEADER_V3) {
            return None;
        }
        reader.read_line(&mut line2).ok()?;
        let rest = line2.trim_end_matches(['\r', '\n']).strip_prefix("crate-dir\t")?;
        if rest.contains('\t') { return None; }
        let crate_dir = unesc(rest);
        valid_single_component(&crate_dir).then_some(crate_dir)
    }

    pub(crate) fn append_private(&self, path: &Path, data: &[u8]) -> io::Result<()> {
        self.open_private_file_with(path, Create::IfMissing, true, "a log of the store")?.write_all(data)
    }

    pub(crate) fn write_file(&self, dest: &Path, data: &[u8]) -> io::Result<()> {
        let tmp = self.tmp_path();
        let result = self.with_store_parent(&tmp, || create_private_file(&tmp))
            .and_then(|mut file| file.write_all(data))
            .and_then(|()| self.with_store_parent(dest, || fs::rename(&tmp, dest)));
        if result.is_err() { let _ = fs::remove_file(&tmp); }
        result
    }

    pub fn touch(&self, manifest: &Path) {
        if self.check_parent(manifest).is_err() { return; }
        let mut options = fs::File::options();
        options.write(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::custom_flags(&mut options, libc::O_NOFOLLOW | libc::O_NONBLOCK);
        let _ = options.open(manifest).and_then(|f| {
            if !f.metadata()?.is_file() { return Err(invalid_data("not a regular store file")); }
            f.set_modified(SystemTime::now())
        });
    }

    pub fn log_stat(&self, kind: &str, bytes: u64, ms: u64, method: Method) {
        let line = format!("{kind}\t{bytes}\t{ms}\t{}\n", method.name());
        let mut options = fs::File::options();
        options.create(true).append(true);
        #[cfg(unix)]
        {
            std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
            std::os::unix::fs::OpenOptionsExt::custom_flags(&mut options, libc::O_NOFOLLOW | libc::O_NONBLOCK);
        }
        if self.check_dirs(&self.root).is_err() { return; }
        if let Ok(mut f) = options.open(self.root.join("stats.log")) && f.metadata().is_ok_and(|md| md.is_file()) {
            let _ = f.write_all(line.as_bytes());
        }
    }

    fn manifest_entries(&self) -> impl Iterator<Item = fs::DirEntry> {
        shard_entries(&self.root.join("units")).flat_map(child_entries)
    }

    fn all_manifest_entries(&self) -> io::Result<Vec<(PathBuf, u64, SystemTime)>> {
        let list = |dir: &Path| match list_dir(dir) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Vec::new()),
            listed => listed.map_err(|e| io::Error::new(e.kind(), format!("cannot list {}: {e}", dir.display()))),
        };
        let units = self.root.join("units");
        if !is_real_dir(&units) { return Ok(Vec::new()); }
        let mut manifests = Vec::new();
        for shard in list(&units)?.into_iter().filter(is_directory) {
            for unit in list(&shard.path())?.into_iter().filter(is_directory) {
                for entry in list(&unit.path())? {
                    let path = entry.path();
                    match fs::metadata(&path) {
                        Ok(md) if md.is_file() => manifests.push((path, md.len(), md.modified().unwrap_or(UNIX_EPOCH))),
                        Ok(_) => {}
                        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                        Err(e) => return Err(io::Error::new(e.kind(), format!("cannot read {}: {e}", path.display()))),
                    }
                }
            }
        }
        Ok(manifests)
    }

    fn incr_entries(&self) -> impl Iterator<Item = fs::DirEntry> {
        shard_entries(&self.root.join("incr")).flat_map(child_entries)
    }

    fn incr_pack_entries(&self) -> impl Iterator<Item = fs::DirEntry> { shard_entries(&self.root.join("incr-packs")) }

    fn key_entries(&self) -> impl Iterator<Item = fs::DirEntry> { shard_entries(&self.root.join("keys")) }

    fn all_blobs(&self) -> impl Iterator<Item = fs::DirEntry> { shard_entries(&self.root.join("blobs")) }

    fn lto_objects(&self) -> impl Iterator<Item = fs::DirEntry> {
        shard_entries(&self.lto_dir()).filter(|e| {
            e.path().extension().and_then(|x| x.to_str()).is_some_and(|ext| {
                matches!(ext, "o" | "bodies" | "codegen" | "early" | "pruned" | "library" | "local" | "linked-drop")
            })
        })
    }

    /// Audits blobs, manifests, incremental packs/chunks, and incremental records; moves damaged entries to `quarantine/` unless `dry_run`.
    pub fn verify(&self, dry_run: bool) -> VerifyReport {
        let mut report = VerifyReport::default();
        let mut flag = |report: &mut VerifyReport, path: &Path, why: &str| {
            let action = if dry_run {
                "found".to_string()
            } else {
                match self.quarantine(path) {
                    Ok(_) => { report.quarantined += 1; "quarantined".to_string() }
                    Err(e) if e.kind() == io::ErrorKind::NotFound && fs::symlink_metadata(path).is_err_and(|e| e.kind() == io::ErrorKind::NotFound) => {
                        report.vanished += 1;
                        "already gone".to_string()
                    }
                    Err(e) => { report.not_moved += 1; format!("cannot quarantine: {e}") }
                }
            };
            report.problems.push(format!("{}: {why} ({action})", path.display()));
        };
        let unreadable = |report: &mut VerifyReport, path: &Path, e: &io::Error| {
            report.not_moved += 1;
            report.problems.push(format!("{}: cannot be read: {e}", path.display()));
        };
        if let Err(e) = self.check_dirs(&self.root) {
            unreadable(&mut report, &self.root, &e);
            return report;
        }

        let (mut good, mut bytes) = (HashMap::<String, u64>::new(), Vec::new());
        for (shard, entries) in self.shards("blobs", &mut report, &mut flag, &unreadable) {
            for entry in entries {
                let path = entry.path();
                let name = entry.file_name().into_string().unwrap_or_default();
                let Some(parsed) = parse_blob_entry_name(&name).filter(|p| p.sha().starts_with(&shard)) else {
                    flag(&mut report, &path, "not a blob name");
                    continue;
                };
                if !entry.file_type().is_ok_and(|t| t.is_file()) {
                    flag(&mut report, &path, "not a regular file");
                    continue;
                }
                let res = match parsed {
                    BlobEntry::Raw(sha) => read_verified(&path, sha, None, &mut bytes).map(|_| bytes.len() as u64),
                    BlobEntry::Compressed(sha) => verify_compressed_blob(&path, sha, None, &mut bytes),
                };
                match res {
                    Ok(len) => { report.blobs_ok += 1; good.entry(parsed.sha().to_owned()).or_insert(len); }
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(_) => { report.blobs_bad += 1; flag(&mut report, &path, "content does not match its BLAKE3 digest"); }
                }
            }
        }
        let verified_blob_size = |sha: &str| -> Option<u64> {
            if let Some(&sz) = good.get(sha) { return Some(sz); }
            if !valid_blob_id(sha) { return None; }
            verified_bytes(&self.blob_path(sha), sha).map(|r| r.len() as u64).ok()
                .or_else(|| verify_compressed_blob(&self.compressed_blob_path(sha), sha, None, &mut Vec::new()).ok())
        };

        let mut live_units = std::collections::HashSet::new();
        for (shard, entries) in self.shards("units", &mut report, &mut flag, &unreadable) {
            for unit in entries {
                let (dir, k1) = (unit.path(), unit.file_name().into_string().unwrap_or_default());
                if !valid_blob_id(&k1) || !k1.starts_with(&shard) || !unit.file_type().is_ok_and(|t| t.is_dir()) {
                    flag(&mut report, &dir, "not a unit directory");
                    continue;
                }
                let entries = match list_dir(&dir) {
                    Ok(entries) => entries,
                    Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                    Err(e) => { unreadable(&mut report, &dir, &e); continue; }
                };
                for entry in entries {
                    let (path, k2) = (entry.path(), entry.file_name().into_string().unwrap_or_default());
                    if !valid_blob_id(&k2) || !entry.file_type().is_ok_and(|t| t.is_file()) {
                        flag(&mut report, &path, "not a manifest");
                        continue;
                    }
                    let text = match read_manifest_text(&path) {
                        Ok(text) => text,
                        Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                        Err(e) => { report.units_bad += 1; flag(&mut report, &path, &format!("unreadable manifest: {e}")); continue; }
                    };
                    let Some(m) = Manifest::parse(&text) else {
                        report.units_bad += 1;
                        flag(&mut report, &path, "malformed manifest");
                        continue;
                    };
                    let replay_ok = |r: &str| r.is_empty() || match inline_parts(r) {
                        Some((sha, hex)) => decode_inline(sha, hex).is_ok(),
                        None => verified_blob_size(r).is_some(),
                    };
                    let broken = m.outputs.iter().find(|o| verified_blob_size(&o.sha) != Some(o.size)).map(|o| format!("output {} is missing or damaged", o.rel))
                        .or_else(|| (!replay_ok(&m.stderr) || !replay_ok(&m.stdout)).then(|| "diagnostics are missing or damaged".into()))
                        .or_else(|| m.depinfo.as_ref().filter(|(_, r)| !replay_ok(r)).map(|_| "dep-info is missing or damaged".into()));
                    match broken {
                        Some(why) => { report.units_bad += 1; flag(&mut report, &path, &why); }
                        None => { report.units_ok += 1; live_units.insert((k1.clone(), k2)); }
                    }
                }
            }
        }

        let _audit = if !dry_run && is_real_dir(&self.root.join("incr-packs")) {
            match self.incr_lock(true, true) {
                Ok(lock) => lock,
                Err(e) => { unreadable(&mut report, &self.root.join("incr.lock"), &e); return report; }
            }
        } else {
            None
        };
        let mut good_packs: HashMap<String, (u64, u64, u32)> = HashMap::new();
        for (shard, entries) in self.shards("incr-packs", &mut report, &mut flag, &unreadable) {
            for entry in entries {
                let (path, name) = (entry.path(), entry.file_name().into_string().unwrap_or_default());
                if let Some(id) = name.strip_suffix(chunks::SUFFIX) {
                    if !valid_blob_id(id) || !id.starts_with(&shard) {
                        flag(&mut report, &path, "invalid incremental chunk name");
                        continue;
                    }
                    match chunks::audit_entry(&entry, id) {
                        Ok(()) => {}
                        Err(e) if e.kind() == io::ErrorKind::InvalidData => flag(&mut report, &path, "invalid incremental chunk"),
                        Err(e) => unreadable(&mut report, &path, &e),
                    }
                    continue;
                }
                let Some(sha) = name.strip_suffix(COMPRESSED_BLOB_SUFFIX).filter(|s| valid_blob_id(s) && s.starts_with(&shard)) else {
                    flag(&mut report, &path, "not an incremental pack name");
                    continue;
                };
                if !entry.file_type().is_ok_and(|t| t.is_file()) {
                    flag(&mut report, &path, "not a regular file");
                    continue;
                }
                match verify_incremental_pack(&path, sha, None, None, None) {
                    Ok(meta) => { good_packs.insert(sha.to_owned(), meta); }
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(_) => flag(&mut report, &path, "incremental pack is corrupt or does not match its BLAKE3 digest"),
                }
            }
        }
        for (shard, entries) in self.shards("incr", &mut report, &mut flag, &unreadable) {
            for unit in entries {
                let (dir, k1) = (unit.path(), unit.file_name().into_string().unwrap_or_default());
                if !valid_blob_id(&k1) || !k1.starts_with(&shard) || !unit.file_type().is_ok_and(|t| t.is_dir()) {
                    flag(&mut report, &dir, "not an incremental unit directory");
                    continue;
                }
                let entries = match list_dir(&dir) {
                    Ok(entries) => entries,
                    Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                    Err(e) => { unreadable(&mut report, &dir, &e); continue; }
                };
                for entry in entries {
                    let (path, k2) = (entry.path(), entry.file_name().into_string().unwrap_or_default());
                    if !valid_blob_id(&k2) || !entry.file_type().is_ok_and(|t| t.is_file()) {
                        flag(&mut report, &path, "not an incremental record");
                        continue;
                    }
                    let text = match read_incremental_text(&path) {
                        Ok(text) => text,
                        Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                        Err(e) => { flag(&mut report, &path, &format!("unreadable incremental record: {e}")); continue; }
                    };
                    let Some(inc) = IncrementalSession::parse(&text) else {
                        flag(&mut report, &path, "malformed incremental record");
                        continue;
                    };
                    if !live_units.contains(&(k1.clone(), k2)) {
                        flag(&mut report, &path, "incremental record has no matching unit manifest");
                        continue;
                    }
                    match &inc.payload {
                        IncrementalPayload::V3(pack, ids) => if let Err(e) = chunks::decode(self, pack, ids, PackSink::VerifyOnly) {
                            match e.kind() {
                                io::ErrorKind::NotFound if fs::symlink_metadata(&path).is_err_and(|e| e.kind() == io::ErrorKind::NotFound) => {}
                                io::ErrorKind::InvalidData | io::ErrorKind::NotFound => flag(&mut report, &path, "missing or damaged incremental chunks"),
                                _ => unreadable(&mut report, &path, &e),
                            }
                        },
                        IncrementalPayload::V2(pack) => {
                            let expected = (pack.compressed_bytes, pack.raw_bytes, pack.file_count);
                            let ok = good_packs.get(&pack.sha).copied() == Some(expected)
                                || verify_incremental_pack(&self.incr_pack_path(&pack.sha), &pack.sha, Some(pack.compressed_bytes), Some(pack.raw_bytes), Some(pack.file_count)).is_ok();
                            if !ok { flag(&mut report, &path, &format!("incremental pack {} is missing or damaged", pack.sha)); }
                        }
                    }
                }
            }
        }
        report
    }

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
            Ok(_) => { flag(report, &dir, "unexpected entry in the store"); return found; }
            Err(e) if e.kind() == io::ErrorKind::NotFound => return found,
            Err(e) => { unreadable(report, &dir, &e); return found; }
        }
        let shards = match list_dir(&dir) {
            Ok(shards) => shards,
            Err(e) => { unreadable(report, &dir, &e); return found; }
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
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => unreadable(report, &shard.path(), &e),
            }
        }
        found
    }

    fn read_stats_log(&self) -> Option<String> {
        let mut text = String::new();
        open_regular(&self.root.join("stats.log")).ok()?.read_to_string(&mut text).ok()?;
        Some(text)
    }

    pub fn status(&self) -> Status {
        let mut st = Status::default();
        if self.check_dirs(&self.root).is_err() { return st; }
        for len in self.manifest_entries().filter_map(|e| entry_size(&e)) { st.units += 1; st.manifest_bytes += len; }
        for len in self.key_entries().chain(shard_entries(&self.root.join("direct"))).filter_map(|e| record_size(&e)) {
            st.manifest_bytes += len;
        }
        for len in self.incr_entries().filter_map(|e| entry_size(&e)) { st.incr_sessions += 1; st.manifest_bytes += len; }
        for len in self.incr_pack_entries().filter_map(|e| entry_size(&e)) { st.incr_bytes += len; }
        for entry in root_entries(&self.quarantine_dir()) {
            if let Ok(md) = fs::symlink_metadata(entry.path()) && md.is_file() { st.quarantine_bytes += md.len(); }
        }
        for entry in self.all_blobs() {
            let Some(len) = entry_size(&entry) else { continue };
            st.blobs += 1;
            st.blob_bytes += len;
            if entry.file_name().to_str().and_then(parse_blob_entry_name).is_some_and(|e| matches!(e, BlobEntry::Compressed(_))) {
                st.compressed_blobs += 1;
                st.compressed_blob_bytes += len;
            }
        }
        for len in self.lto_objects().filter_map(|e| entry_size(&e)) { st.blobs += 1; st.blob_bytes += len; }
        if let Some(text) = self.read_stats_log() {
            for line in text.lines() {
                let f: Vec<&str> = line.split('\t').collect();
                if f.len() != 4 { continue; }
                let (bytes, ms) = (f[1].parse::<u64>().unwrap_or(0), f[2].parse::<u64>().unwrap_or(0));
                match f[0] {
                    "hit" => {
                        st.hits += 1;
                        st.hit_ms += ms;
                        match f[3] {
                            "clone" => st.hit_bytes_cloned += bytes,
                            "hardlink" => st.hit_bytes_hardlinked += bytes,
                            _ => st.hit_bytes_copied += bytes,
                        }
                    }
                    "put" => {
                        st.puts += 1;
                        if f[3] == "clone" || f[3] == "hardlink" { st.put_bytes_cloned += bytes; }
                    }
                    "s3-hit" => { st.s3_hits += 1; st.s3_hit_bytes += bytes; }
                    "s3-miss" => st.s3_misses += 1,
                    "s3-put" => { st.s3_puts += 1; st.s3_put_bytes += bytes; }
                    "s3-err" => st.s3_errors += 1,
                    crate::wrapper::BACKEND_REUSE_EVENT => st.backend_reuses += 1,
                    _ => {}
                }
            }
        }
        st
    }

    pub fn gc_with_incr_budget(&self, opts: &GcOpts, incr_max_bytes: u64) -> io::Result<GcReport> {
        match self.collect(opts, Some(incr_max_bytes), None, false)? {
            CollectOutcome::Done(report) => Ok(report),
            CollectOutcome::Busy(_) => unreachable!("blocking gc waits for the lock"),
        }
    }

    pub fn gc_with_lock_timeout_and_incr(&self, opts: &GcOpts, incr_max_bytes: Option<u64>, timeout: Duration) -> io::Result<GcReport> {
        match self.collect(opts, incr_max_bytes, Some(timeout), false)? {
            CollectOutcome::Done(report) => Ok(report),
            CollectOutcome::Busy(lock_name) => Err(if timeout.is_zero() {
                io::Error::new(io::ErrorKind::WouldBlock, format!("{lock_name} is busy"))
            } else {
                io::Error::new(io::ErrorKind::TimedOut, format!("timed out after {timeout:?} waiting for {lock_name}"))
            }),
        }
    }

    pub fn incr_gc_due(&self) -> bool {
        if fs::symlink_metadata(self.root.join("incr-packs")).is_err() && fs::symlink_metadata(self.root.join("incr")).is_err() {
            return false;
        }
        fs::symlink_metadata(self.root.join("incr.gc")).and_then(|md| md.modified()).ok()
            .and_then(|t| SystemTime::now().duration_since(t).ok())
            .is_none_or(|age| age >= INCR_GC_INTERVAL)
    }

    pub fn maybe_gc_incremental(&self, max_bytes: u64) {
        if self.incr_gc_due() { let _ = self.gc_incremental(max_bytes); }
    }

    fn prune_empty_incr_dirs(&self) {
        for unit in shard_entries(&self.root.join("incr")).filter(is_directory) { let _ = fs::remove_dir(unit.path()); }
        for dir in ["incr", "incr-packs"] {
            for shard in root_entries(&self.root.join(dir)).into_iter().filter(is_directory) { let _ = fs::remove_dir(shard.path()); }
        }
    }

    /// Dedicated incremental-only LRU GC (acquires non-blocking `v2/incr.lock`).
    pub fn gc_incremental(&self, max_bytes: u64) -> io::Result<Option<IncrGcReport>> {
        if self.check_dirs(&self.root).is_err()
            || fs::symlink_metadata(&self.root).is_err_and(|e| e.kind() == io::ErrorKind::NotFound)
            || (fs::symlink_metadata(self.root.join("incr-packs")).is_err() && fs::symlink_metadata(self.root.join("incr")).is_err())
        {
            return Ok(Some(IncrGcReport::default()));
        }
        let Some(_incr_lock) = self.incr_lock(true, false)? else { return Ok(None) };
        let mut report = IncrGcReport::default();
        let pack_disk: HashMap<String, (PathBuf, u64)> = self.incr_pack_entries().filter_map(cache_file)
            .filter_map(|(path, len, _)| Some((pack_name(&path)?, (path, len))))
            .collect();

        let mut records: Vec<Option<KeptIncr>> = Vec::new();
        for (path, len, mtime) in self.incr_entries().filter_map(cache_file) {
            let names = read_incremental_text(&path).ok().and_then(|s| IncrementalSession::parse(&s))
                .map(|inc| inc.pack_names()).filter(|names| names.iter().all(|id| pack_disk.contains_key(id)));
            if let Some(names) = names {
                records.push(Some(KeptIncr { path, len, mtime, names }));
            } else if fs::remove_file(&path).is_ok() {
                report.sessions_removed += 1;
                report.bytes_freed += len;
            }
        }

        let mut pack_refs = PackRefs::default();
        for rec in records.iter().flatten() { pack_refs.add(&rec.names, &pack_disk); }
        let mut total_pack_bytes = pack_refs.bytes();
        if total_pack_bytes > max_bytes {
            let (removed, freed_recs, _) = evict_incr_lru(&mut records, &mut pack_refs, &mut total_pack_bytes, incr_gc_target(max_bytes), false);
            report.sessions_removed += removed;
            report.bytes_freed += freed_recs;
        }

        let live_packs: std::collections::HashSet<&str> = records.iter().flatten().flat_map(|r| r.names.iter().map(String::as_str)).collect();
        for (name, (path, sz)) in pack_disk {
            if live_packs.contains(name.as_str()) {
                report.bytes_left += sz;
            } else if fs::remove_file(&path).is_ok() {
                report.packs_removed += 1;
                report.bytes_freed += sz;
            } else {
                report.bytes_left += sz;
            }
        }
        report.sessions_kept = records.iter().filter(|r| r.is_some()).count() as u64;
        self.prune_empty_incr_dirs();
        if let Ok(stamp) = self.open_control_file("incr.gc") { let _ = touch_file_now(&stamp); }
        Ok(Some(report))
    }

    fn auto_gc_time(&self) -> Option<SystemTime> {
        fs::symlink_metadata(self.root.join("gc.auto")).and_then(|md| md.modified()).ok()
    }

    pub fn auto_gc_due(&self) -> bool {
        if fs::symlink_metadata(&self.root).is_err_and(|e| e.kind() == io::ErrorKind::NotFound) { return false; }
        self.auto_gc_time().and_then(|t| SystemTime::now().duration_since(t).ok()).is_none_or(|age| age >= AUTO_GC_INTERVAL)
    }

    fn open_auto_gc_stamp(&self) -> io::Result<(fs::File, bool)> {
        let (path, what) = (self.root.join("gc.auto"), "the store's gc.auto");
        for _ in 0..3 {
            match self.open_private_file(&path, Create::No, what) {
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                opened => return opened.map(|file| (file, false)),
            }
            match self.open_private_file(&path, Create::New, what) {
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
                created => return created.map(|file| (file, true)),
            }
        }
        Err(io::Error::new(io::ErrorKind::WouldBlock, "gc.auto was created and removed concurrently"))
    }

    pub fn auto_gc_with_incr(&self, max: u64, incr_max_bytes: Option<u64>) -> io::Result<AutoGc> {
        if fs::symlink_metadata(&self.root).is_err_and(|e| e.kind() == io::ErrorKind::NotFound) {
            return Ok(AutoGc::WithinBudget);
        }
        if !self.auto_gc_due() { return Ok(AutoGc::NotDue); }
        let (stamp, created) = self.open_auto_gc_stamp()?;
        match stamp.try_lock() {
            Ok(()) => {}
            Err(fs::TryLockError::WouldBlock) => return Ok(AutoGc::NotDue),
            Err(fs::TryLockError::Error(e)) => return Err(e),
        }
        let stamp = FileLock(stamp);
        if !created && !self.auto_gc_due() { return Ok(AutoGc::NotDue); }
        stamp.set_modified(SystemTime::now())?;
        if self.status().bytes() <= max { return Ok(AutoGc::WithinBudget); }
        let opts = GcOpts { older_than: None, max_bytes: Some(auto_gc_target(max)), all: false };
        match self.collect(&opts, incr_max_bytes, Some(Duration::ZERO), true)? {
            CollectOutcome::Done(_) => Ok(AutoGc::Collected),
            CollectOutcome::Busy(_) => {
                stamp.set_modified(SystemTime::now().checked_sub(AUTO_GC_INTERVAL).unwrap_or(UNIX_EPOCH))?;
                Ok(AutoGc::Busy)
            }
        }
    }

    /// Compresses one cold unshared blob outside `gc.lock`, taking non-blocking `gc.lock` (and per-blob flock) only for the atomic commit.
    fn compress_cold_blob(&self, sha: &str, raw_path: &Path, raw_len: u64, now: SystemTime, cold_age: Duration, buf: &mut Vec<u8>) -> io::Result<Option<(PathBuf, u64)>> {
        if !valid_blob_id(sha) || !(MIN_COMPRESS_BLOB_BYTES..=MAX_COMPRESS_BLOB_BYTES).contains(&raw_len) {
            return Ok(None);
        }
        let zst_path = self.compressed_blob_path(sha);
        if self.check_parent(&zst_path).is_err() || fs::symlink_metadata(&zst_path).is_ok() { return Ok(None); }
        let Ok(mut blob_file) = open_regular(raw_path) else { return Ok(None) };
        let Some((blob_mtime, orig_id, priv_bytes)) = check_cold_unshared(raw_path, &blob_file, raw_len, now, cold_age, None) else {
            return Ok(None);
        };
        let mut tmp_guard = TempFileGuard::new(self.tmp_path());
        let Ok(tmp_file) = self.with_store_parent(&tmp_guard.path, || create_private_file(&tmp_guard.path)) else { return Ok(None) };
        let Ok((tmp_file, zst_len)) = compress_and_verify(&mut blob_file, tmp_file, sha, raw_len, buf) else { return Ok(None) };
        drop(blob_file);

        let baseline = priv_bytes.map_or(raw_len, |p| raw_len.min(p));
        if zst_len == 0 || zst_len.saturating_add(MIN_COMPRESS_SAVINGS_BYTES) > baseline || zst_len.saturating_mul(10) > baseline.saturating_mul(9) {
            return Ok(None);
        }
        let _ = tmp_file.set_modified(blob_mtime);
        drop(tmp_file);

        let Some(_gc_lock) = self.lock(true, false)? else { return Ok(None) };
        if fs::symlink_metadata(&zst_path).is_ok() { return Ok(None); }
        let Ok(commit_file) = open_regular(raw_path) else { return Ok(None) };
        #[cfg(unix)]
        let commit_file = {
            if commit_file.try_lock().is_err() { return Ok(None); }
            FileLock(commit_file)
        };
        if check_cold_unshared(raw_path, &commit_file, raw_len, now, cold_age, orig_id).is_none() {
            return Ok(None);
        }
        if self.with_store_parent(&zst_path, || fs::rename(&tmp_guard.path, &zst_path)).is_err() {
            return Ok(None);
        }
        tmp_guard.disarm();
        #[cfg(unix)]
        {
            let Some((orig_dev, orig_ino)) = orig_id else { unreachable!() };
            let still_unshared = commit_file.metadata().is_ok_and(|c| c.is_file() && c.nlink() == 1 && c.dev() == orig_dev && c.ino() == orig_ino)
                && fs::symlink_metadata(raw_path).is_ok_and(|c| c.dev() == orig_dev && c.ino() == orig_ino);
            if !still_unshared || fs::remove_file(raw_path).is_err() {
                let _ = fs::remove_file(&zst_path);
                return Ok(None);
            }
        }
        #[cfg(not(unix))]
        {
            drop(commit_file);
            if fs::remove_file(raw_path).is_err() {
                let _ = fs::remove_file(&zst_path);
                return Ok(None);
            }
        }
        Ok(Some((zst_path, zst_len)))
    }

    fn compress_cold_blobs_unlocked(&self, opts: &GcOpts, now: SystemTime, compress_stop_at_budget: bool, report: &mut GcReport) -> io::Result<()> {
        let mut blob_last_used: HashMap<String, SystemTime> = HashMap::new();
        let mut live_keys: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut non_blob_bytes: u64 = 0;

        for (path, len, mtime) in self.manifest_entries().filter_map(cache_file) {
            if opts.older_than.is_some_and(|limit| now.duration_since(mtime).unwrap_or(Duration::ZERO) >= limit) { continue; }
            let Some(m) = read_manifest_text(&path).ok().and_then(|s| Manifest::parse(&s)) else { continue };
            if compress_stop_at_budget {
                non_blob_bytes = non_blob_bytes.saturating_add(len);
                if let Some(k1) = unit_key(&path) { live_keys.insert(k1); }
                if let Some(ip) = self.unit_incr_path(&path)
                    && let Ok(md) = fs::symlink_metadata(&ip)
                    && md.is_file()
                    && read_incremental_text(&ip).ok().and_then(|s| IncrementalSession::parse(&s)).is_some()
                {
                    non_blob_bytes = non_blob_bytes.saturating_add(md.len());
                }
            }
            for sha in m.into_blob_ids() {
                blob_last_used.entry(sha).and_modify(|t| { if mtime > *t { *t = mtime; } }).or_insert(mtime);
            }
        }
        if blob_last_used.is_empty() { return Ok(()); }

        if compress_stop_at_budget {
            let not_expired = |mtime| !opts.older_than.is_some_and(|limit| now.duration_since(mtime).unwrap_or(Duration::ZERO) >= limit);
            for (_, len, mtime) in self.lto_objects().filter_map(cache_file) {
                if not_expired(mtime) { non_blob_bytes = non_blob_bytes.saturating_add(len); }
            }
            for entry in root_entries(&self.quarantine_dir()) {
                if let Ok(md) = fs::symlink_metadata(entry.path()) && md.is_file() && not_expired(md.modified().unwrap_or(UNIX_EPOCH)) {
                    non_blob_bytes = non_blob_bytes.saturating_add(md.len());
                }
            }
            for record in self.key_entries() {
                if let (Ok(k1), Some(len)) = (record.file_name().into_string(), record_size(&record)) && live_keys.contains(&k1) {
                    non_blob_bytes = non_blob_bytes.saturating_add(len);
                }
            }
        }

        #[derive(Default)]
        struct ScanBlob { raw: Option<(PathBuf, u64, SystemTime)>, zst_len: Option<u64> }
        let mut scanned: HashMap<String, ScanBlob> = HashMap::new();
        for (path, len, mtime) in self.all_blobs().filter_map(cache_file) {
            match parse_blob_path(&path) {
                Some((false, sha)) if blob_last_used.contains_key(&sha) => scanned.entry(sha).or_default().raw = Some((path, len, mtime)),
                Some((true, sha)) if blob_last_used.contains_key(&sha) => scanned.entry(sha).or_default().zst_len = Some(len),
                _ => {}
            }
        }
        let mut current_total = if compress_stop_at_budget {
            scanned.values().map(|e| e.raw.as_ref().map_or_else(|| e.zst_len.unwrap_or(0), |r| r.1)).sum::<u64>().saturating_add(non_blob_bytes)
        } else {
            u64::MAX
        };
        if compress_stop_at_budget && opts.max_bytes.is_some_and(|max| current_total <= max) { return Ok(()); }

        let mut candidates: Vec<(SystemTime, String, PathBuf, u64)> = scanned.into_iter().filter_map(|(sha, e)| {
            let (path, len, blob_mtime) = e.raw?;
            if e.zst_len.is_some() || !(MIN_COMPRESS_BLOB_BYTES..=MAX_COMPRESS_BLOB_BYTES).contains(&len) { return None; }
            let last_used = blob_last_used.get(&sha).copied().unwrap_or(blob_mtime);
            (now.duration_since(last_used).is_ok_and(|a| a >= COLD_BLOB_AGE)
                && now.duration_since(blob_mtime).is_ok_and(|a| a >= COLD_BLOB_AGE))
                .then_some((last_used, sha, path, len))
        }).collect();
        candidates.sort_by_key(|(last_used, _, _, _)| *last_used);

        let mut scratch = Vec::new();
        for (_, sha, path, raw_len) in candidates {
            if compress_stop_at_budget && opts.max_bytes.is_some_and(|max| current_total <= max) { break; }
            if let Some((_, zst_len)) = self.compress_cold_blob(&sha, &path, raw_len, now, COLD_BLOB_AGE, &mut scratch)? {
                let saved = raw_len.saturating_sub(zst_len);
                report.blobs_compressed += 1;
                report.bytes_compressed_saved += saved;
                current_total = current_total.saturating_sub(saved);
            }
        }
        Ok(())
    }

    fn gc_lock(&self, timeout: Option<Duration>) -> io::Result<Option<FileLock>> {
        match timeout {
            Some(t) => try_lock_bounded(self.open_control_file("gc.lock")?, t),
            None => self.lock(true, true),
        }
    }

    fn incr_gc_lock(&self, timeout: Option<Duration>) -> io::Result<Option<FileLock>> {
        match timeout {
            Some(t) => try_lock_bounded(self.open_control_file("incr.lock")?, t),
            None => self.incr_lock(true, true),
        }
    }

    fn collect(&self, opts: &GcOpts, incr_max_bytes: Option<u64>, mut lock_timeout: Option<Duration>, compress_stop_at_budget: bool) -> io::Result<CollectOutcome> {
        let (now, mut report) = (SystemTime::now(), GcReport::default());
        self.check_dirs(&self.root)?;
        if fs::symlink_metadata(&self.root).is_err_and(|e| e.kind() == io::ErrorKind::NotFound) {
            return Ok(CollectOutcome::Done(report));
        }
        if !opts.all && opts.max_bytes != Some(0) {
            if let Some(timeout) = lock_timeout {
                let started = Instant::now();
                if self.gc_lock(lock_timeout)?.is_none() { return Ok(CollectOutcome::Busy("gc.lock")); }
                lock_timeout = Some(timeout.saturating_sub(started.elapsed()));
            }
            self.compress_cold_blobs_unlocked(opts, now, compress_stop_at_budget, &mut report)?;
        }
        // Fixed lock order: `v2/gc.lock` -> `v2/incr.lock` (never reversed).
        let gc_started = Instant::now();
        let Some(_lock) = self.gc_lock(lock_timeout)? else { return Ok(CollectOutcome::Busy("gc.lock")) };
        let incr_timeout = lock_timeout.map(|t| t.saturating_sub(gc_started.elapsed()));
        let Some(_incr_lock) = self.incr_gc_lock(incr_timeout)? else { return Ok(CollectOutcome::Busy("incr.lock")) };

        let remove_unit_incr = |unit_path: &Path, report: &mut GcReport| {
            if let Some(ip) = self.unit_incr_path(unit_path) && let Ok(md) = fs::symlink_metadata(&ip) && md.is_file() && fs::remove_file(&ip).is_ok() {
                report.bytes_freed += md.len();
            }
        };
        let mut kept: Vec<KeptUnit> = Vec::new();
        for (path, len, mtime) in self.all_manifest_entries()? {
            let expired = opts.all || opts.older_than.is_some_and(|l| now.duration_since(mtime).unwrap_or(Duration::ZERO) >= l);
            if expired && fs::remove_file(&path).is_ok() {
                report.units_removed += 1;
                report.bytes_freed += len;
                remove_unit_incr(&path, &mut report);
                continue;
            }
            if let Some(m) = read_manifest_text(&path).ok().and_then(|s| Manifest::parse(&s)) {
                let (final_link, blobs, mut incr) = (m.final_link, m.into_blob_ids(), None);
                if let Some(ip) = self.unit_incr_path(&path) {
                    match fs::symlink_metadata(&ip) {
                        Ok(md) if md.is_file() => {
                            let (ilen, imtime) = (md.len(), md.modified().unwrap_or(UNIX_EPOCH));
                            if let Some(inc) = read_incremental_text(&ip).ok().and_then(|s| IncrementalSession::parse(&s)) {
                                report.bytes_left += ilen;
                                incr = Some(KeptIncr { path: ip, len: ilen, mtime: imtime, names: inc.pack_names() });
                            } else {
                                match fs::remove_file(&ip) {
                                    Ok(()) => report.bytes_freed += ilen,
                                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                                    Err(e) => return Err(io::Error::new(e.kind(), format!("cannot read or remove the incremental record {}: {e}", ip.display()))),
                                }
                            }
                        }
                        Ok(_) => {}
                        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                        Err(e) => return Err(io::Error::new(e.kind(), format!("cannot read the incremental record {}: {e}", ip.display()))),
                    }
                }
                kept.push(KeptUnit { path, mtime, final_link, len, incr, blobs });
                report.bytes_left += len;
            } else {
                match fs::remove_file(&path) {
                    Ok(()) => { report.units_removed += 1; report.bytes_freed += len; remove_unit_incr(&path, &mut report); }
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => return Err(io::Error::new(e.kind(), format!("cannot read or remove the manifest {}: {e}", path.display()))),
                }
            }
        }

        let mut objects = Vec::new();
        for (path, len, mtime) in self.lto_objects().filter_map(cache_file) {
            if (opts.all || opts.older_than.is_some_and(|l| now.duration_since(mtime).unwrap_or(Duration::ZERO) >= l)) && fs::remove_file(&path).is_ok() {
                report.blobs_removed += 1;
                report.bytes_freed += len;
            } else {
                report.bytes_left += len;
                objects.push((path, len, mtime, true));
            }
        }
        for entry in root_entries(&self.quarantine_dir()) {
            let path = entry.path();
            let Ok(md) = fs::symlink_metadata(&path) else { continue };
            let (mtime, len) = (md.modified().unwrap_or(UNIX_EPOCH), if md.is_file() { md.len() } else { 0 });
            if opts.all || opts.older_than.is_some_and(|l| now.duration_since(mtime).unwrap_or(Duration::ZERO) >= l) {
                if (if md.is_dir() { fs::remove_dir_all(&path) } else { fs::remove_file(&path) }).is_ok() {
                    report.bytes_freed += len;
                    continue;
                }
            }
            if md.is_file() {
                report.bytes_left += len;
                objects.push((path, len, mtime, false));
            }
        }

        let referenced_packs: std::collections::HashSet<&str> = kept.iter().filter_map(|u| u.incr.as_ref()).flat_map(|i| i.names.iter().map(String::as_str)).collect();
        let mut incr_pack_map: HashMap<String, (PathBuf, u64)> = HashMap::new();
        for (path, len, _) in self.incr_pack_entries().filter_map(cache_file) {
            match pack_name(&path) {
                Some(name) if referenced_packs.contains(name.as_str()) => { incr_pack_map.insert(name, (path, len)); }
                _ => if fs::remove_file(&path).is_ok() { report.bytes_freed += len; } else { report.bytes_left += len; },
            }
        }
        drop(referenced_packs);
        for unit in &mut kept {
            if let Some(inc) = &unit.incr && inc.names.iter().any(|id| !incr_pack_map.contains_key(id)) {
                if fs::remove_file(&inc.path).is_ok() {
                    report.bytes_left = report.bytes_left.saturating_sub(inc.len);
                    report.bytes_freed += inc.len;
                }
                unit.incr = None;
            }
        }
        let mut pack_refs = PackRefs::default();
        for inc in kept.iter().filter_map(|u| u.incr.as_ref()) { pack_refs.add(&inc.names, &incr_pack_map); }
        let mut total_pack_bytes = pack_refs.bytes();
        let incr_cap = if opts.all || opts.max_bytes == Some(0) { 0 } else { incr_max_bytes.unwrap_or(DEFAULT_INCR_MAX_BYTES) };
        if total_pack_bytes > incr_cap {
            evict_unit_incrs(&mut kept, &mut pack_refs, &mut total_pack_bytes, incr_gc_target(incr_cap), false, &mut report);
        }

        #[derive(Default)]
        struct BlobDiskEntry { raw: Option<(PathBuf, u64)>, zst: Option<(PathBuf, u64)> }
        impl BlobDiskEntry {
            fn total_bytes(&self) -> u64 { self.raw.as_ref().map_or(0, |r| r.1) + self.zst.as_ref().map_or(0, |z| z.1) }
        }
        let referenced_blobs: std::collections::HashSet<&str> = kept.iter().flat_map(|u| u.blobs.iter().map(String::as_str)).collect();
        let mut blob_map: HashMap<String, BlobDiskEntry> = HashMap::new();
        for (path, len, _) in self.all_blobs().filter_map(cache_file) {
            match parse_blob_path(&path) {
                Some((false, sha)) if referenced_blobs.contains(sha.as_str()) => blob_map.entry(sha).or_default().raw = Some((path, len)),
                Some((true, sha)) if referenced_blobs.contains(sha.as_str()) => blob_map.entry(sha).or_default().zst = Some((path, len)),
                _ => if fs::remove_file(&path).is_ok() { report.blobs_removed += 1; report.bytes_freed += len; } else { report.bytes_left += len; },
            }
        }
        drop(referenced_blobs);
        for entry in blob_map.values_mut() {
            if entry.raw.is_some() && let Some((zp, zl)) = entry.zst.as_ref() && fs::remove_file(zp).is_ok() {
                report.blobs_removed += 1;
                report.bytes_freed += *zl;
                entry.zst = None;
            }
        }

        let mut records: HashMap<String, u64> = HashMap::new();
        if opts.max_bytes.is_some() {
            for record in self.key_entries() {
                if let (Ok(k1), Some(len)) = (record.file_name().into_string(), record_size(&record)) {
                    *records.entry(k1).or_default() += len;
                }
            }
        }
        if let Some(max) = opts.max_bytes {
            let mut refs: HashMap<String, (u64, u64)> = HashMap::new();
            let record_ref = |k1: &str| format!("keys/{k1}");
            for unit in &kept {
                for sha in &unit.blobs {
                    let size = blob_map.get(sha).map_or(0, BlobDiskEntry::total_bytes);
                    refs.entry(sha.clone()).or_insert((0, size)).0 += 1;
                }
                if let Some(k1) = unit_key(&unit.path) && let Some(&len) = records.get(&k1) {
                    refs.entry(record_ref(&k1)).or_insert((0, len)).0 += 1;
                }
            }
            let mut total = refs.values().map(|r| r.1).sum::<u64>() + total_pack_bytes + report.bytes_left;
            if total > max {
                evict_unit_incrs(&mut kept, &mut pack_refs, &mut total, max, true, &mut report);
            }
            objects.sort_by_key(|e| e.2);
            kept.sort_by_key(|e| (!e.final_link, e.mtime));
            let (mut objects, mut units) = (objects.into_iter().peekable(), std::mem::take(&mut kept).into_iter().peekable());
            while total > max {
                if objects.peek().is_some_and(|o| units.peek().is_none_or(|u| !u.final_link && o.2 <= u.mtime)) {
                    let (path, len, _, is_object) = objects.next().unwrap();
                    if fs::remove_file(&path).is_ok() {
                        total -= len;
                        report.bytes_left -= len;
                        report.blobs_removed += u64::from(is_object);
                        report.bytes_freed += len;
                    }
                    continue;
                }
                let Some(unit) = units.next() else { break };
                if fs::remove_file(&unit.path).is_err() { kept.push(unit); continue; }
                total -= unit.len;
                report.bytes_left -= unit.len;
                report.bytes_freed += unit.len;
                if let Some(inc) = unit.incr && fs::remove_file(&inc.path).is_ok() {
                    total = total.saturating_sub(inc.len);
                    report.bytes_left = report.bytes_left.saturating_sub(inc.len);
                    report.bytes_freed += inc.len;
                    total = total.saturating_sub(pack_refs.release(&inc.names));
                }
                let record = unit_key(&unit.path).map(|k1| record_ref(&k1)).filter(|id| refs.contains_key(id));
                for sha in unit.blobs.into_iter().chain(record) {
                    let r = refs.get_mut(&sha).unwrap();
                    r.0 -= 1;
                    if r.0 == 0 { total -= r.1; }
                }
                report.units_removed += 1;
            }
            kept.extend(units);
        }
        report.units_kept = kept.len() as u64;

        let live_incr: std::collections::HashSet<&Path> = kept.iter().filter_map(|u| u.incr.as_ref().map(|i| i.path.as_path())).collect();
        for (path, len, _) in self.incr_entries().filter_map(cache_file) {
            if !live_incr.contains(path.as_path()) && fs::remove_file(&path).is_ok() { report.bytes_freed += len; }
        }
        let live_packs: std::collections::HashSet<&str> = kept.iter().filter_map(|u| u.incr.as_ref()).flat_map(|i| i.names.iter().map(String::as_str)).collect();
        for (name, (path, len)) in incr_pack_map {
            if live_packs.contains(name.as_str()) { report.bytes_left += len; }
            else if fs::remove_file(&path).is_ok() { report.bytes_freed += len; }
            else { report.bytes_left += len; }
        }
        let live: std::collections::HashSet<&str> = kept.iter().flat_map(|u| u.blobs.iter().map(String::as_str)).collect();
        for (sha, entry) in blob_map {
            let is_live = live.contains(sha.as_str());
            for (path, len) in entry.raw.into_iter().chain(entry.zst) {
                if is_live { report.bytes_left += len; }
                else if fs::remove_file(&path).is_ok() { report.blobs_removed += 1; report.bytes_freed += len; }
                else { report.bytes_left += len; }
            }
        }
        for unit in shard_entries(&self.root.join("units")).filter(is_directory) { let _ = fs::remove_dir(unit.path()); }
        self.prune_empty_incr_dirs();

        let live_keys: std::collections::HashSet<String> = kept.iter().filter_map(|u| unit_key(&u.path)).collect();
        for package in root_entries(&self.root.join("keys")).into_iter().filter(is_directory) {
            for record in read_dir_entries(&package.path()) {
                let (name, len) = (record.file_name().into_string().unwrap_or_default(), record_size(&record).unwrap_or(0));
                if live_keys.contains(&name) { report.bytes_left += len; }
                else if fs::remove_file(record.path()).is_ok() { report.bytes_freed += len; }
                else { report.bytes_left += len; }
            }
            let _ = fs::remove_dir(package.path());
        }
        for shard in root_entries(&self.root.join("direct")).into_iter().filter(is_directory) {
            for record in read_dir_entries(&shard.path()) {
                let (path, len) = (record.path(), record_size(&record).unwrap_or(0));
                let keep = !opts.all && record.file_type().is_ok_and(|t| t.is_file())
                    && read_manifest_text(&path).ok().is_some_and(|t| t.lines().any(|l| l.strip_prefix("obj\t").is_some_and(|k| live_keys.contains(k))));
                if keep { report.bytes_left += len; }
                else if fs::remove_file(&path).is_ok() { report.bytes_freed += len; }
                else { report.bytes_left += len; }
            }
            let _ = fs::remove_dir(shard.path());
        }
        for entry in root_entries(&self.root.join("tmp")) {
            if !is_recent_unit_report(&entry, now) { let _ = fs::remove_file(entry.path()); }
        }
        for dir in root_entries(&self.lto_dir()).into_iter().filter(is_directory) {
            let dir = dir.path();
            for entry in read_dir_entries(&dir) {
                let path = entry.path();
                if path.extension().is_some_and(|ext| ext == "o") { continue; }
                let age = fs::metadata(&path).and_then(|m| m.modified()).map_or(Duration::ZERO, |t| now.duration_since(t).unwrap_or(Duration::ZERO));
                if opts.all || opts.older_than.is_some_and(|limit| age >= limit) {
                    let len = fs::metadata(&path).map_or(0, |m| m.len());
                    if fs::remove_file(&path).is_ok() { report.bytes_freed += len; }
                }
            }
            let _ = fs::remove_dir(&dir);
        }
        self.sweep_inflight();
        if opts.all {
            for d in ["quarantine", "direct", "incr", "incr-packs"] { let _ = fs::remove_dir(self.root.join(d)); }
            let _ = fs::remove_dir_all(self.root.join("llvm-only"));
            for f in ["incr.gc", "stats.log"] { let _ = fs::remove_file(self.root.join(f)); }
        }
        Ok(CollectOutcome::Done(report))
    }
}

fn check_cold_unshared(
    raw_path: &Path,
    file: &fs::File,
    raw_len: u64,
    now: SystemTime,
    cold_age: Duration,
    expected_id: Option<(u64, u64)>,
) -> Option<(SystemTime, Option<(u64, u64)>, Option<u64>)> {
    let md = file.metadata().ok()?;
    if !md.is_file() || md.len() != raw_len { return None; }
    let mtime = md.modified().unwrap_or(UNIX_EPOCH);
    if !now.duration_since(mtime).is_ok_and(|age| age >= cold_age) { return None; }
    #[cfg(unix)]
    {
        if md.nlink() != 1 || expected_id.is_some_and(|(d, i)| md.dev() != d || md.ino() != i) { return None; }
        let path_md = fs::symlink_metadata(raw_path).ok()?;
        if path_md.dev() != md.dev() || path_md.ino() != md.ino() { return None; }
        let allocated = md.blocks().saturating_mul(512);
        let priv_bytes = private_size(raw_path);
        if priv_bytes.is_some_and(|p| p == 0 || (allocated > 0 && p < allocated)) { return None; }
        Some((mtime, Some((md.dev(), md.ino())), priv_bytes))
    }
    #[cfg(not(unix))]
    {
        let _ = (raw_path, expected_id);
        Some((mtime, None, None))
    }
}

fn unit_key(unit_path: &Path) -> Option<String> {
    unit_path.parent()?.file_name()?.to_str().filter(|k1| valid_blob_id(k1)).map(str::to_owned)
}

struct KeptUnit {
    path: PathBuf,
    mtime: SystemTime,
    final_link: bool,
    len: u64,
    incr: Option<KeptIncr>,
    blobs: Vec<String>,
}

struct KeptIncr {
    path: PathBuf,
    len: u64,
    mtime: SystemTime,
    names: Vec<String>,
}

fn evict_unit_incrs(kept: &mut [KeptUnit], pack_refs: &mut PackRefs, budget: &mut u64, target: u64, count_record_len: bool, report: &mut GcReport) {
    let mut slots: Vec<Option<KeptIncr>> = kept.iter_mut().map(|u| u.incr.take()).collect();
    let (_, freed_recs, _) = evict_incr_lru(&mut slots, pack_refs, budget, target, count_record_len);
    for (u, inc) in kept.iter_mut().zip(slots) { u.incr = inc; }
    report.bytes_left = report.bytes_left.saturating_sub(freed_recs);
    report.bytes_freed += freed_recs;
}

fn evict_incr_lru(slots: &mut [Option<KeptIncr>], pack_refs: &mut PackRefs, budget_bytes: &mut u64, target: u64, count_record_len: bool) -> (u64, u64, u64) {
    let mut order: Vec<(usize, SystemTime, PathBuf)> = slots.iter().enumerate()
        .filter_map(|(i, s)| s.as_ref().filter(|inc| !inc.names.is_empty()).map(|inc| (i, inc.mtime, inc.path.clone())))
        .collect();
    order.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.2.cmp(&b.2)));
    let (mut removed, mut freed_recs, mut released_packs) = (0u64, 0u64, 0u64);
    for (idx, _, _) in order {
        if *budget_bytes <= target { break; }
        if let Some(inc) = slots[idx].take() {
            if fs::remove_file(&inc.path).is_ok() {
                removed += 1;
                freed_recs += inc.len;
                let pack_freed = pack_refs.release(&inc.names);
                released_packs += pack_freed;
                if count_record_len { *budget_bytes = budget_bytes.saturating_sub(inc.len); }
                *budget_bytes = budget_bytes.saturating_sub(pack_freed);
            } else {
                slots[idx] = Some(inc);
            }
        }
    }
    (removed, freed_recs, released_packs)
}

fn read_dir_entries(dir: &Path) -> Vec<fs::DirEntry> {
    fs::read_dir(dir).map(|rd| rd.flatten().collect()).unwrap_or_default()
}

fn list_dir(dir: &Path) -> io::Result<Vec<fs::DirEntry>> { fs::read_dir(dir)?.collect() }

fn is_real_dir(path: &Path) -> bool { fs::symlink_metadata(path).is_ok_and(|md| md.is_dir()) }

fn root_entries(dir: &Path) -> Vec<fs::DirEntry> {
    if is_real_dir(dir) { read_dir_entries(dir) } else { Vec::new() }
}

fn is_directory(entry: &fs::DirEntry) -> bool { entry.file_type().is_ok_and(|t| t.is_dir()) }

const UNIT_REPORT_GRACE: Duration = Duration::from_secs(60 * 60);

fn is_recent_unit_report(entry: &fs::DirEntry, now: SystemTime) -> bool {
    let name = entry.file_name();
    let Some(name) = name.to_str() else { return false };
    name.starts_with("unit-") && name.ends_with(".report")
        && entry.metadata().is_ok_and(|md| md.is_file() && md.modified().is_ok_and(|t| now.duration_since(t).unwrap_or(Duration::ZERO) < UNIT_REPORT_GRACE))
}

fn child_entries(entry: fs::DirEntry) -> Vec<fs::DirEntry> {
    if is_directory(&entry) { read_dir_entries(&entry.path()) } else { Vec::new() }
}

fn shard_entries(root: &Path) -> impl Iterator<Item = fs::DirEntry> + use<> {
    root_entries(root).into_iter().flat_map(child_entries)
}

fn entry_size(entry: &fs::DirEntry) -> Option<u64> {
    let md = entry.metadata().ok()?;
    let md = if md.is_symlink() { fs::metadata(entry.path()).ok()? } else { md };
    md.is_file().then_some(md.len())
}

fn record_size(entry: &fs::DirEntry) -> Option<u64> {
    let md = entry.metadata().ok()?;
    md.is_file().then_some(md.len())
}

fn cache_file(entry: fs::DirEntry) -> Option<(PathBuf, u64, SystemTime)> {
    let path = entry.path();
    let md = fs::metadata(&path).ok()?;
    md.is_file().then(|| (path, md.len(), md.modified().unwrap_or(UNIX_EPOCH)))
}

pub fn forge_home() -> PathBuf {
    if let Some(h) = std::env::var_os("FORGE_HOME") { return PathBuf::from(h); }
    std::env::home_dir().unwrap_or_else(std::env::temp_dir).join(".forge")
}

#[derive(Default, Debug)]
pub struct Status {
    pub units: u64,
    pub manifest_bytes: u64,
    pub blobs: u64,
    pub blob_bytes: u64,
    pub compressed_blobs: u64,
    pub compressed_blob_bytes: u64,
    pub incr_sessions: u64,
    pub incr_bytes: u64,
    pub quarantine_bytes: u64,
    pub hits: u64,
    pub hit_bytes_cloned: u64,
    pub hit_bytes_hardlinked: u64,
    pub hit_bytes_copied: u64,
    pub hit_ms: u64,
    pub puts: u64,
    pub put_bytes_cloned: u64,
    pub s3_hits: u64,
    pub s3_hit_bytes: u64,
    pub s3_misses: u64,
    pub s3_puts: u64,
    pub s3_put_bytes: u64,
    pub s3_errors: u64,
    pub backend_reuses: u64,
}

impl Status {
    pub fn bytes(&self) -> u64 { self.manifest_bytes + self.blob_bytes + self.incr_bytes + self.quarantine_bytes }
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct IncrGcReport {
    pub sessions_removed: u64,
    pub sessions_kept: u64,
    pub packs_removed: u64,
    pub bytes_freed: u64,
    pub bytes_left: u64,
}

pub const AUTO_GC_INTERVAL: Duration = Duration::from_secs(5 * 60);

pub fn auto_gc_target(max: u64) -> u64 { max - max / 10 }

enum CollectOutcome {
    Done(GcReport),
    Busy(&'static str),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PromoteResult {
    Promoted,
    GcBusy,
    NotFound,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Create {
    No,
    IfMissing,
    New,
}

#[derive(Debug, PartialEq, Eq)]
pub enum AutoGc {
    NotDue,
    WithinBudget,
    Busy,
    Collected,
}

pub struct GcOpts {
    pub older_than: Option<Duration>,
    pub max_bytes: Option<u64>,
    pub all: bool,
}

#[derive(Default, Debug)]
pub struct VerifyReport {
    pub blobs_ok: u64,
    pub blobs_bad: u64,
    pub units_ok: u64,
    pub units_bad: u64,
    pub quarantined: u64,
    pub vanished: u64,
    pub not_moved: u64,
    pub problems: Vec<String>,
}

#[derive(Default, Debug)]
pub struct GcReport {
    pub units_removed: u64,
    pub units_kept: u64,
    pub blobs_removed: u64,
    pub blobs_compressed: u64,
    pub bytes_freed: u64,
    pub bytes_compressed_saved: u64,
    pub bytes_left: u64,
}

pub fn human(bytes: u64) -> String {
    let b = bytes as f64;
    let prints_full_unit = |v: f64| format!("{v:.1}") == "1000.0";
    if b >= 1e9 || prints_full_unit(b / 1e6) {
        format!("{:.2} GB", b / 1e9)
    } else if b >= 1e6 || prints_full_unit(b / 1e3) {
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
    use std::collections::BTreeSet;
    use std::sync::{Arc, Barrier, mpsc};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(name: &str) -> Self { Self(test_dir(name)) }
    }

    impl std::ops::Deref for TempDir {
        type Target = Path;
        fn deref(&self) -> &Path { &self.0 }
    }

    impl Drop for TempDir {
        fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
    }

    fn k(ch: char) -> String { ch.to_string().repeat(64) }
    fn hex_key(n: u64) -> String { format!("{n:064x}") }

    fn gc(store: &Store, opts: &GcOpts) -> io::Result<GcReport> {
        store.gc_with_incr_budget(opts, DEFAULT_INCR_MAX_BYTES)
    }

    fn try_gc(store: &Store, opts: &GcOpts) -> io::Result<Option<GcReport>> {
        match store.collect(opts, None, Some(Duration::ZERO), false)? {
            CollectOutcome::Done(r) => Ok(Some(r)),
            CollectOutcome::Busy(_) => Ok(None),
        }
    }

    fn auto_gc(store: &Store, max: u64) -> io::Result<AutoGc> {
        store.auto_gc_with_incr(max, None)
    }

    fn ingest(store: &Store, file: &Path, sha: &str) -> io::Result<Method> {
        store.ingest_file_with_policy(file, sha, IngestPolicy::NoHardlink, None)
    }

    fn stage(store: &Store, output: &Output, dest: PathBuf) -> io::Result<StagedOutput> {
        store.stage_output_with_policy(output, dest, &mut Vec::new(), RestorePolicy::AllowSharedHardlink, None)
    }

    fn materialize(store: &Store, sha: &str, dest: &Path, exec: bool) -> io::Result<Method> {
        let size = fs::metadata(store.blob_path(sha))?.len();
        let output = Output { rel: String::new(), sha: sha.to_owned(), size, exec };
        stage(store, &output, dest.to_owned())?.publish().map(|(_, method)| method)
    }

    fn set_mtime(path: &Path, time: SystemTime) {
        #[cfg(unix)]
        {
            let orig_mode = fs::symlink_metadata(path).unwrap().permissions().mode() & 0o777;
            if orig_mode & 0o200 == 0 {
                fs::set_permissions(path, fs::Permissions::from_mode(orig_mode | 0o200)).unwrap();
                fs::File::options().write(true).open(path).unwrap().set_modified(time).unwrap();
                fs::set_permissions(path, fs::Permissions::from_mode(orig_mode)).unwrap();
                return;
            }
        }
        fs::File::options().write(true).open(path).unwrap().set_modified(time).unwrap();
    }

    fn rerun_with(name: &str, env: &[(&str, &OsStr)], remove: &[&str], cwd: Option<&Path>) -> std::process::Output {
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args([name, "--exact", "--test-threads=1", "--nocapture"]);
        if let Some(dir) = cwd { cmd.current_dir(dir); }
        for key in remove { cmd.env_remove(key); }
        for (key, val) in env { cmd.env(key, val); }
        let out = cmd.output().unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success() && stdout.contains("1 passed"), "{stdout}{}", String::from_utf8_lossy(&out.stderr));
        out
    }

    fn put(store: &Store, dir: &Path, k1: &str, k2: &str, name: &str, content: &[u8]) -> Manifest {
        let file = dir.join(name);
        fs::write(&file, content).unwrap();
        let sha = hash::hex_of(content);
        ingest(store, &file, &sha).unwrap();
        let m = Manifest {
            crate_name: name.to_string(),
            created: now_secs(),
            compile_ms: 12,
            final_link: false,
            inputs: vec![("src/a b.rs".into(), hash::hex_of(b"x"))],
            env: vec![("A".into(), Some("tab\there\\n".into())), ("B".into(), None)],
            outputs: vec![Output { rel: name.to_string(), sha, size: content.len() as u64, exec: false }],
            depinfo: None,
            stderr: store.ingest_bytes(b"warning\n").unwrap(),
            stdout: String::new(),
        };
        store.write_manifest(k1, k2, &m).unwrap();
        m
    }

    pub(super) fn put_bytes_unit(store: &Store, k1: &str, k2: &str, rel: &str, content: &[u8]) -> (PathBuf, String) {
        let sha = store.ingest_bytes(content).unwrap();
        let m = Manifest {
            crate_name: rel.to_string(),
            created: now_secs(),
            compile_ms: 15,
            final_link: false,
            inputs: vec![("src/lib.rs".into(), hash::hex_of(b"src"))],
            env: vec![],
            outputs: vec![Output { rel: rel.to_string(), sha: sha.clone(), size: content.len() as u64, exec: false }],
            depinfo: None,
            stderr: store.ingest_replay(b"").unwrap(),
            stdout: String::new(),
        };
        store.write_manifest(k1, k2, &m).unwrap();
        (store.unit_manifest_path(k1, k2), sha)
    }

    pub(super) fn incompressible_bytes(len: usize, seed: u64) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        let mut s = seed;
        while out.len() < len {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let mixed = (s ^ (s >> 33)).wrapping_mul(0xff51afd7ed558ccd);
            out.extend_from_slice(&mixed.to_le_bytes());
        }
        out.truncate(len);
        out
    }

    fn write_incr_pack(store: &Store, dir: &Path, k1: &str, k2: &str, name: &str, bytes: &[u8]) -> IncrementalSession {
        let p = dir.join(format!("{name}-dep.bin"));
        fs::write(&p, bytes).unwrap();
        let staged = store
            .stage_incremental_pack(k1, &format!("{name}-1abc"), "s-1000-2000-abcdef", &[("dep-graph.bin".into(), p, bytes.len() as u64)], 16 << 20, 0, |_| false)
            .unwrap()
            .unwrap();
        assert!(store.write_incremental_pack(k1, k2, staged).unwrap());
        store.read_incremental(k1, k2).unwrap()
    }

    fn zstd_compress_raw(raw: &[u8]) -> Vec<u8> {
        let mut enc = zstd::stream::write::Encoder::new(Vec::new(), INCR_ZSTD_LEVEL).unwrap();
        enc.write_all(raw).unwrap();
        enc.finish().unwrap()
    }

    #[cfg(unix)]
    fn mkfifo(path: &Path) {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt as _;
        let c = CString::new(path.as_os_str().as_bytes()).unwrap();
        // SAFETY: `c` is a valid NUL-terminated path.
        assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o600) }, 0);
    }

    #[cfg(any(target_os = "linux", windows))]
    fn xorshift_bytes(len: usize, seed: u64) -> Vec<u8> {
        let mut x = seed | 1;
        (0..len).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x as u8 }).collect()
    }

    #[cfg(target_os = "linux")]
    const BTRFS: u32 = 0x9123_683E;
    #[cfg(target_os = "linux")]
    const TMPFS: u32 = 0x0102_1994;

    #[cfg(target_os = "linux")]
    fn fs_type(path: &Path) -> u32 {
        let c = CString::new(path.as_os_str().as_bytes()).unwrap();
        // SAFETY: `statfs` is plain data and the path is NUL-terminated.
        let mut st: libc::statfs = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { libc::statfs(c.as_ptr(), &mut st) }, 0);
        st.f_type as u32
    }

    #[cfg(target_os = "linux")]
    fn expect_clone(dir: &Path) -> Option<bool> {
        match fs_type(dir) { BTRFS => Some(true), TMPFS => Some(false), _ => None }
    }

    #[cfg(target_os = "linux")]
    fn allocated(path: &Path) -> u64 { fs::symlink_metadata(path).unwrap().blocks() * 512 }

    #[cfg(windows)]
    fn block_clone_dir(name: &str) -> Option<PathBuf> {
        let root = PathBuf::from(std::env::var_os("FORGE_TEST_BLOCK_CLONE_DIR")?);
        let dir = root.join(format!("forge-tool-test-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        assert!(block_clone::path_volume(&dir).is_some_and(|(_, shares)| shares), "{} cannot share blocks", dir.display());
        Some(dir)
    }

    #[test]
    fn manifest_keys_replay_and_dedup() {
        let dir = TempDir::new("manifest-keys-replay");
        let store = Store::open(&dir.join("store")).unwrap();
        let (ka, kb, kc) = (k('a'), k('b'), k('c'));

        // Manifest round-trip, multiline env, escaping wire format, and malformed rejections.
        let chars = "path/é\\n\n\t\rname";
        assert_eq!(esc(chars), "path/é\\\\n\\n\\t\\rname");
        assert_eq!(unesc(&esc(chars)), chars);
        assert!(matches!(esc("src/lib.rs"), Cow::Borrowed(_)));

        let m = put(&store, &dir, &ka, &kb, "libx.rlib", b"hello");
        assert_eq!(Manifest::parse(&m.to_text()), Some(m.clone()));
        let mut multiline = m.clone();
        multiline.env.push(("STAMP".into(), Some("part\\\nend".into())));
        let ml_text = multiline.to_text();
        assert_eq!(Manifest::parse(&ml_text), Some(multiline));
        assert!(Manifest::parse(&ml_text.replace("env-multiline\t", "env\t")).is_none());
        assert_eq!(store.manifests(&ka).collect::<Vec<_>>(), vec![(store.unit_dir(&ka).join(&kb), m.clone())]);

        let text = m.to_text();
        let bad_utf8_len64 = format!("aé{}", "0".repeat(61));
        assert_eq!(bad_utf8_len64.len(), 64);
        for broken in [
            text[..text.len() - 5].to_string(),
            String::new(),
            text.replace(&m.outputs[0].sha, &bad_utf8_len64),
            text.replace(&m.stderr, &k('/')),
            text.replace("stdout\t\n", "stdout\tnot-a-digest\n"),
            text.replace(&m.stderr, &format!("lz4:{}:zzzzzzzz", k('d'))),
            text.replace(&m.stderr, &format!("lz4:{}:0123abcg", k('d'))),
            text.replace(&m.stderr, &format!("lz4:{}:aaaa:aaa", k('d'))),
        ] {
            assert_eq!(Manifest::parse(&broken), None, "{broken}");
        }
        let inline = store.ingest_replay(b"warning\n").unwrap();
        assert!(Manifest::parse(&text.replace(&m.stderr, &inline)).is_some());

        // `final-link` flag and legacy manifests without it.
        let (sha, stderr) = (hash::hex_of(b"program"), k('c'));
        let older = format!("forge-manifest\t2\ncrate\tapp\ncreated\t7\nms\t12\nin\t{sha}\tsrc/main.rs\nout\t{sha}\t7\t1\tapp-0123\nstderr\t{stderr}\nstdout\t\nend\n");
        let parsed = Manifest::parse(&older).unwrap();
        assert!(!parsed.final_link && parsed.to_text() == older);
        let marked = Manifest { final_link: true, ..parsed };
        let marked_text = marked.to_text();
        assert_eq!(marked_text, older.replace("ms\t12\n", "ms\t12\nfinal-link\n"));
        assert_eq!(Manifest::parse(&marked_text), Some(marked));
        assert!(Manifest::parse(&marked_text.replace("final-link\n", "final-link\t1\n")).is_none());

        // Keys and blob names must be lowercase 64-hex BLAKE3; changed-after-hash is refused.
        for bad in ["", "a", "..", "../../../../etc/passwd", "ab/../../x", &k('A'), &format!("{}/", "a".repeat(63))] {
            assert_eq!(store.write_manifest(bad, &kc, &m).unwrap_err().kind(), io::ErrorKind::InvalidInput, "{bad:?}");
            assert_eq!(store.write_manifest(&kc, bad, &m).unwrap_err().kind(), io::ErrorKind::InvalidInput, "{bad:?}");
            assert!(store.manifests(bad).next().is_none() && store.read_blob(bad).is_err() && ingest(&store, &dir.join("libx.rlib"), bad).is_err());
            assert!(store.blob_path(bad).starts_with(store.root.join("blobs/invalid")));
        }
        assert!(!dir.join("etc").exists() && !dir.join("x").exists());
        let stale = hash::hex_of(b"before");
        fs::write(dir.join("changed"), b"after").unwrap();
        assert_eq!(ingest(&store, &dir.join("changed"), &stale).unwrap_err().kind(), io::ErrorKind::InvalidData);
        assert!(!store.blob_path(&stale).exists());

        // Inline lz4 replay + legacy blobs + oversized fallback.
        let mut r = m.clone();
        assert_eq!(store.read_replay(&r.stderr).unwrap(), b"warning\n");
        let dep = "/path/to/src/lib.rs: /path/to/src/module.rs\n".repeat(1024);
        r.depinfo = Some(("crate.d".into(), store.ingest_replay(dep.as_bytes()).unwrap()));
        r.stderr = store.ingest_replay(b"").unwrap();
        r.stdout = store.ingest_replay(b"binary\0stdout\xff").unwrap();
        assert_eq!(Manifest::parse(&r.to_text()), Some(r.clone()));
        assert_eq!(r.clone().into_blob_ids(), [r.outputs[0].sha.clone()]);
        let dep_ref = &r.depinfo.as_ref().unwrap().1;
        assert_eq!(store.read_replay(dep_ref).unwrap(), dep.as_bytes());
        assert_eq!(store.read_replay(&r.stderr).unwrap(), b"");
        assert_eq!(store.read_replay(&r.stdout).unwrap(), b"binary\0stdout\xff");
        let (rsha, rhex) = inline_parts(dep_ref).unwrap();
        assert_eq!(store.read_replay(&format!("lz4:{rsha}:{}", rhex.to_ascii_uppercase())).unwrap(), dep.as_bytes());
        for bad in [format!("lz4:{rsha}:ffffffff00"), format!("lz4:{rsha}:zzzzzzzz"), format!("lz4:{rsha}:+1{}", &rhex[2..]), format!("lz4:{}:{rhex}", k('0'))] {
            assert!(store.read_replay(&bad).is_err(), "{bad}");
        }
        let large = vec![b'x'; MAX_INLINE + 1];
        let ext = store.ingest_replay(&large).unwrap();
        assert!(valid_blob_id(&ext) && store.read_replay(&ext).unwrap() == large);

        // Identical outputs dedup cleanly.
        let dstore = Store::open(&dir.join("dedup")).unwrap();
        put(&dstore, &dir, &ka, &k('1'), "one", b"same");
        put(&dstore, &dir, &kb, &k('2'), "two", b"same");
        let st = dstore.status();
        assert_eq!((st.units, st.blobs), (2, 2));
    }

    #[cfg(unix)]
    #[test]
    fn unix_private_perms_and_symlink_safety() {
        use std::os::unix::fs::symlink;
        let dir = TempDir::new("unix-private-symlinks");
        let mode = |p: &Path| fs::symlink_metadata(p).unwrap().permissions().mode() & 0o777;
        fs::set_permissions(&*dir, fs::Permissions::from_mode(0o755)).unwrap();
        let root = dir.join("home/store");
        let store = Store::open(&root).unwrap();
        assert_eq!(mode(&dir), 0o755);
        for d in [dir.join("home"), root.clone(), root.join("v2"), root.join("v2/blobs"), root.join("v2/units"), root.join("v2/tmp")] {
            assert_eq!(mode(&d), 0o700, "{}", d.display());
        }
        let (ka, kb, kc) = (k('a'), k('b'), k('c'));
        let m = put(&store, &dir, &ka, &kb, "lib", b"real bytes");
        let sha = m.outputs[0].sha.clone();
        let manifest = store.unit_dir(&ka).join(&kb);
        assert_eq!((mode(&manifest), mode(manifest.parent().unwrap()), mode(store.blob_path(&sha).parent().unwrap())), (0o600, 0o700, 0o700));
        store.log_stat("hit", 1, 1, Method::Copy);
        assert_eq!(mode(&root.join("v2/stats.log")), 0o600);

        // Entry-level symlinks (blob, manifest, squatted tmp) are never followed.
        let elsewhere = dir.join("elsewhere");
        fs::write(&elsewhere, b"real bytes").unwrap();
        let blob = store.blob_path(&sha);
        fs::remove_file(&blob).unwrap();
        symlink(&elsewhere, &blob).unwrap();
        assert_eq!(store.read_blob(&sha).unwrap_err().kind(), io::ErrorKind::InvalidData);
        assert!(materialize(&store, &sha, &dir.join("out"), false).is_err() && !dir.join("out").exists());
        ingest(&store, &dir.join("lib"), &sha).unwrap();
        assert!(fs::symlink_metadata(&blob).unwrap().is_file() && fs::read(&elsewhere).unwrap() == b"real bytes");

        let planted = dir.join("planted");
        fs::write(&planted, m.to_text()).unwrap();
        symlink(&planted, store.unit_dir(&ka).join(&kc)).unwrap();
        assert_eq!(store.manifests(&ka).count(), 1);
        let (victim, squatted) = (dir.join("victim"), dir.join("squatted"));
        fs::write(&victim, b"keep").unwrap();
        symlink(&victim, &squatted).unwrap();
        assert_eq!(copy_new(&elsewhere, &squatted).unwrap_err().kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(create_private_file(&squatted).unwrap_err().kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(fs::read(&victim).unwrap(), b"keep");

        // Directory-level symlinks (blob shard, unit shard, unit dir, tmp, quarantine, v2).
        let outside = dir.join("outside");
        fs::create_dir(&outside).unwrap();
        let empty = |d: &Path| fs::read_dir(d).unwrap().count() == 0;
        let relink = |d: &Path, name: &str| {
            let moved = outside.join(name);
            fs::rename(d, &moved).unwrap();
            symlink(&moved, d).unwrap();
            moved
        };

        let shard = store.blob_path(&sha).parent().unwrap().to_path_buf();
        let moved_blob = relink(&shard, "blob-shard");
        assert_eq!(store.read_blob(&sha).unwrap_err().kind(), io::ErrorKind::InvalidData);
        let out = Output { rel: String::new(), sha: sha.clone(), size: 10, exec: false };
        assert!(stage(&store, &out, dir.join("out")).is_err() && !dir.join("out").exists());
        assert!(ingest(&store, &dir.join("lib"), &sha).is_err());
        let before = fs::read_dir(&moved_blob).unwrap().count();
        let other_shard = store.blob_path(&hash::hex_of(b"other")).parent().unwrap().to_path_buf();
        if other_shard != shard {
            fs::create_dir(&other_shard).unwrap();
            let moved_other = relink(&other_shard, "other-shard");
            assert!(store.ingest_bytes(b"other").is_err() && empty(&moved_other));
        }
        assert_eq!(fs::read_dir(&moved_blob).unwrap().count(), before);

        let unit = store.unit_dir(&ka);
        let unit_shard = unit.parent().unwrap().to_path_buf();
        let moved_unit = relink(&unit_shard, "unit-shard");
        let kd = k('d');
        assert_eq!(store.manifests(&ka).count(), 0);
        assert!(store.write_manifest(&ka, &kd, &m).is_err() && !moved_unit.join(&ka).join(&kd).exists());
        fs::remove_file(&unit_shard).unwrap();
        fs::create_dir(&unit_shard).unwrap();
        symlink(moved_unit.join(&ka), &unit).unwrap();
        assert_eq!(store.manifests(&ka).count(), 0);
        assert!(store.write_manifest(&ka, &kc, &m).is_err());

        let moved_tmp = relink(&store.root.join("tmp"), "tmp");
        assert!(store.ingest_bytes(b"staged elsewhere?").is_err() && store.check_writable().is_err() && empty(&moved_tmp));

        let quarantine = outside.join("quarantine");
        fs::create_dir(&quarantine).unwrap();
        symlink(&quarantine, store.quarantine_dir()).unwrap();
        let stray = store.root.join("blobs/zz");
        fs::create_dir(&stray).unwrap();
        assert!(store.quarantine(&stray).is_err());
        let rep = store.verify(false);
        assert!(rep.quarantined == 0 && rep.not_moved > 0 && stray.exists() && empty(&quarantine), "{:?}", rep.problems);

        let other_root = dir.join("store2");
        fs::create_dir(&other_root).unwrap();
        symlink(&store.root, other_root.join("v2")).unwrap();
        let linked = Store::new(&other_root);
        assert!(linked.read_blob(&sha).is_err() && linked.manifests(&ka).count() == 0);
        assert!(linked.verify(true).problems.iter().any(|p| p.contains("not a directory of the store")));
    }

    #[cfg(unix)]
    #[test]
    fn unix_fifo_slots_never_hang() {
        use std::os::unix::fs::{OpenOptionsExt, symlink};
        let dir = TempDir::new("unix-fifos");
        let root = dir.join("store");
        let store = Store::open(&root).unwrap();
        let sha = store.ingest_bytes(b"fifo test").unwrap();
        let blob = store.blob_path(&sha);
        fs::remove_file(&blob).unwrap();
        let lock = store.root.join("gc.lock");
        let manifest = store.unit_dir(&k('a')).join(k('b'));
        let stats = store.root.join("stats.log");
        let (k_fifo, k_link) = (k('d'), k('e'));
        let inflight_fifo = store.inflight_lock_path(&k_fifo);
        let inflight_link = store.inflight_lock_path(&k_link);
        for p in [&manifest, &inflight_fifo, &inflight_link] { fs::create_dir_all(p.parent().unwrap()).unwrap(); }
        let fifos = [blob.clone(), lock.clone(), manifest.clone(), stats.clone(), inflight_fifo.clone()];
        for f in &fifos { mkfifo(f); }
        let outside = dir.join("outside.txt");
        fs::write(&outside, b"secret").unwrap();
        symlink(&outside, &inflight_link).unwrap();

        let (tx, rx) = mpsc::channel();
        let (out, copy) = (dir.join("out"), dir.join("copy"));
        let worker = {
            let (root, blob, manifest, out, copy, k_fifo, k_link) = (root.clone(), blob.clone(), manifest.clone(), out.clone(), copy.clone(), k_fifo.clone(), k_link.clone());
            std::thread::spawn(move || {
                let s = Store::new(&root);
                let output = Output { rel: String::new(), sha, size: 9, exec: false };
                let staged = stage(&s, &output, out).is_err();
                let opened = open_regular(&blob).unwrap_err().kind();
                let copied = copy_new(&blob, &copy).unwrap_err().kind();
                let locked = s.write_lock().unwrap_err().kind();
                s.touch(&manifest);
                s.log_stat("hit", 1, 1, Method::Copy);
                let st = s.status();
                let inf_fifo = s.try_inflight_lock(&k_fifo).unwrap_err().kind();
                let inf_link = s.try_inflight_lock(&k_link).unwrap_err().kind();
                tx.send((staged, opened, copied, locked, (st.hits, st.blobs), inf_fifo, inf_link)).unwrap();
            })
        };
        let res = rx.recv_timeout(Duration::from_secs(10));
        if res.is_err() {
            for f in &fifos {
                let _ = fs::File::options().read(true).custom_flags(libc::O_NONBLOCK).open(f);
                let _ = fs::File::options().write(true).custom_flags(libc::O_NONBLOCK).open(f);
            }
            panic!("FIFO in store hung");
        }
        worker.join().unwrap();
        let inv = io::ErrorKind::InvalidData;
        assert_eq!(res.unwrap(), (true, inv, inv, inv, (0, 0), inv, inv));
        assert!(!out.exists() && !copy.exists());

        // Regular manifests are still touched.
        let regular = store.unit_dir(&k('c')).join(k('f'));
        fs::create_dir_all(regular.parent().unwrap()).unwrap();
        fs::write(&regular, b"manifest").unwrap();
        set_mtime(&regular, UNIX_EPOCH);
        store.touch(&regular);
        assert!(fs::metadata(&regular).unwrap().modified().unwrap() > UNIX_EPOCH);
    }

    #[test]
    fn verify_quarantine_materialize_healing_and_concurrent_init() {
        let dir = TempDir::new("verify-materialize-heal");
        let mut store = Store::open(&dir.join("store")).unwrap();
        let (ka, kb, kc) = (k('a'), k('b'), k('c'));
        let good = put(&store, &dir, &ka, &k('1'), "good", b"good output");
        let bad = put(&store, &dir, &kb, &k('2'), "bad", b"bad output");
        put(&store, &dir, &kc, &k('3'), "garbled", b"garbled output");

        let clean = store.verify(true);
        assert!(clean.problems.is_empty() && (clean.blobs_ok, clean.units_ok) == (4, 3), "{:?}", clean.problems);

        // Unreadable blob shard on Unix reports `cannot be read` / `not_moved = 1`.
        #[cfg(unix)]
        if !running_as_root() {
            let ustore = Store::open(&dir.join("unreadable-store")).unwrap();
            let ug = put(&ustore, &dir, &ka, &k('1'), "ugood", b"good output");
            let shard = ustore.blob_path(&ug.outputs[0].sha).parent().unwrap().to_path_buf();
            fs::set_permissions(&shard, fs::Permissions::from_mode(0o000)).unwrap();
            for dry in [true, false] {
                let rep = ustore.verify(dry);
                assert!(rep.problems.iter().any(|p| p.contains("cannot be read")) && rep.not_moved == 1 && shard.exists(), "{:?}", rep.problems);
            }
            fs::set_permissions(&shard, fs::Permissions::from_mode(0o700)).unwrap();
        }

        // Same-size tampering, garbled manifest, stray shard, misplaced blob, symlink shard.
        let bad_blob = store.blob_path(&bad.outputs[0].sha);
        fs::write(&bad_blob, b"BAD OUTPUT").unwrap();
        let garbled = store.unit_dir(&kc).join(k('3'));
        fs::write(&garbled, "forge-manifest\t2\nout\tnope\n").unwrap();
        let stray = store.root.join("blobs/zz");
        fs::create_dir_all(&stray).unwrap();
        let misplaced = store.blob_path(&good.outputs[0].sha).with_file_name(k('f'));
        fs::write(&misplaced, b"x").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(dir.join("good"), store.root.join("units/ee")).unwrap();

        let dry = store.verify(true);
        assert_eq!((dry.blobs_bad, dry.units_bad, dry.quarantined), (1, 2, 0), "{:?}", dry.problems);
        assert_eq!(dry.problems.len(), if cfg!(unix) { 6 } else { 5 });
        let fixed = store.verify(false);
        assert_eq!(fixed.quarantined as usize, dry.problems.len());
        assert!(!bad_blob.exists() && !garbled.exists() && !stray.exists() && !misplaced.exists());
        assert!(store.manifests(&kb).next().is_none() && store.manifests(&ka).count() == 1);
        assert!(store.verify(true).problems.is_empty());
        assert_eq!(fs::read_dir(store.quarantine_dir()).unwrap().count(), dry.problems.len());
        gc(&store, &GcOpts { older_than: None, max_bytes: None, all: true }).unwrap();
        assert!(!store.quarantine_dir().exists());

        // `verify_reads` off vs on quarantining damaged blob, never healthy blob on size mismatch.
        let vsha = store.ingest_bytes(b"cached artifact").unwrap();
        let vblob = store.blob_path(&vsha);
        fs::write(&vblob, b"cached artifacT").unwrap();
        store.verify_reads = false;
        assert!(store.read_blob(&vsha).is_err() && vblob.exists());
        store.verify_reads = true;
        assert!(materialize(&store, &vsha, &dir.join("vout"), false).is_err() && !vblob.exists() && !dir.join("vout").exists());
        assert_eq!(fs::read_dir(store.quarantine_dir()).unwrap().count(), 1);
        let fine = store.ingest_bytes(b"fine").unwrap();
        assert!(stage(&store, &Output { rel: String::new(), sha: fine.clone(), size: 99, exec: false }, dir.join("vout")).is_err());
        assert_eq!(store.read_blob(&fine).unwrap(), b"fine");

        // Materialize isolation, fresh mtime, exec mode, missing blob, long paths + 255B names.
        let m = put(&store, &dir, &ka, &kb, "libx.rlib", b"compiled bytes");
        let dest = dir.join("project/target/deps/libx.rlib");
        fs::create_dir_all(dest.parent().unwrap()).unwrap();
        fs::write(&dest, b"stale").unwrap();
        let before = SystemTime::now() - Duration::from_secs(2);
        assert_ne!(materialize(&store, &m.outputs[0].sha, &dest, true).unwrap(), Method::Hardlink);
        assert_eq!(fs::read(&dest).unwrap(), b"compiled bytes");
        assert!(fs::metadata(&dest).unwrap().modified().unwrap() >= before);
        #[cfg(unix)]
        assert_eq!(fs::metadata(&dest).unwrap().permissions().mode() & 0o111, 0o111);
        fs::write(&dest, b"overwritten").unwrap();
        fs::write(dir.join("libx.rlib"), b"changed").unwrap();
        assert_eq!(store.read_blob(&m.outputs[0].sha).unwrap(), b"compiled bytes");
        assert!(materialize(&store, &k('0'), &dir.join("nope"), false).is_err() && !dir.join("nope").exists());

        let deep = dir.join("project".repeat(15)).join("worktree".repeat(16));
        let lstore = Store::open(&deep.join("store")).unwrap();
        let lsha = lstore.ingest_bytes(b"compiled artifact").unwrap();
        for suffix in [".rlib", ".exe"] {
            let ldest = deep.join("target/release/deps").join("x".repeat(255 - suffix.len()) + suffix);
            materialize(&lstore, &lsha, &ldest, true).unwrap();
            assert_eq!(fs::read(&ldest).unwrap(), b"compiled artifact");
        }

        // Unix staged version tamper check.
        #[cfg(unix)]
        {
            let rmeta = dir.join("artifact.rmeta");
            let osha = store.ingest_bytes(b"original").unwrap();
            let out = Output { rel: "artifact.rmeta".into(), sha: osha, size: 8, exec: false };
            let staged = stage(&store, &out, rmeta.clone()).unwrap();
            let pre = fs::metadata(&staged.tmp).unwrap();
            let (_, _, ver) = staged.publish_with_metadata().unwrap();
            assert!(same_file_version(&pre, &ver.unwrap()));
            let staged = stage(&store, &out, rmeta.clone()).unwrap();
            fs::write(&staged.tmp, b"modified").unwrap();
            set_mtime(&staged.tmp, UNIX_EPOCH + Duration::from_secs(60));
            fs::write(&rmeta, b"previous").unwrap();
            assert_eq!(staged.publish_with_metadata().unwrap_err().kind(), io::ErrorKind::InvalidData);
            assert_eq!(fs::read(&rmeta).unwrap(), b"previous");
        }

        // Damaged blob healing via `ingest_file`, `ingest_bytes`, and `ingest_hashed_file`.
        let mut hstore = Store::open(&dir.join("heal")).unwrap();
        hstore.verify_reads = false;
        let payload = b"compiled artifact bytes".to_vec();
        let hashed = HashedBytes::new(payload.clone());
        let hsrc = dir.join("heal.rlib");
        fs::write(&hsrc, &payload).unwrap();
        hstore.ingest_hashed_file_with_policy(&hsrc, &hashed, IngestPolicy::NoHardlink, None).unwrap();
        let hblob = hstore.blob_path(hashed.sha());
        for dmg in [&b"short"[..], b"COMPILED ARTIFACT BYTES"] {
            fs::write(&hblob, dmg).unwrap();
            assert!(hstore.read_blob(hashed.sha()).is_err() && materialize(&hstore, hashed.sha(), &hsrc, false).is_err());
            assert_eq!(fs::read(&hsrc).unwrap(), payload);
            hstore.ingest_hashed_file_with_policy(&hsrc, &hashed, IngestPolicy::NoHardlink, None).unwrap();
            assert_eq!(hstore.read_blob(hashed.sha()).unwrap(), payload);
        }
        let mut strict = Store::open(&dir.join("heal")).unwrap();
        strict.verify_reads = true;
        fs::write(&hblob, b"COMPILED ARTIFACT BYTES").unwrap();
        strict.ingest_hashed_file_with_policy(&hsrc, &hashed, IngestPolicy::NoHardlink, None).unwrap();
        assert_eq!(strict.read_blob(hashed.sha()).unwrap(), payload);
        fs::write(&hblob, b"COMPILED ARTIFACT BYTES").unwrap();
        assert_eq!(strict.ingest_bytes(&payload).unwrap(), hashed.sha());
        assert_eq!(strict.read_blob(hashed.sha()).unwrap(), payload);

        // Shard alias counted once.
        let istore = Store::open(&dir.join("inv")).unwrap();
        let isha = istore.ingest_bytes(b"one blob").unwrap();
        let shard = istore.blob_path(&isha).parent().unwrap().to_owned();
        let alias = shard.with_file_name("alias");
        #[cfg(unix)]
        std::os::unix::fs::symlink(&shard, &alias).unwrap();
        #[cfg(windows)]
        assert!(std::process::Command::new("cmd").args(["/d", "/c", "mklink", "/j"]).arg(&alias).arg(&shard).status().unwrap().success());
        assert_eq!(istore.status().blobs, 1);
        assert!(root_entries(&alias).is_empty());

        // 4-thread concurrent lazy init.
        let lazy_root = dir.join("lazy-store");
        let reader = Store::new(&lazy_root);
        assert!(reader.manifests(&ka).next().is_none() && !lazy_root.exists());
        let barrier = Barrier::new(4);
        std::thread::scope(|s| {
            for i in 0..4 {
                let (root, d, ka, b) = (&lazy_root, &*dir, &ka, &barrier);
                s.spawn(move || {
                    let st = Store::new(root);
                    b.wait();
                    put(&st, d, ka, &format!("{i:x}").repeat(64), &format!("out-{i}"), b"same artifact");
                });
            }
        });
        assert_eq!((reader.manifests(&ka).count(), reader.status().blobs), (4, 2));
        assert!(fs::read_dir(lazy_root.join("v2/tmp")).unwrap().next().is_none());
    }

    #[cfg(unix)]
    #[test]
    fn unix_hardlink_and_link_mode_policies() {
        const NAME: &str = "store::tests::unix_hardlink_and_link_mode_policies";
        const SUB: &str = "__FORGE_TEST_HL_SUB";
        match std::env::var(SUB).ok().as_deref() {
            None => {
                assert!(reflink_cache::is_unsupported_error(&io::Error::from_raw_os_error(libc::EOPNOTSUPP)));
                assert!(reflink_cache::is_unsupported_error(&io::Error::from_raw_os_error(libc::ENOSYS)));
                assert!(!reflink_cache::is_unsupported_error(&io::Error::from_raw_os_error(libc::EINVAL)));
                assert!(!reflink_cache::is_unsupported_error(&io::Error::from_raw_os_error(libc::EEXIST)));
                for (sub, mode) in [("hardlink", "hardlink"), ("auto", "auto"), ("copy", "copy")] {
                    rerun_with(NAME, &[(SUB, OsStr::new(sub)), ("FORGE_STORE_LINK_MODE", OsStr::new(mode))], &[], None);
                }
                return;
            }
            Some("hardlink") => {
                let dir = TempDir::new("hl-mode-hardlink");
                let store = Store::open(&dir.join("store")).unwrap();
                let target = dir.join("target/deps");
                fs::create_dir_all(&target).unwrap();

                // 0444 restore for .rlib & .forge-lto, shared vs exclusive policy, allowlist & empty guard.
                for (name, payload) in [("libfoo.rlib", b"rlib hardlink payload".as_slice()), ("libfoo.forge-lto", b"lto hardlink payload".as_slice())] {
                    let sha = store.ingest_bytes(payload).unwrap();
                    let dest = target.join(name);
                    assert_eq!(materialize(&store, &sha, &dest, false).unwrap(), Method::Hardlink);
                    let (dmd, bmd) = (fs::symlink_metadata(&dest).unwrap(), fs::symlink_metadata(store.blob_path(&sha)).unwrap());
                    assert_eq!((dmd.ino(), dmd.nlink(), dmd.permissions().mode() & 0o777, bmd.permissions().mode() & 0o777), (bmd.ino(), 2, 0o444, 0o444));

                    let old_mtime = SystemTime::now() - Duration::from_secs(3600);
                    set_mtime(&store.blob_path(&sha), old_mtime);
                    let orig_mtime = fs::symlink_metadata(store.blob_path(&sha)).unwrap().modified().unwrap();
                    let out = Output { rel: name.into(), sha: sha.clone(), size: payload.len() as u64, exec: false };
                    let wt3 = target.join(format!("wt3_{name}"));
                    let (_, m3) = store.stage_output_with_policy(&out, wt3.clone(), &mut Vec::new(), RestorePolicy::AllowSharedHardlink, Some(SystemTime::now())).unwrap().publish().unwrap();
                    assert_eq!((m3, fs::symlink_metadata(&wt3).unwrap().nlink()), (Method::Hardlink, 3));
                    assert_eq!(fs::symlink_metadata(store.blob_path(&sha)).unwrap().modified().unwrap(), orig_mtime);

                    let excl = target.join(format!("excl_{name}"));
                    let (_, me) = store.stage_output_with_policy(&out, excl.clone(), &mut Vec::new(), RestorePolicy::ExclusiveHardlinkOnly, Some(SystemTime::now())).unwrap().publish().unwrap();
                    assert_eq!((me, fs::symlink_metadata(&excl).unwrap().nlink(), fs::symlink_metadata(&excl).unwrap().permissions().mode() & 0o777), (Method::Copy, 1, 0o644));
                }

                let rlib_sha = hash::hex_of(b"rlib hardlink payload");
                for (name, exec, mode) in [
                    ("my_bin", true, 0o755), ("build_script_build", true, 0o755), ("libproc.so", true, 0o755), ("libproc.dylib", true, 0o755),
                    ("proc.dll", false, 0o644), ("libstatic.a", false, 0o644), ("unit.dwo", false, 0o644), ("unit.ll", false, 0o644),
                    ("unit.s", false, 0o644), ("unit.bc", false, 0o644), ("libfoo.rmeta", false, 0o644), ("foo.d", false, 0o644),
                    ("native.o", false, 0o644), ("exec_not_rlib.rlib", true, 0o755),
                ] {
                    let p = target.join(name);
                    assert_eq!(materialize(&store, &rlib_sha, &p, exec).unwrap(), Method::Copy, "{name}");
                    let md = fs::symlink_metadata(&p).unwrap();
                    assert_eq!((md.nlink(), md.permissions().mode() & 0o777), (1, mode), "{name}");
                }
                let empty_sha = store.ingest_bytes(b"").unwrap();
                assert_eq!(materialize(&store, &empty_sha, &target.join("empty.rlib"), false).unwrap(), Method::Copy);

                assert!(store.verify(false).problems.is_empty());
                assert_eq!(gc(&store, &GcOpts { older_than: None, max_bytes: None, all: true }).unwrap().blobs_removed, 3);
                assert_eq!(fs::read(target.join("libfoo.rlib")).unwrap(), b"rlib hardlink payload");

                if running_as_root() { return; }

                // Case A/B relink ingest, ExclusiveHardlinkOnly, damaged blob guard, 0555 exec hardlink & mode isolation.
                let old_mtime = SystemTime::now() - Duration::from_secs(600);
                let payload = b"identical rlib for case a and b".to_vec();
                let hashed = HashedBytes::new(payload.clone());
                let wt1 = dir.join("wt1/libshared.rlib");
                fs::create_dir_all(wt1.parent().unwrap()).unwrap();
                fs::write(&wt1, &payload).unwrap();
                set_mtime(&wt1, old_mtime);
                let pre1 = fs::symlink_metadata(&wt1).unwrap();
                let mtime1 = pre1.modified().unwrap();
                assert_eq!(store.ingest_hashed_file_with_policy(&wt1, &hashed, IngestPolicy::AllowSharedHardlink, Some(&pre1)).unwrap(), Method::Hardlink);

                let wt2 = dir.join("wt2/libshared.rlib");
                fs::create_dir_all(wt2.parent().unwrap()).unwrap();
                fs::write(&wt2, &payload).unwrap();
                let pre2 = fs::symlink_metadata(&wt2).unwrap();
                assert_eq!(store.ingest_hashed_file_with_policy(&wt2, &hashed, IngestPolicy::AllowSharedHardlink, Some(&pre2)).unwrap(), Method::Hardlink);
                let bmd = fs::symlink_metadata(store.blob_path(hashed.sha())).unwrap();
                assert_eq!((bmd.nlink(), bmd.permissions().mode() & 0o777, bmd.modified().unwrap()), (3, 0o444, mtime1));

                let wt3 = dir.join("wt3/libshared.rlib");
                fs::create_dir_all(wt3.parent().unwrap()).unwrap();
                fs::write(&wt3, &payload).unwrap();
                let pre3 = fs::symlink_metadata(&wt3).unwrap();
                assert_eq!(store.ingest_hashed_file_with_policy(&wt3, &hashed, IngestPolicy::ExclusiveHardlinkOnly, Some(&pre3)).unwrap(), Method::Copy);

                // Mode isolation: 0444 rlib blob cannot be hardlinked as 0555 .so.
                let as_so = Output { rel: "libshared.so".into(), sha: hashed.sha().into(), size: payload.len() as u64, exec: true };
                let (_, m_iso) = store.stage_output_with_policy(&as_so, dir.join("wt2/libshared.so"), &mut Vec::new(), RestorePolicy::AllowSharedExecHardlink, None).unwrap().publish().unwrap();
                assert_eq!((m_iso, fs::symlink_metadata(dir.join("wt2/libshared.so")).unwrap().permissions().mode() & 0o777), (Method::Copy, 0o755));

                // Damaged store blob in Case B never overwrites valid output and heals store.
                let bp = store.blob_path(hashed.sha());
                fs::remove_file(&bp).unwrap();
                let mut corrupt = payload.clone();
                corrupt[0] ^= 0xFF;
                fs::write(&bp, &corrupt).unwrap();
                fs::set_permissions(&bp, fs::Permissions::from_mode(0o444)).unwrap();
                let wt4 = dir.join("wt4/libshared.rlib");
                fs::create_dir_all(wt4.parent().unwrap()).unwrap();
                fs::write(&wt4, &payload).unwrap();
                let pre4 = fs::symlink_metadata(&wt4).unwrap();
                store.ingest_hashed_file_with_policy(&wt4, &hashed, IngestPolicy::AllowSharedHardlink, Some(&pre4)).unwrap();
                assert_eq!((fs::read(&wt4).unwrap(), store.read_blob(hashed.sha()).unwrap()), (payload.clone(), payload));

                // 0555 exec hardlink (build scripts + .so + .dylib), min_mtime gate, user binary guard, reverse mode isolation.
                for (name, bytes) in [
                    ("build_script_build", b"#!/bin/sh\nexit 0\n# bs".as_slice()),
                    ("build_script_custom-1234", b"#!/bin/sh\nexit 0\n# custom".as_slice()),
                    ("libmy_macro-abcd.so", b"\x7fELFproc-macro-so".as_slice()),
                    ("libmy_macro-abcd.dylib", b"\xcf\xfa\xed\xfeproc-macro-dylib".as_slice()),
                ] {
                    let f1 = dir.join("ewt1").join(name);
                    fs::create_dir_all(f1.parent().unwrap()).unwrap();
                    fs::write(&f1, bytes).unwrap();
                    fs::set_permissions(&f1, fs::Permissions::from_mode(0o755)).unwrap();
                    set_mtime(&f1, old_mtime);
                    let pre = fs::symlink_metadata(&f1).unwrap();
                    let om = pre.modified().unwrap();
                    let hb = HashedBytes::new(bytes.to_vec());
                    assert_eq!(store.ingest_hashed_file_with_policy(&f1, &hb, IngestPolicy::AllowSharedExecHardlink(om), Some(&pre)).unwrap(), Method::Hardlink, "{name}");
                    let bm = fs::symlink_metadata(store.blob_path(hb.sha())).unwrap();
                    assert_eq!((bm.nlink(), bm.permissions().mode() & 0o777, bm.modified().unwrap()), (2, 0o555, om), "{name}");

                    let out = Output { rel: name.into(), sha: hb.sha().into(), size: bytes.len() as u64, exec: true };
                    let f2 = dir.join("ewt2").join(name);
                    let (_, m2) = store.stage_output_with_policy(&out, f2.clone(), &mut Vec::new(), RestorePolicy::AllowSharedExecHardlink, Some(om)).unwrap().publish().unwrap();
                    assert_eq!((m2, fs::symlink_metadata(&f2).unwrap().nlink(), fs::symlink_metadata(&f2).unwrap().permissions().mode() & 0o777), (Method::Hardlink, 3, 0o555), "{name}");

                    let f3 = dir.join("ewt3").join(name);
                    let (_, m3) = store.stage_output_with_policy(&out, f3.clone(), &mut Vec::new(), RestorePolicy::AllowSharedExecHardlink, Some(SystemTime::now())).unwrap().publish().unwrap();
                    assert_eq!((m3, fs::symlink_metadata(&f3).unwrap().nlink(), fs::symlink_metadata(&f3).unwrap().permissions().mode() & 0o777), (Method::Copy, 1, 0o755), "{name}");

                    for (sub, min_m, exp_m) in [("ewt4", om, Method::Hardlink), ("ewt5", SystemTime::now(), Method::Copy)] {
                        let fp = dir.join(sub).join(name);
                        fs::create_dir_all(fp.parent().unwrap()).unwrap();
                        fs::write(&fp, bytes).unwrap();
                        fs::set_permissions(&fp, fs::Permissions::from_mode(0o755)).unwrap();
                        let pmd = fs::symlink_metadata(&fp).unwrap();
                        assert_eq!(store.ingest_hashed_file_with_policy(&fp, &hb, IngestPolicy::AllowSharedExecHardlink(min_m), Some(&pmd)).unwrap(), exp_m, "{name} {sub}");
                    }
                }
                let rg_hb = HashedBytes::new(b"final user bin".to_vec());
                let rg = dir.join("ewt1/rg");
                fs::write(&rg, rg_hb.bytes()).unwrap();
                fs::set_permissions(&rg, fs::Permissions::from_mode(0o755)).unwrap();
                assert_eq!(store.ingest_hashed_file_with_policy(&rg, &rg_hb, IngestPolicy::AllowSharedExecHardlink(old_mtime), Some(&fs::symlink_metadata(&rg).unwrap())).unwrap(), Method::Copy);
                let rg_out = Output { rel: "rg".into(), sha: rg_hb.sha().into(), size: rg_hb.len() as u64, exec: true };
                assert_eq!(store.stage_output_with_policy(&rg_out, dir.join("ewt2/rg"), &mut Vec::new(), RestorePolicy::AllowSharedExecHardlink, None).unwrap().publish().unwrap().1, Method::Copy);

                let bs_sha = hash::hex_of(b"#!/bin/sh\nexit 0\n# bs");
                let as_rlib = Output { rel: "libbs.rlib".into(), sha: bs_sha.clone(), size: b"#!/bin/sh\nexit 0\n# bs".len() as u64, exec: false };
                assert_eq!(store.stage_output_with_policy(&as_rlib, dir.join("ewt2/libbs.rlib"), &mut Vec::new(), RestorePolicy::AllowSharedHardlink, None).unwrap().publish().unwrap().1, Method::Copy);
                assert_eq!(fs::symlink_metadata(store.blob_path(&bs_sha)).unwrap().permissions().mode() & 0o777, 0o555);
                assert!(store.verify(false).problems.is_empty());
            }
            Some("auto") => {
                if running_as_root() { return; }
                let dir = TempDir::new("hl-mode-auto");
                let store = Store::open(&dir.join("store")).unwrap();
                let dev = fs::metadata(&*dir).unwrap().dev();
                reflink_cache::set(dev, dev, false);
                let wt = dir.join("wt1");
                fs::create_dir_all(&wt).unwrap();
                let past = SystemTime::now() - Duration::from_secs(120);

                // `.rlib` (hashed) and `.forge-lto` (unhashed) link back as 0444 preserving mtime.
                let rlib_hb = HashedBytes::new(b"auto rlib payload".to_vec());
                let rlib = wt.join("libalpha.rlib");
                fs::write(&rlib, rlib_hb.bytes()).unwrap();
                set_mtime(&rlib, past);
                let rpre = fs::symlink_metadata(&rlib).unwrap();
                assert_eq!(store.ingest_hashed_file_with_policy(&rlib, &rlib_hb, IngestPolicy::AllowSharedHardlink, Some(&rpre)).unwrap(), Method::Hardlink);
                let rpost = fs::symlink_metadata(&rlib).unwrap();
                assert_eq!((rpost.nlink(), rpost.permissions().mode() & 0o777, rpost.modified().unwrap()), (2, 0o444, rpre.modified().unwrap()));

                let lto_bytes = b"auto lto payload";
                let lto_sha = hash::hex_of(lto_bytes);
                let lto = wt.join("libalpha.forge-lto");
                fs::write(&lto, lto_bytes).unwrap();
                set_mtime(&lto, past);
                let lpre = fs::symlink_metadata(&lto).unwrap();
                assert_eq!(store.ingest_file_with_policy(&lto, &lto_sha, IngestPolicy::AllowSharedHardlink, Some(&lpre)).unwrap(), Method::Hardlink);
                assert_eq!(fs::symlink_metadata(&lto).unwrap().permissions().mode() & 0o777, 0o444);

                // Race guard: changed after hashing aborts link-back without chmodding.
                let race_hb = HashedBytes::new(b"before race edit".to_vec());
                let race = wt.join("librace.rlib");
                fs::write(&race, race_hb.bytes()).unwrap();
                fs::set_permissions(&race, fs::Permissions::from_mode(0o644)).unwrap();
                let race_pre = fs::symlink_metadata(&race).unwrap();
                fs::write(&race, b"modified after hashing with different length").unwrap();
                assert_eq!(store.ingest_hashed_file_with_policy(&race, &race_hb, IngestPolicy::AllowSharedHardlink, Some(&race_pre)).unwrap(), Method::Copy);
                assert_eq!((fs::symlink_metadata(&race).unwrap().nlink(), fs::symlink_metadata(&race).unwrap().permissions().mode() & 0o777), (1, 0o644));

                // `.rmeta`, exec `.rlib`, build scripts, and proc-macros stay Copy in `auto` mode.
                for (name, exec, policy) in [
                    ("libalpha.rmeta", false, IngestPolicy::AllowSharedHardlink),
                    ("libexec.rlib", true, IngestPolicy::AllowSharedHardlink),
                    ("build_script_build", true, IngestPolicy::AllowSharedExecHardlink(past)),
                    ("libmy_macro.so", true, IngestPolicy::AllowSharedExecHardlink(past)),
                    ("libmy_macro.dylib", true, IngestPolicy::AllowSharedExecHardlink(past)),
                ] {
                    let hb = HashedBytes::new(format!("payload-{name}").into_bytes());
                    let f = wt.join(name);
                    fs::write(&f, hb.bytes()).unwrap();
                    if exec { fs::set_permissions(&f, fs::Permissions::from_mode(0o755)).unwrap(); }
                    assert_eq!(store.ingest_hashed_file_with_policy(&f, &hb, policy, Some(&fs::symlink_metadata(&f).unwrap())).unwrap(), Method::Copy, "{name}");
                    assert_eq!(fs::symlink_metadata(&f).unwrap().nlink(), 1, "{name}");
                    if exec {
                        let out = Output { rel: name.into(), sha: hb.sha().into(), size: hb.len() as u64, exec: true };
                        let r = store.stage_output_with_policy(&out, dir.join("wt2").join(name), &mut Vec::new(), RestorePolicy::AllowSharedExecHardlink, Some(past)).unwrap().publish().unwrap().1;
                        assert_eq!(r, Method::Copy, "restore {name}");
                        let f3 = dir.join("wt3").join(name);
                        fs::create_dir_all(f3.parent().unwrap()).unwrap();
                        fs::write(&f3, hb.bytes()).unwrap();
                        fs::set_permissions(&f3, fs::Permissions::from_mode(0o755)).unwrap();
                        assert_eq!(store.ingest_hashed_file_with_policy(&f3, &hb, policy, Some(&fs::symlink_metadata(&f3).unwrap())).unwrap(), Method::Copy, "case b {name}");
                    }
                }
                assert!(store.verify(false).problems.is_empty());
            }
            Some("copy") => {
                let dir = TempDir::new("hl-mode-copy");
                let store = Store::open(&dir.join("store")).unwrap();
                let bytes = vec![0x5Au8; 256 * 1024 + 17];
                let sha = store.ingest_bytes(&bytes).unwrap();
                let dest = dir.join("target/libbig.rlib");
                fs::create_dir_all(dest.parent().unwrap()).unwrap();
                let before = SystemTime::now() - Duration::from_secs(2);
                assert_eq!(materialize(&store, &sha, &dest, false).unwrap(), Method::Copy);
                let md = fs::symlink_metadata(&dest).unwrap();
                assert_eq!((md.nlink(), md.permissions().mode() & 0o777), (1, 0o644));
                assert!(md.modified().unwrap() >= before && fs::read(&dest).unwrap() == bytes);

                let mut corrupted = bytes.clone();
                corrupted[130_000] ^= 0xFF;
                fs::write(store.blob_path(&sha), &corrupted).unwrap();
                let out = Output { rel: "libbig.rlib".into(), sha, size: bytes.len() as u64, exec: false };
                assert_eq!(stage(&store, &out, dest.clone()).err().map(|e| e.kind()), Some(io::ErrorKind::InvalidData));
                assert_eq!((fs::read(&dest).unwrap(), fs::read_dir(dest.parent().unwrap()).unwrap().count()), (bytes, 1));
            }
            other => panic!("unexpected sub {other:?}"),
        }
    }

    #[cfg(unix)]
    #[test]
    fn unix_concurrent_hardlink_restores_and_tamper_rejection() {
        const NAME: &str = "store::tests::unix_concurrent_hardlink_restores_and_tamper_rejection";
        if std::env::var("FORGE_STORE_LINK_MODE").ok().as_deref() != Some("hardlink") {
            rerun_with(NAME, &[("FORGE_STORE_LINK_MODE", OsStr::new("hardlink"))], &[], None);
            return;
        }
        let dir = TempDir::new("hl-concurrent");
        let store = Store::open(&dir.join("store")).unwrap();
        let target = dir.join("targets");
        fs::create_dir_all(&target).unwrap();

        for (threads, rounds, policy, len) in [(8, 12, RestorePolicy::AllowSharedHardlink, 512 * 1024), (4, 6, RestorePolicy::ExclusiveHardlinkOnly, 64 * 1024)] {
            for r in 0..rounds {
                let mut payload = vec![(r as u8).wrapping_mul(37); len + r];
                payload[0] = (r as u8) ^ if policy == RestorePolicy::ExclusiveHardlinkOnly { 0xA0 } else { 0 };
                let sha = store.ingest_bytes(&payload).unwrap();
                let out = Output { rel: format!("lib_{threads}_{r}.rlib"), sha: sha.clone(), size: payload.len() as u64, exec: false };
                let barrier = Barrier::new(threads);
                let methods: Vec<Method> = std::thread::scope(|s| {
                    (0..threads).map(|t| {
                        let (b, st, o, d) = (&barrier, &store, &out, target.join(format!("p{threads}_r{r}_t{t}.rlib")));
                        s.spawn(move || {
                            b.wait();
                            st.stage_output_with_policy(o, d, &mut Vec::new(), policy, None).unwrap().publish_with_metadata().unwrap().1
                        })
                    }).collect::<Vec<_>>().into_iter().map(|h| h.join().unwrap()).collect()
                });
                let hl = methods.iter().filter(|&&m| m == Method::Hardlink).count();
                let bmd = fs::symlink_metadata(store.blob_path(&sha)).unwrap();
                if policy == RestorePolicy::AllowSharedHardlink {
                    assert_eq!((hl, bmd.nlink(), bmd.permissions().mode() & 0o777), (threads, (threads + 1) as u64, 0o444));
                } else {
                    assert_eq!((hl, methods.len() - hl, bmd.nlink()), (1, threads - 1, 2));
                }
            }
        }

        // Swapping staged hardlink tmp before rename fails with InvalidData.
        let payload = b"readonly hardlink tamper check";
        let sha = store.ingest_bytes(payload).unwrap();
        let dest = target.join("libtamper.rlib");
        let staged = store.stage_output_with_policy(&Output { rel: "libtamper.rlib".into(), sha, size: payload.len() as u64, exec: false }, dest.clone(), &mut Vec::new(), RestorePolicy::AllowSharedHardlink, None).unwrap();
        assert_eq!(staged.method, Method::Hardlink);
        fs::remove_file(&staged.tmp).unwrap();
        fs::write(&staged.tmp, b"replaced payload").unwrap();
        assert_eq!(staged.publish_with_metadata().unwrap_err().kind(), io::ErrorKind::InvalidData);
        assert!(!dest.exists());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_clone_private_size_and_reclone() {
        let dir = TempDir::new("linux-clone-all");
        let (src, dst) = (dir.join("src"), dir.join("dst"));
        let bytes = xorshift_bytes(256 * 1024, 1);
        fs::write(&src, &bytes).unwrap();
        fs::set_permissions(&src, fs::Permissions::from_mode(0o640)).unwrap();
        set_mtime(&src, SystemTime::now() - Duration::from_secs(3600));
        let method = clone_or_copy(&src, &dst).unwrap();
        if let Some(c) = expect_clone(&dir) { assert_eq!(method, if c { Method::Clone } else { Method::Copy }); }
        assert_eq!((fs::read(&dst).unwrap(), fs::metadata(&dst).unwrap().permissions().mode() & 0o777), (bytes.clone(), 0o640));
        if method == Method::Clone {
            assert_eq!(fs::metadata(&dst).unwrap().modified().unwrap(), fs::metadata(&src).unwrap().modified().unwrap());
            if fs_type(&dir) == BTRFS { assert_eq!((private_size(&src), private_size(&dst)), (Some(0), Some(0))); }
        }
        fs::write(&dst, b"keep").unwrap();
        assert_eq!(fs::read(&src).unwrap(), bytes);
        assert_eq!(clone_file(&src, &dst).unwrap_err().kind(), io::ErrorKind::AlreadyExists);
        assert!(clone_or_copy(&src, &dst).is_err() && fs::read(&dst).unwrap() == b"keep");

        // Symlink & FIFO safety.
        let (target, link, fifo) = (dir.join("target"), dir.join("link"), dir.join("fifo"));
        fs::write(&target, b"target bytes").unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();
        mkfifo(&fifo);
        assert!(clone_file(&link, &dir.join("ldst")).is_err() && fs::symlink_metadata(dir.join("ldst")).is_err());
        assert_eq!(clone_or_copy(&link, &dir.join("ldst")).unwrap(), Method::Copy);
        assert!(clone_file(&fifo, &dir.join("fdst")).is_err() && fs::symlink_metadata(dir.join("fdst")).is_err());
        assert_eq!((private_size(&fifo), private_size(&link)), (None, None));

        // tmpfs EXDEV + unsupported fallback + store allowlist.
        let shm = Path::new("/dev/shm");
        if shm.is_dir() && fs_type(shm) == TMPFS {
            let other = shm.join(format!("forge-tool-test-{}-linux-shm", std::process::id()));
            let _ = fs::remove_dir_all(&other);
            fs::create_dir_all(&other).unwrap();
            let shm_src = other.join("src");
            fs::write(&shm_src, &bytes).unwrap();
            for (from, to) in [(&src, other.join("d1")), (&shm_src, other.join("d2"))] {
                assert!(clone_file(from, &to).is_err() && fs::symlink_metadata(&to).is_err());
                assert_eq!(clone_or_copy(from, &to).unwrap(), Method::Copy);
            }
            assert_eq!(private_size(&shm_src), None);
            let s = Store::open(&other.join("store")).unwrap();
            let sha = hash::hex_of(&bytes);
            assert_eq!(ingest(&s, &shm_src, &sha).unwrap(), Method::Copy);
            let exp_rlib = if link_mode() == LinkMode::Hardlink || (link_mode() == LinkMode::Auto && !running_as_root()) { Method::Hardlink } else { Method::Copy };
            assert_eq!(materialize(&s, &sha, &other.join("r.rlib"), false).unwrap(), exp_rlib);
            assert_eq!(materialize(&s, &sha, &other.join("r.rmeta"), false).unwrap(), Method::Copy);
            assert_eq!(materialize(&s, &sha, &other.join("r_bin"), true).unwrap(), Method::Copy);
            assert!(fs::read_dir(other.join("store/v2/tmp")).unwrap().next().is_none());
            let _ = fs::remove_dir_all(&other);
        }

        // `private_size`, `reclone` (xattr + hardlink guards), and `stage_output` permissions.
        let empty = dir.join("empty");
        fs::File::create(&empty).unwrap();
        assert_eq!(private_size(&empty), Some(0));
        let fresh = dir.join("fresh");
        fs::write(&fresh, xorshift_bytes(512 * 1024, 4)).unwrap();
        match private_size(&fresh) {
            Some(b) => assert!(b > 0 && b == allocated(&fresh)),
            None => assert_ne!(fs_type(&dir), BTRFS),
        }
        if fs_type(&dir) == BTRFS {
            let cl = dir.join("fresh-clone");
            clone_file(&fresh, &cl).unwrap();
            assert_eq!((private_size(&cl), private_size(&fresh)), (Some(0), Some(0)));
            fs::File::options().write(true).open(&cl).unwrap().write_all(&xorshift_bytes(128 * 1024, 5)).unwrap();
            let part = private_size(&cl).unwrap();
            assert!(part > 0 && part < allocated(&cl));
        }

        let store = Store::open(&dir.join("store")).unwrap();
        let sha = hash::hex_of(&bytes);
        let [first, second, tagged, linked] = ["first", "second", "tagged", "linked"].map(|n| dir.join(n));
        for f in [&first, &second, &tagged, &linked] { fs::write(f, &bytes).unwrap(); }
        let ino = |p: &Path| fs::symlink_metadata(p).unwrap().ino();
        if ingest(&store, &first, &sha).unwrap() == Method::Clone {
            let b = ino(&second);
            assert_eq!(ingest(&store, &second, &sha).unwrap(), Method::Clone);
            assert_ne!(ino(&second), b);
            let c = CString::new(tagged.as_os_str().as_bytes()).unwrap();
            // SAFETY: NUL-terminated path/name and valid 1-byte buffer.
            if unsafe { libc::lsetxattr(c.as_ptr(), c"user.forge-test".as_ptr(), b"1".as_ptr().cast(), 1, 0) } == 0 {
                let bt = ino(&tagged);
                assert!(!can_replace_clone(&tagged) && ingest(&store, &tagged, &sha).unwrap() == Method::Copy && ino(&tagged) == bt);
            }
            fs::hard_link(&linked, dir.join("linked-too")).unwrap();
            let bl = ino(&linked);
            assert_eq!((ingest(&store, &linked, &sha).unwrap(), ino(&linked)), (Method::Copy, bl));
        }
        for (i, (name, exec)) in [("bin", true), ("lib.rlib", false), ("lib.rmeta", false)].into_iter().enumerate() {
            let b = xorshift_bytes(128 * 1024, 7 + i as u64);
            let s = hash::hex_of(&b);
            let f = dir.join(format!("built-{i}"));
            fs::write(&f, &b).unwrap();
            ingest(&store, &f, &s).unwrap();
            let d = dir.join("stage-target").join(name);
            fs::create_dir_all(d.parent().unwrap()).unwrap();
            let m = materialize(&store, &s, &d, exec).unwrap();
            let exp_mode = match (m, exec) { (Method::Hardlink, _) => 0o444, (_, true) => 0o755, (_, false) => 0o644 };
            assert_eq!((fs::read(&d).unwrap(), fs::metadata(&d).unwrap().permissions().mode() & 0o777), (b, exp_mode));
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_private_size_counts_blocks_not_allocated_yet() {
        let dir = TempDir::new("macos-private-pending");
        let (file, clone) = (dir.join("file"), dir.join("clone"));
        let mut writer = fs::File::create(&file).unwrap();
        writer.write_all(&[7; 65536]).unwrap();
        let forked = writer.try_clone().unwrap();
        drop(writer);
        let alloc = fs::metadata(&file).unwrap().blocks() * 512;
        assert!(alloc >= 65536 && private_size(&file) == Some(alloc));
        if clone_file(&file, &clone).is_ok() {
            assert_eq!((private_size(&file), private_size(&clone)), (Some(0), Some(0)));
        }
        drop(forked);
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn independent_outputs_share_the_existing_blob() {
        let dir = TempDir::new("reclone");
        let store = Store::open(&dir.join("store")).unwrap();
        let bytes = vec![b'a'; 64 * 1024];
        let sha = hash::hex_of(&bytes);
        let (first, second) = (dir.join("first"), dir.join("second"));
        fs::write(&first, &bytes).unwrap();
        fs::write(&second, &bytes).unwrap();
        fs::set_permissions(&second, fs::Permissions::from_mode(0o750)).unwrap();
        let time = fs::metadata(&second).unwrap().modified().unwrap();
        if ingest(&store, &first, &sha).unwrap() == Method::Clone {
            let inode = fs::metadata(&second).unwrap().ino();
            let plain = can_replace_clone(&second) && can_replace_clone(&store.blob_path(&sha));
            assert_eq!(ingest(&store, &second, &sha).unwrap(), if plain { Method::Clone } else { Method::Copy });
            let md = fs::metadata(&second).unwrap();
            assert_eq!((md.permissions().mode() & 0o777, md.modified().unwrap()), (0o750, time));
            if plain { if let Some(b) = private_size(&second) { assert_eq!(b, 0); } } else { assert_eq!(md.ino(), inode); }
            fs::write(&second, b"edited").unwrap();
            assert_eq!(fs::read(&first).unwrap(), bytes);
            fs::write(store.blob_path(&sha), vec![b'b'; bytes.len()]).unwrap();
            fs::write(&second, &bytes).unwrap();
            ingest(&store, &second, &sha).unwrap();
            assert_eq!(fs::read(&second).unwrap(), bytes);
        }
    }

    #[cfg(windows)]
    #[test]
    fn windows_block_clone_and_exdev() {
        const NAME: &str = "store::tests::windows_block_clone_and_exdev";
        if std::env::var_os("__FORGE_SESSION").is_some()
            && let Some(project) = block_clone_dir("win-exdev-child")
        {
            let dir = TempDir::new("win-store-elsewhere");
            assert!(different_filesystems(&dir.join("store"), &project.join("target")));
            assert!(!different_filesystems(&project.join("store"), &dir.join("target")));
            let store = Store::open(&dir.join("store")).unwrap();
            for i in 0..3u8 {
                let f = project.join(format!("out{i}"));
                fs::write(&f, [i; 100]).unwrap();
                assert_eq!(ingest(&store, &f, &hash::hex_of(&[i; 100])).unwrap(), Method::Copy);
            }
            let _ = fs::remove_dir_all(&project);
            return;
        }
        // 1. Volume without block cloning falls back to Copy cleanly.
        let dir = TempDir::new("win-no-block-clone");
        if block_clone::path_volume(&dir).is_some_and(|(_, shares)| !shares) {
            let bytes = xorshift_bytes(64 * 1024 + 5, 1);
            let (src, dst) = (dir.join("src"), dir.join("dst"));
            fs::write(&src, &bytes).unwrap();
            assert_eq!(clone_file(&src, &dst).unwrap_err().kind(), io::ErrorKind::Unsupported);
            assert!(fs::symlink_metadata(&dst).is_err());
            assert_eq!(clone_or_copy_with(&src, &dst, || clone_file(&src, &dst), || panic!("same volume")).unwrap(), Method::Copy);
            let store = Store::open(&dir.join("store")).unwrap();
            let sha = hash::hex_of(&bytes);
            assert_eq!(ingest(&store, &src, &sha).unwrap(), Method::Copy);
            for name in ["libx.rlib", "x.dll"] {
                assert_eq!(materialize(&store, &sha, &dir.join(name), false).unwrap(), Method::Copy);
                assert_eq!(fs::read(dir.join(name)).unwrap(), bytes);
            }
            assert!(!different_filesystems(&dir.join("store"), &dir.join("target/nonexistent")));
        }

        // 2. Dev Drive block cloning, store clone in/out, and off-Dev-Drive single exdev note.
        let Some(bdir) = block_clone_dir("win-block-clone") else { return };
        let modified = SystemTime::now() - Duration::from_secs(3600);
        for (i, len) in [0, 1, 4096, 3 * 4096 + 123, 5 * 1024 * 1024 + 7].into_iter().enumerate() {
            let bytes = xorshift_bytes(len, i as u64 + 2);
            let (src, dst) = (bdir.join(format!("s{i}")), bdir.join(format!("d{i}")));
            fs::write(&src, &bytes).unwrap();
            set_mtime(&src, modified);
            clone_file(&src, &dst).unwrap();
            assert_eq!((fs::read(&dst).unwrap(), fs::metadata(&dst).unwrap().modified().unwrap()), (bytes.clone(), fs::metadata(&src).unwrap().modified().unwrap()));
            if len > 0 {
                let mut edited = bytes.clone();
                edited[len / 2] ^= 0xff;
                fs::File::options().write(true).open(&dst).unwrap().write_all(&edited).unwrap();
                assert_eq!((fs::read(&src).unwrap(), fs::read(&dst).unwrap()), (bytes, edited));
            }
        }
        let (big, shared, ro, ro_cl) = (bdir.join("big"), bdir.join("shared"), bdir.join("ro"), bdir.join("ro-clone"));
        fs::write(&big, xorshift_bytes(4 * 1024 * 1024, 9)).unwrap();
        clone_file(&big, &shared).unwrap();
        if let Ok(out) = std::process::Command::new("fsutil").args(["file", "queryExtentsAndRefCounts"]).arg(&shared).output() && out.status.success() {
            assert!(String::from_utf8_lossy(&out.stdout).contains("Ref: 0x2"));
        }
        fs::write(&ro, b"read only").unwrap();
        let mut perms = fs::metadata(&ro).unwrap().permissions();
        perms.set_readonly(true);
        fs::set_permissions(&ro, perms).unwrap();
        clone_file(&ro, &ro_cl).unwrap();
        assert!(fs::metadata(&ro_cl).unwrap().permissions().readonly());
        assert_eq!(clone_file(&big, &shared).unwrap_err().kind(), io::ErrorKind::AlreadyExists);
        assert!(clone_file(&bdir, &bdir.join("from-dir")).is_err() && fs::symlink_metadata(bdir.join("from-dir")).is_err());
        let link = bdir.join("link");
        if std::os::windows::fs::symlink_file(&big, &link).is_ok() {
            assert!(clone_file(&link, &bdir.join("from-link")).is_err() && fs::symlink_metadata(bdir.join("from-link")).is_err());
        }
        for path in [&ro, &ro_cl] {
            let mut perms = fs::metadata(path).unwrap().permissions();
            #[allow(clippy::permissions_set_readonly_false)]
            perms.set_readonly(false);
            fs::set_permissions(path, perms).unwrap();
        }
        let store = Store::open(&bdir.join("store")).unwrap();
        let bytes = xorshift_bytes(256 * 1024 + 9, 11);
        let sha = hash::hex_of(&bytes);
        let out = bdir.join("target/libx.rlib");
        fs::create_dir_all(out.parent().unwrap()).unwrap();
        fs::write(&out, &bytes).unwrap();
        assert_eq!(ingest(&store, &out, &sha).unwrap(), Method::Clone);
        let before = SystemTime::now() - Duration::from_secs(2);
        for name in ["libx.rlib", "x.exe", "x.dll"] {
            let dest = bdir.join("restored").join(name);
            fs::create_dir_all(dest.parent().unwrap()).unwrap();
            assert_eq!(materialize(&store, &sha, &dest, false).unwrap(), Method::Clone, "{name}");
            assert_eq!(fs::read(&dest).unwrap(), bytes);
            assert!(fs::metadata(&dest).unwrap().modified().unwrap() >= before);
            fs::write(&dest, b"edited").unwrap();
        }
        assert_eq!(fs::read(store.blob_path(&sha)).unwrap(), bytes);
        if block_clone::path_volume(&dir).is_some_and(|(_, shares)| !shares) {
            let session = dir.join("session");
            fs::write(&session, "").unwrap();
            rerun_with(NAME, &[("__FORGE_SESSION", session.as_os_str())], &[], None);
            let log = fs::read_to_string(&session).unwrap();
            assert!(log.starts_with("exdev\t") && log.ends_with("-win-store-elsewhere\\store\n") && log.lines().count() == 1, "{log}");
        }
        let _ = fs::remove_dir_all(&bdir);
    }

    #[cfg(unix)]
    #[test]
    fn gc_unreadable_entries_fail_safely() {
        if running_as_root() { return; }
        let dir = TempDir::new("gc-unreadable");
        let store = Store::open(&dir.join("store")).unwrap();
        let (ka, k1) = (k('a'), k('1'));
        let unit = put(&store, &dir, &ka, &k1, "kept", b"still used");
        let sha = unit.outputs[0].sha.clone();
        let session = write_incr_pack(&store, &dir, &ka, &k1, "foo", b"incremental object");
        let pack_sha = session.pack_sha().unwrap().to_owned();
        let opts = GcOpts { older_than: Some(Duration::from_secs(30 * 86400)), max_bytes: None, all: false };
        let k1_dir = store.unit_dir(&ka);
        let manifest = k1_dir.join(&k1);
        let incr_dir = store.incr_path(&ka, &k1).parent().unwrap().to_path_buf();

        // Unlistable / unsearchable unit dirs.
        for (p, mode) in [(store.root.join("units"), 0o000), (k1_dir.parent().unwrap().to_path_buf(), 0o000), (k1_dir.clone(), 0o000), (k1_dir.clone(), 0o400)] {
            fs::set_permissions(&p, fs::Permissions::from_mode(mode)).unwrap();
            let err = gc(&store, &opts).unwrap_err();
            fs::set_permissions(&p, fs::Permissions::from_mode(0o700)).unwrap();
            assert!(err.to_string().contains(&p.display().to_string()), "{err}");
            assert_eq!(store.read_blob(&sha).unwrap(), b"still used");
        }
        // Unreadable manifest in non-writable dir.
        fs::set_permissions(&manifest, fs::Permissions::from_mode(0o000)).unwrap();
        fs::set_permissions(&k1_dir, fs::Permissions::from_mode(0o500)).unwrap();
        let err = gc(&store, &GcOpts { older_than: None, max_bytes: None, all: false }).unwrap_err();
        fs::set_permissions(&k1_dir, fs::Permissions::from_mode(0o700)).unwrap();
        fs::set_permissions(&manifest, fs::Permissions::from_mode(0o600)).unwrap();
        assert!(err.to_string().contains(&manifest.display().to_string()) && store.read_blob(&sha).unwrap() == b"still used");

        // Unreadable incremental record dir must not sweep pack or blobs.
        fs::set_permissions(&incr_dir, fs::Permissions::from_mode(0o000)).unwrap();
        let err = gc(&store, &GcOpts { older_than: None, max_bytes: None, all: false }).unwrap_err();
        fs::set_permissions(&incr_dir, fs::Permissions::from_mode(0o700)).unwrap();
        assert!(err.to_string().contains(&incr_dir.display().to_string()), "{err}");
        assert!(store.incr_pack_path(&pack_sha).is_file() && store.read_incremental(&ka, &k1) == Some(session));

        let r = gc(&store, &GcOpts { older_than: None, max_bytes: None, all: true }).unwrap();
        assert_eq!((r.units_removed, r.blobs_removed), (1, 2));
    }

    #[test]
    fn gc_pruning_budget_and_priorities() {
        let dir = TempDir::new("gc-priorities");
        let now = SystemTime::now();

        // 1. Age pruning, shared-blob preservation, orphan sweep, and max_bytes on leftover orphans.
        let s1 = Store::open(&dir.join("s1")).unwrap();
        let old = put(&s1, &dir, &k('a'), &k('1'), "old", b"old output");
        let new = put(&s1, &dir, &k('b'), &k('2'), "new", b"new output");
        put(&s1, &dir, &k('c'), &k('3'), "old2", b"new output");
        let ancient = now - Duration::from_secs(90 * 86400);
        set_mtime(&s1.unit_manifest_path(&k('a'), &k('1')), ancient);
        set_mtime(&s1.unit_manifest_path(&k('c'), &k('3')), ancient);
        let age_opts = GcOpts { older_than: Some(Duration::from_secs(30 * 86400)), max_bytes: None, all: false };
        let r = gc(&s1, &age_opts).unwrap();
        assert_eq!((r.units_removed, r.units_kept, r.blobs_removed), (2, 1, 1));
        assert!(s1.read_blob(&old.outputs[0].sha).is_err() && s1.read_blob(&new.outputs[0].sha).unwrap() == b"new output");
        assert_eq!(gc(&s1, &age_opts).unwrap().units_removed, 0);

        let orphan = s1.ingest_bytes(&[1; 4096]).unwrap();
        let budget = s1.status().bytes() - 4096;
        let r = gc(&s1, &GcOpts { older_than: None, max_bytes: Some(budget), all: false }).unwrap();
        assert_eq!((r.units_removed, r.blobs_removed, r.bytes_freed, r.bytes_left), (0, 1, 4096, budget));
        assert!(s1.read_blob(&orphan).is_err() && s1.status().bytes() == budget);
        assert_eq!(gc(&s1, &GcOpts { older_than: None, max_bytes: None, all: true }).unwrap().bytes_left, 0);

        // 2. Final links evicted before libraries (incl. legacy unmarked manifest, LTO objects, quarantine, Unix symlink guard).
        let s2 = Store::open(&dir.join("s2")).unwrap();
        let k2 = k('1');
        let unit = |c: char| s2.unit_manifest_path(&k(c), &k2);
        let older_blob = s2.ingest_bytes(&[3; 300]).unwrap();
        let stderr = s2.ingest_bytes(b"warning\n").unwrap();
        let older_txt = format!("forge-manifest\t2\ncrate\tolder\ncreated\t1\nms\t5\nout\t{older_blob}\t300\t0\tlibolder.rlib\nstderr\t{stderr}\nstdout\t\nend\n");
        s2.write_file(&unit('a'), older_txt.as_bytes()).unwrap();
        put(&s2, &dir, &k('b'), &k2, "lib", &[4; 200]);
        for (c, name, bytes) in [('c', "bin", &[5; 1000][..]), ('d', "test", &[6; 700][..])] {
            let mut m = put(&s2, &dir, &k(c), &k2, name, bytes);
            m.final_link = true;
            s2.write_manifest(&k(c), &k2, &m).unwrap();
        }
        let objects = s2.lto_dir().join("deps-key");
        fs::create_dir_all(&objects).unwrap();
        let (l_loc, l_lib, l_old, l_obj) = (objects.join("c.local"), objects.join("c.library"), objects.join("old.pruned"), objects.join("whole.o"));
        for (p, n, age) in [(&l_loc, 6, 240), (&l_lib, 12, 230), (&l_old, 150, 220), (&l_obj, 30, 200)] {
            fs::write(p, vec![0; n]).unwrap();
            set_mtime(p, now - Duration::from_secs(age));
        }
        fs::create_dir_all(s2.quarantine_dir()).unwrap();
        let quarantined = s2.quarantine_dir().join("blob.1");
        fs::write(&quarantined, [0; 40]).unwrap();
        set_mtime(&quarantined, now - Duration::from_secs(300));
        #[cfg(unix)]
        let outside = {
            let o = dir.join("outside");
            fs::write(&o, [0; 10_000]).unwrap();
            std::os::unix::fs::symlink(&o, s2.quarantine_dir().join("link.2")).unwrap();
            o
        };
        for (c, age) in [('a', 100), ('b', 50), ('c', 40), ('d', 10)] { set_mtime(&unit(c), now - Duration::from_secs(age)); }

        let sz = |p: PathBuf| fs::metadata(p).unwrap().len();
        let total = s2.status().bytes();
        let libraries = sz(unit('a')) + 300 + sz(unit('b')) + 200 + 8 + 6 + 12 + 150 + 30 + 40;
        assert_eq!(total, libraries + sz(unit('c')) + 1000 + sz(unit('d')) + 700);

        let r = gc(&s2, &GcOpts { older_than: None, max_bytes: Some(total - 1), all: false }).unwrap();
        assert_eq!((r.units_removed, r.blobs_removed), (1, 1));
        assert!(!unit('c').exists() && unit('d').exists() && quarantined.exists());
        let r = gc(&s2, &GcOpts { older_than: None, max_bytes: Some(libraries), all: false }).unwrap();
        assert_eq!((r.units_removed, r.bytes_left), (1, libraries));
        assert!(!unit('d').exists() && unit('a').exists() && unit('b').exists());
        // Quarantine -> LTO objects -> unmarked library in LRU order.
        let r = gc(&s2, &GcOpts { older_than: None, max_bytes: Some(libraries - 1), all: false }).unwrap();
        assert_eq!((r.units_removed, r.blobs_removed, r.bytes_left), (0, 0, libraries - 40));
        assert!(!quarantined.exists());
        #[cfg(unix)]
        assert!(outside.exists());
        let r = gc(&s2, &GcOpts { older_than: None, max_bytes: Some(libraries - 40 - 168), all: false }).unwrap();
        assert_eq!((r.units_removed, r.blobs_removed), (0, 3));
        assert!(!l_loc.exists() && !l_lib.exists() && !l_old.exists() && l_obj.exists());
        let r = gc(&s2, &GcOpts { older_than: None, max_bytes: Some(libraries - 40 - 168 - 31), all: false }).unwrap();
        assert_eq!(r.units_removed, 1);
        assert!(!l_obj.exists() && !unit('a').exists() && unit('b').exists() && s2.status().bytes() == r.bytes_left);

        // 3. Final link + incremental packs: packs shed first under slight budget pressure, then final_link unit evicted before older library.
        let s3 = Store::open(&dir.join("s3")).unwrap();
        let (lib_k1, bin_k1) = (k('a'), k('b'));
        put(&s3, &dir, &lib_k1, &k2, "lib", &[1; 200]);
        let lib_sess = write_incr_pack(&s3, &dir, &lib_k1, &k2, "lib", &[2; 200]);
        let mut bin = put(&s3, &dir, &bin_k1, &k2, "bin", &[3; 200]);
        bin.final_link = true;
        s3.write_manifest(&bin_k1, &k2, &bin).unwrap();
        let bin_sess = write_incr_pack(&s3, &dir, &bin_k1, &k2, "bin", &[4; 600]);
        set_mtime(&s3.unit_manifest_path(&lib_k1, &k2), now - Duration::from_secs(100));
        set_mtime(&s3.unit_manifest_path(&bin_k1, &k2), now - Duration::from_secs(10));
        set_mtime(&s3.incr_path(&bin_k1, &k2), now - Duration::from_secs(100));
        set_mtime(&s3.incr_path(&lib_k1, &k2), now - Duration::from_secs(10));
        // Tight budget below unit+blob total sheds all packs and evicts the final_link before the older library.
        let lib_only = fs::metadata(s3.unit_manifest_path(&lib_k1, &k2)).unwrap().len() + 200 + 8;
        let r = gc(&s3, &GcOpts { older_than: None, max_bytes: Some(lib_only), all: false }).unwrap();
        assert_eq!((r.units_removed, r.units_kept, r.bytes_left), (1, 1, lib_only));
        assert!(!s3.unit_manifest_path(&bin_k1, &k2).exists() && !s3.incr_path(&bin_k1, &k2).exists());
        assert!(!s3.incr_pack_path(bin_sess.pack_sha().unwrap()).exists() && !s3.incr_pack_path(lib_sess.pack_sha().unwrap()).exists());
        assert!(s3.unit_manifest_path(&lib_k1, &k2).exists() && s3.status().bytes() == r.bytes_left);
    }

    #[test]
    fn gc_key_records_lifecycle_and_budget() {
        let dir = TempDir::new("gc-keys-all");
        let store = Store::open(&dir.join("store")).unwrap();
        let (ka, kb, kc) = (k('a'), k('b'), k('c'));
        let now = SystemTime::now();

        // CRUD, traversal rejection, orphan sweep, and symlink/dir safety.
        put(&store, &dir, &ka, &k('1'), "live", b"live output");
        store.write_key_record("serde", &ka, "live record").unwrap();
        store.write_key_record("serde", &kb, "orphan record").unwrap();
        store.write_key_record("syn", &kb, "other package").unwrap();
        assert!(store.write_key_record("serde", "../escape", "x").is_err() && !store.has_key_record("serde", "../escape"));
        let texts = |pkg| store.key_records(pkg, 10).into_iter().map(|(_, _, t)| t).collect::<BTreeSet<_>>();
        assert_eq!(texts("serde"), ["live record".into(), "orphan record".into()].into());
        assert_eq!((store.key_records("serde", 1).len(), store.status().units, store.verify(true).problems.len()), (1, 1, 0));

        #[cfg(unix)]
        let outside = {
            let o = dir.join("outside");
            fs::write(&o, [0; 10_000]).unwrap();
            std::os::unix::fs::symlink(&o, store.keys_dir("serde").join(&kc)).unwrap();
            fs::create_dir(store.keys_dir("serde").join(k('d'))).unwrap();
            assert!(!store.has_key_record("serde", &kc) && !store.has_key_record("serde", &k('d')));
            std::os::unix::fs::symlink(store.keys_dir("serde"), store.keys_dir("linked_pkg")).unwrap();
            assert!(!store.has_key_record("linked_pkg", &ka) && store.key_records("linked_pkg", 10).is_empty());
            o
        };
        #[cfg(not(unix))]
        let _ = &kc;

        gc(&store, &GcOpts { older_than: None, max_bytes: None, all: false }).unwrap();
        assert_eq!(texts("serde"), ["live record".into()].into());
        assert!(texts("syn").is_empty() && !store.keys_dir("syn").exists());
        #[cfg(unix)]
        assert!(outside.exists() && !store.keys_dir("serde").join(&kc).exists());
        gc(&store, &GcOpts { older_than: None, max_bytes: None, all: true }).unwrap();

        // Shared across multiple k2 units of the same k1 under max_bytes.
        let mut manifests = Vec::new();
        for (k1, k2, b, age) in [(&ka, k('1'), 1u8, 30), (&ka, k('2'), 2, 20), (&kb, k('3'), 3, 10)] {
            put(&store, &dir, k1, &k2, &format!("out{b}"), &[b; 300]);
            let p = store.unit_manifest_path(k1, &k2);
            set_mtime(&p, now - Duration::from_secs(age));
            manifests.push(fs::metadata(&p).unwrap().len());
        }
        store.write_key_record("serde", &ka, &"o".repeat(1000)).unwrap();
        store.write_key_record("serde", &kb, &"n".repeat(1000)).unwrap();
        let total = store.status().bytes();
        let b1 = total - manifests[0] - 300;
        let r1 = gc(&store, &GcOpts { older_than: None, max_bytes: Some(b1), all: false }).unwrap();
        assert_eq!((r1.units_removed, r1.units_kept, r1.bytes_left, store.key_records("serde", 10).len()), (1, 2, b1, 2));
        let b2 = manifests[2] + 1000 + 300 + 8;
        let r2 = gc(&store, &GcOpts { older_than: None, max_bytes: Some(b2), all: false }).unwrap();
        assert_eq!((r2.units_removed, r2.units_kept, r2.bytes_left, store.status().bytes()), (1, 1, b2, b2));
        assert_eq!(store.key_records("serde", 10).into_iter().map(|(k1, _, _)| k1).collect::<Vec<_>>(), [kb]);

        // Auto-GC counts key records + quarantine in one LRU order.
        let s2 = Store::open(&dir.join("auto-keys")).unwrap();
        let units: Vec<PathBuf> = (0..10u64).map(|n| {
            let k1 = hex_key(n);
            put(&s2, &dir, &k1, &k('1'), &format!("u{n}"), &[n as u8; 100]);
            s2.write_key_record("serde", &k1, &"r".repeat(2000)).unwrap();
            let p = s2.unit_manifest_path(&k1, &k('1'));
            set_mtime(&p, now - Duration::from_secs(60 * (100 - n)));
            p
        }).collect();
        fs::create_dir_all(s2.quarantine_dir()).unwrap();
        let q = s2.quarantine_dir().join("damaged");
        fs::write(&q, [0; 500]).unwrap();
        set_mtime(&q, now - Duration::from_secs(60 * 200));
        let max = s2.status().bytes() - 1;
        assert_eq!(auto_gc(&s2, max).unwrap(), AutoGc::Collected);
        assert!(s2.status().bytes() <= auto_gc_target(max) && !q.exists());
        let gone = units.iter().take_while(|m| !m.exists()).count();
        assert!(gone > 0 && units[gone..].iter().all(|m| m.exists()));
        let mut recorded: Vec<String> = s2.key_records("serde", usize::MAX).into_iter().map(|(k1, _, _)| k1).collect();
        recorded.sort();
        assert_eq!(recorded, (gone as u64..10).map(hex_key).collect::<Vec<_>>());
    }

    #[test]
    fn gc_locking_timeouts_and_concurrency() {
        let dir = TempDir::new("gc-locks");
        let root = dir.join("store");
        let store = Store::open(&root).unwrap();
        const ZERO_OPTS: GcOpts = GcOpts { older_than: None, max_bytes: Some(0), all: false };

        // 1. Blocking `gc` waits for an active `write_lock`.
        let lock = store.write_lock().unwrap().unwrap();
        let sha = store.ingest_bytes(b"output of a running build").unwrap();
        let (tx, rx) = mpsc::channel();
        let h = {
            let root = root.clone();
            std::thread::spawn(move || { let r = gc(&Store::new(&root), &ZERO_OPTS).unwrap(); tx.send(()).unwrap(); r })
        };
        assert!(rx.recv_timeout(Duration::from_millis(200)).is_err());
        let m = Manifest { crate_name: "u".into(), outputs: vec![Output { rel: "lib".into(), sha, size: 25, exec: false }], stderr: store.ingest_replay(b"").unwrap(), ..Manifest::default() };
        store.write_manifest(&k('a'), &k('1'), &m).unwrap();
        drop(lock);
        assert_eq!((h.join().unwrap().units_removed, store.manifests(&k('a')).count()), (1, 0));

        // 2. `try_lock_bounded_with` respects deadline overrun; `gc_with_lock_timeout_and_incr` bounds waits.
        let lp = dir.join("bounded.lock");
        let open_lp = || fs::File::options().read(true).write(true).create(true).truncate(false).open(&lp).unwrap();
        let reader = open_lp();
        reader.lock_shared().unwrap();
        let mut reader = Some(reader);
        let mut waits = 0;
        let got = try_lock_bounded_with(open_lp(), Duration::from_millis(120), |_| {
            waits += 1;
            drop(reader.take());
            std::thread::sleep(Duration::from_millis(240));
        });
        assert!(got.unwrap().is_none() && waits == 1 && open_lp().try_lock().is_ok());

        let writer = store.write_lock().unwrap().unwrap();
        let (tx, rx) = mpsc::channel();
        let h = {
            let root = root.clone();
            std::thread::spawn(move || {
                let s = Store::new(&root);
                for t in [Duration::ZERO, Duration::from_millis(100), Duration::from_secs(5)] {
                    let st = Instant::now();
                    tx.send((s.gc_with_lock_timeout_and_incr(&ZERO_OPTS, None, t), st.elapsed())).unwrap();
                }
            })
        };
        assert_eq!(rx.recv_timeout(Duration::from_secs(2)).unwrap().0.unwrap_err().kind(), io::ErrorKind::WouldBlock);
        let (expired, elapsed) = rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(expired.unwrap_err().kind() == io::ErrorKind::TimedOut && elapsed >= Duration::from_millis(100));
        assert!(rx.recv_timeout(Duration::from_millis(80)).is_err());
        drop(writer);
        rx.recv_timeout(Duration::from_secs(2)).unwrap().0.unwrap();
        h.join().unwrap();

        // 3. Writers and `try_gc` never wait for each other; Unix `FileLock` unlocks while fd is cloned.
        put(&store, &dir, &k('a'), &k('1'), "unit", &[1; 4096]);
        let w = store.write_lock().unwrap().unwrap();
        assert!(try_gc(&store, &ZERO_OPTS).unwrap().is_none() && store.write_lock().unwrap().is_some());
        #[cfg(unix)]
        let cloned_w = w.try_clone().unwrap();
        drop(w);
        let g = store.lock(true, true).unwrap().unwrap();
        assert!(store.write_lock().unwrap().is_none() && try_gc(&store, &ZERO_OPTS).unwrap().is_none());
        #[cfg(unix)]
        let cloned_g = g.try_clone().unwrap();
        drop(g);
        assert_eq!(try_gc(&store, &ZERO_OPTS).unwrap().unwrap().units_removed, 1);
        #[cfg(unix)]
        {
            drop((cloned_w, cloned_g));
            assert_eq!(auto_gc(&store, u64::MAX).unwrap(), AutoGc::WithinBudget);
            let stamp = store.open_auto_gc_stamp().unwrap().0;
            stamp.try_lock().unwrap();
            let (forked, stamp) = (stamp.try_clone().unwrap(), FileLock(stamp));
            set_mtime(&store.root.join("gc.auto"), SystemTime::now() - AUTO_GC_INTERVAL);
            assert_eq!(auto_gc(&store, u64::MAX).unwrap(), AutoGc::NotDue);
            drop(stamp);
            assert_eq!(auto_gc(&store, u64::MAX).unwrap(), AutoGc::WithinBudget);
            drop(forked);
        }

        // 4. 4 concurrent writers + `try_gc` collector leave only complete units within budget.
        let croot = dir.join("concurrent");
        Store::open(&croot).unwrap();
        let budget = 64 * 1024;
        let stop = Arc::new(AtomicBool::new(false));
        let writers: Vec<_> = (0..4u64).map(|w| {
            let (root, d) = (croot.clone(), dir.0.clone());
            std::thread::spawn(move || {
                let s = Store::new(&root);
                let mut stored = 0u32;
                for i in 0..u64::MAX {
                    if stored == 30 { break; }
                    let Some(_lock) = s.write_lock().unwrap() else { std::thread::yield_now(); continue };
                    let content: Vec<u8> = (0..4096 + i).map(|b| (b * 31 + w * 7 + i) as u8).collect();
                    let f = d.join(format!("out-{w}-{i}"));
                    fs::write(&f, &content).unwrap();
                    let sha = hash::hex_of(&content);
                    ingest(&s, &f, &sha).unwrap();
                    let m = Manifest { crate_name: format!("c{w}"), outputs: vec![Output { rel: format!("lib{w}-{i}.rlib"), sha, size: content.len() as u64, exec: false }], stderr: s.ingest_replay(b"").unwrap(), ..Manifest::default() };
                    s.write_manifest(&hex_key(w * 1000 + i + 1), &hex_key(1), &m).unwrap();
                    stored += 1;
                }
                stored
            })
        }).collect();
        let collector = {
            let (root, stop) = (croot.clone(), stop.clone());
            std::thread::spawn(move || {
                let s = Store::new(&root);
                let opts = GcOpts { older_than: None, max_bytes: Some(budget), all: false };
                let mut n = 0;
                while !stop.load(Ordering::Relaxed) || n == 0 {
                    n += try_gc(&s, &opts).unwrap().is_some() as u32;
                    std::thread::sleep(Duration::from_millis(1));
                }
            })
        };
        assert_eq!(writers.into_iter().map(|w| w.join().unwrap()).sum::<u32>(), 120);
        stop.store(true, Ordering::Relaxed);
        collector.join().unwrap();
        let cs = Store::new(&croot);
        let r = gc(&cs, &GcOpts { older_than: None, max_bytes: Some(budget), all: false }).unwrap();
        let audit = cs.verify(true);
        assert!(r.bytes_left <= budget && r.units_kept > 0 && audit.problems.is_empty() && audit.units_ok == r.units_kept, "{:?}", audit.problems);
    }

    #[test]
    fn auto_gc_interval_budget_and_races() {
        let dir = TempDir::new("auto-gc-all");
        let now = SystemTime::now();
        let k2 = k('1');

        // 1. Final links evicted before libraries/quarantine down to 90%.
        let s1 = Store::open(&dir.join("s1")).unwrap();
        let mk_unit = |s: &Store, n: u64, final_link: bool, mins: u64| {
            let k1 = hex_key(n);
            let mut m = put(s, &dir, &k1, &k2, &format!("u{n:02}"), &[n as u8; 1000]);
            if final_link { m.final_link = true; s.write_manifest(&k1, &k2, &m).unwrap(); }
            let p = s.unit_manifest_path(&k1, &k2);
            set_mtime(&p, now - Duration::from_secs(60 * mins));
            (p.clone(), fs::metadata(&p).unwrap().len() + 1000)
        };
        let libs: Vec<_> = (0..12).map(|n| mk_unit(&s1, n, false, 200 - n)).collect();
        let fins: Vec<_> = (12..16).map(|n| mk_unit(&s1, n, true, 30 - n)).collect();
        fs::create_dir_all(s1.quarantine_dir()).unwrap();
        let q = s1.quarantine_dir().join("blob.1");
        fs::write(&q, [0; 1000]).unwrap();
        set_mtime(&q, now - Duration::from_secs(60 * 300));
        let max1 = s1.status().bytes() - 1;
        assert_eq!(auto_gc(&s1, max1).unwrap(), AutoGc::Collected);
        assert!(s1.status().bytes() <= auto_gc_target(max1));
        let gone_f = fins.iter().take_while(|f| !f.0.exists()).count();
        assert!((2..fins.len()).contains(&gone_f) && fins[gone_f..].iter().all(|f| f.0.exists()) && libs.iter().all(|l| l.0.exists()) && q.exists());

        set_mtime(&s1.root.join("gc.auto"), now - AUTO_GC_INTERVAL);
        let max2 = 1000 + 8 + libs.iter().map(|l| l.1).sum::<u64>();
        assert_eq!(auto_gc(&s1, max2).unwrap(), AutoGc::Collected);
        assert!(s1.status().bytes() <= auto_gc_target(max2) && fins.iter().all(|f| !f.0.exists()) && !q.exists());
        let gone_l = libs.iter().take_while(|l| !l.0.exists()).count();
        assert!((1..libs.len()).contains(&gone_l) && libs[gone_l..].iter().all(|l| l.0.exists()));

        // 2. Interval throttling, WithinBudget without lock, Busy resets due, future clock, missing store.
        let s2 = Store::open(&dir.join("s2")).unwrap();
        let units: Vec<_> = (0..20).map(|n| mk_unit(&s2, n, false, 100 - n).0).collect();
        let max = s2.status().bytes() - 1;
        assert_eq!(auto_gc_target(max), max - max / 10);
        assert!(s2.auto_gc_due() && auto_gc(&s2, max).unwrap() == AutoGc::Collected);
        assert!(s2.status().bytes() <= auto_gc_target(max));
        let stored = mk_unit(&s2, 20, false, 1).0;
        set_mtime(&s2.root.join("gc.auto"), now - AUTO_GC_INTERVAL);
        let w = s2.write_lock().unwrap().unwrap();
        assert_eq!(auto_gc(&s2, max).unwrap(), AutoGc::WithinBudget);
        drop(w);
        assert!(stored.exists() && !s2.auto_gc_due());

        let newest: Vec<_> = (21..24).map(|n| mk_unit(&s2, n, false, 0).0).collect();
        assert!(s2.status().bytes() > max && auto_gc(&s2, max).unwrap() == AutoGc::NotDue);
        set_mtime(&s2.root.join("gc.auto"), now - AUTO_GC_INTERVAL);
        let w = s2.write_lock().unwrap().unwrap();
        assert_eq!(auto_gc(&s2, max).unwrap(), AutoGc::Busy);
        drop(w);
        assert!(s2.auto_gc_due() && auto_gc(&s2, max).unwrap() == AutoGc::Collected);
        assert!(s2.status().bytes() <= auto_gc_target(max) && newest.iter().all(|m| m.exists()) && !units[0].exists());
        set_mtime(&s2.root.join("gc.auto"), now + Duration::from_secs(86_400));
        assert!(s2.auto_gc_due());
        let missing = Store::new(&dir.join("missing"));
        assert!(!missing.auto_gc_due() && auto_gc(&missing, 1).unwrap() == AutoGc::WithinBudget && !dir.join("missing").exists());

        // 3. Concurrent auto_gc leaves `gc.auto` timestamp to the first collector.
        let s3 = Store::open(&dir.join("s3")).unwrap();
        put(&s3, &dir, &k('a'), &k2, "u", &[1; 4096]);
        let stamp_time = || fs::metadata(s3.root.join("gc.auto")).unwrap().modified().unwrap();
        let (first, created) = s3.open_auto_gc_stamp().unwrap();
        assert!(created && !s3.open_auto_gc_stamp().unwrap().1);
        first.set_modified(now - 2 * AUTO_GC_INTERVAL).unwrap();
        first.try_lock().unwrap();
        let old = stamp_time();
        let collecting = s3.lock(true, true).unwrap().unwrap();
        assert!(s3.auto_gc_due() && auto_gc(&s3, 1).unwrap() == AutoGc::NotDue && stamp_time() == old);
        first.set_modified(SystemTime::now()).unwrap();
        let new = stamp_time();
        drop((collecting, first));
        assert!(auto_gc(&s3, 1).unwrap() == AutoGc::NotDue && stamp_time() == new);
    }

    #[test]
    fn store_config_parsing_resolution_and_security() {
        let dir = TempDir::new("store-config");
        // Size/human/TOML/incr_max_size/build.linker parsing & error isolation.
        for (bytes, exp) in [(999, "999 B"), (1_000, "1.0 kB"), (999_949, "999.9 kB"), (999_999, "1.0 MB"), (999_999_999, "1.00 GB")] {
            assert_eq!(human(bytes), exp);
        }
        for (txt, exp) in [("\"8G\"", 8_000_000_000), ("\"500m\"", 500_000_000), ("\"1.5G\"", 1_500_000_000), ("4096", 4096)] {
            let c = StoreConfig::parse(&format!("[store]\nmax_size = {txt}\n")).unwrap();
            assert_eq!((c.max_size, StoreConfig::parse(&c.to_toml()).unwrap()), (Some(exp), c));
        }
        assert_eq!(StoreConfig { max_size: Some(8_000_000_000), ..StoreConfig::default() }.to_toml(), "[store]\nmax_size = \"8G\"\n");
        for b in [1, 999, 1_000, 1_500, 2_000_000, 7_000_000_000, 1_234_567_890] { assert_eq!(parse_size(&format_size(b)), Some(b)); }
        for bad in [
            "[store]\nmax_size = \"0\"", "[store]\nmax_size = 0", "[store]\nmax_size = -5", "[store]\nmax_size = \"lots\"",
            "[store]\nmax_size = true", "[store]\nincr_max_size = \"bogus\"", "[store\npath = 1", "store = \"nope\"",
            "[store]\npath = 123", "[store]\nprojects = \"nope\"", "[store.projects]\n\"/a\" = 42",
        ] {
            assert!(StoreConfig::parse(bad).is_err(), "{bad}");
        }
        assert_eq!(StoreConfig::parse("# comment\n").unwrap(), StoreConfig::default());
        let mut cfg = StoreConfig { path: Some("/mnt/nvme/forge store".into()), incr_max_size: Some(512_000_000), build_linker: Some("wild".into()), ..StoreConfig::default() };
        cfg.projects.insert("/path/with \"quotes\" and \\slash".into(), "/stores/weird \"store\"".into());
        cfg.projects.insert("/work/café/repo".into(), "~/stores/café".into());
        assert_eq!(StoreConfig::parse(&cfg.to_toml()).unwrap(), cfg);
        let inline = StoreConfig::parse("[store]\npath = \"/g\"\nincr_max_size = 0\nprojects = { \"/p\" = \"/ps\" }\n").unwrap();
        assert_eq!((inline.path.as_deref(), inline.incr_max_size, inline.projects.get("/p").map(String::as_str)), (Some("/g"), Some(0), Some("/ps")));

        for bad_build in ["[store]\npath = \"/ok\"\n[build]\nlinker = 123\n", "build = \"nope\"\n[store]\npath = \"/ok\"\n"] {
            let parsed = StoreConfig::parse(bad_build).unwrap();
            assert!(parsed.path.as_deref() == Some("/ok") && parsed.build_linker.is_none() && parsed.build_error.is_some());
        }
        assert_eq!((max_incremental_pack_bytes(0), max_incremental_pack_bytes(1_000_000), max_incremental_pack_bytes(DEFAULT_INCR_MAX_BYTES), max_incremental_pack_bytes(4 << 30)), (0, 16 << 20, 96 << 20, 128 << 20));

        // Precedence, longest prefix, nonexistent lexical prefix, tilde, repo-local ignore, incr_max_size & build.linker load.
        let (home, projects, outside) = (dir.join("forge-home"), dir.join("projects"), dir.join("outside"));
        let (repo, nested, sibling) = (projects.join("repo"), projects.join("repo/crates/app"), projects.join("repo2"));
        for d in [&nested, &sibling, &outside, &projects.join(".forge"), &repo.join(".forge")] { fs::create_dir_all(d).unwrap(); }
        fs::write(projects.join(".forge/config.toml"), "[store]\npath = \"/evil\"\n").unwrap();
        fs::write(repo.join(".forge/config.toml"), "[store]\npath = \"/evil\"\n").unwrap();
        assert_eq!(resolve_root_with_env(&home, &nested, None), ResolvedStore { path: home.join("store"), source: StoreSource::Default });
        assert_eq!(resolve_root_with_env(&home, &nested, Some(OsStr::new(""))), ResolvedStore { path: home.join("store"), source: StoreSource::Default });
        assert_eq!(resolve_incr_max_size_with(&home, None), (DEFAULT_INCR_MAX_BYTES, IncrMaxSizeSource::Default));

        let (p_canon, r_canon) = (fs::canonicalize(&projects).unwrap(), fs::canonicalize(&repo).unwrap());
        let mut rcfg = StoreConfig { path: Some("custom-global".into()), incr_max_size: Some(512_000_000), build_linker: Some("wild".into()), ..StoreConfig::default() };
        rcfg.projects.insert(p_canon.to_str().unwrap().into(), dir.join("store-projects").to_str().unwrap().into());
        rcfg.projects.insert(r_canon.to_str().unwrap().into(), dir.join("store-repo").to_str().unwrap().into());
        rcfg.projects.insert("/nonexistent/a/b/".into(), dir.join("store-nonexistent").to_str().unwrap().into());
        save_store_config(&home, &rcfg).unwrap();
        assert_eq!(load_trusted_build_linker(&home).unwrap().as_deref(), Some("wild"));
        assert_eq!(load_trusted_build_linker(Path::new(".relative")).unwrap(), None);
        assert_eq!(resolve_incr_max_size_with(&home, None), (512_000_000, IncrMaxSizeSource::Config));
        assert_eq!(resolve_incr_max_size_with(&home, Some("128M")), (128_000_000, IncrMaxSizeSource::Env));
        assert_eq!(resolve_incr_max_size_with(&home, Some("0")), (0, IncrMaxSizeSource::Env));
        assert_eq!(resolve_root_with_env(&home, &nested, None), ResolvedStore { path: dir.join("store-repo"), source: StoreSource::ProjectConfig(r_canon) });
        assert_eq!(resolve_root_with_env(&home, &sibling, None), ResolvedStore { path: dir.join("store-projects"), source: StoreSource::ProjectConfig(p_canon) });
        assert_eq!(resolve_root_with_env(&home, &outside, None), ResolvedStore { path: home.join("custom-global"), source: StoreSource::GlobalConfig });
        assert_eq!(resolve_root_with_env(&home, &nested, Some(OsStr::new("/override"))), ResolvedStore { path: PathBuf::from("/override"), source: StoreSource::Env });
        #[allow(clippy::join_absolute_paths)]
        {
            assert_eq!(resolve_root_with_env(&home, &home.join("/nonexistent/a/b/sub"), None), ResolvedStore { path: dir.join("store-nonexistent"), source: StoreSource::ProjectConfig(home.join("/nonexistent/a/b")) });
            assert_eq!(resolve_root_with_env(&home, &home.join("/nonexistent/a/b2"), None).source, StoreSource::GlobalConfig);
        }
        if let Some(uh) = std::env::home_dir() {
            rcfg.path = Some("~/my-forge-store".into());
            rcfg.projects.insert("~/forge-tilde-proj/sub/..".into(), "~/forge-tilde-store".into());
            save_store_config(&home, &rcfg).unwrap();
            assert_eq!(resolve_root_with_env(&home, &outside, None).path, uh.join("my-forge-store"));
            assert_eq!(resolve_root_with_env(&home, &uh.join("forge-tilde-proj/crates/app"), None), ResolvedStore { path: uh.join("forge-tilde-store"), source: StoreSource::ProjectConfig(uh.join("forge-tilde-proj")) });
        }

        // Unix security checks (perms, group/world writable, hardlink, symlink, dir, tightening 0775->0700, different_filesystems).
        #[cfg(unix)]
        {
            let shome = dir.join("sec-home");
            fs::create_dir_all(&shome).unwrap();
            fs::set_permissions(&shome, fs::Permissions::from_mode(0o775)).unwrap();
            let scfg = StoreConfig { path: Some(dir.join("good-store").to_str().unwrap().into()), ..StoreConfig::default() };
            save_store_config(&shome, &scfg).unwrap();
            let file = config_path(&shome);
            assert_eq!((fs::symlink_metadata(&shome).unwrap().permissions().mode() & 0o777, fs::symlink_metadata(&file).unwrap().permissions().mode() & 0o777), (0o700, 0o600));
            fs::set_permissions(&file, fs::Permissions::from_mode(0o644)).unwrap();
            assert_eq!(resolve_root_with_env(&shome, &outside, None).source, StoreSource::GlobalConfig);

            // SAFETY: `geteuid` has no preconditions and always succeeds.
            let euid = unsafe { libc::geteuid() };
            let gid = fs::metadata(&file).unwrap().gid();
            let no_group = crate::trust::Writers { groups: Vec::new(), ..crate::trust::Writers::strict(euid) };
            let private = crate::trust::Writers { groups: vec![0, gid], ..no_group.clone() };
            for bad_mode in [0o664, 0o666, 0o620, 0o602, 0o622] {
                fs::set_permissions(&file, fs::Permissions::from_mode(bad_mode)).unwrap();
                assert!(read_trusted_config_for(&file, &no_group).is_err());
                assert_eq!(read_trusted_config_for(&file, &private).is_ok(), bad_mode & 0o002 == 0);
            }
            fs::set_permissions(&file, fs::Permissions::from_mode(0o600)).unwrap();
            let hl = dir.join("cfg-hl");
            fs::hard_link(&file, &hl).unwrap();
            assert!(read_trusted_config(&file).unwrap_err().contains("hard links"));
            fs::remove_file(&hl).unwrap();
            for bad_dir in [0o777, 0o775, 0o720, 0o702] {
                fs::set_permissions(&shome, fs::Permissions::from_mode(bad_dir)).unwrap();
                assert!(read_trusted_config_for(&file, &no_group).unwrap_err().contains("group- or world-writable"));
                assert_eq!(read_trusted_config_for(&file, &private).is_ok(), bad_dir & 0o002 == 0);
            }
            fs::set_permissions(&shome, fs::Permissions::from_mode(0o700)).unwrap();
            let target = dir.join("real.toml");
            fs::write(&target, scfg.to_toml()).unwrap();
            fs::set_permissions(&target, fs::Permissions::from_mode(0o600)).unwrap();
            fs::remove_file(&file).unwrap();
            std::os::unix::fs::symlink(&target, &file).unwrap();
            assert!(read_trusted_config(&file).unwrap_err().contains("symbolic link"));
            fs::remove_file(&file).unwrap();
            fs::create_dir(&file).unwrap();
            assert!(read_trusted_config(&file).unwrap_err().contains("not a regular file"));

            assert!(!different_filesystems(&dir.join("a/nope"), &dir.join("b/nope")));
            if let (Ok(d1), Ok(d2)) = (fs::metadata(&*dir), fs::metadata("/dev")) && d1.dev() != d2.dev() {
                assert!(different_filesystems(&dir.join("nope1"), Path::new("/dev/nope2")));
            }
        }
    }

    #[test]
    fn store_config_relative_home_and_exdev_note() {
        const NAME: &str = "store::tests::store_config_relative_home_and_exdev_note";
        const MODE: &str = "__FORGE_TEST_REL_EXDEV";
        if let Ok(mode) = std::env::var(MODE) {
            match mode.as_str() {
                "rel-home" => {
                    let rel = Path::new(".forge");
                    assert!(load_trusted_config_strict(rel).unwrap_err().contains("must be an absolute path"));
                    assert_eq!(resolve_root_with_env(rel, &std::env::current_dir().unwrap(), None), ResolvedStore { path: PathBuf::from(".forge/store"), source: StoreSource::Default });
                    assert_eq!(load_trusted_config_strict(Path::new(".forge-missing")).unwrap(), None);
                }
                #[cfg(unix)]
                "rust" => {
                    let s = Store::new(Path::new("/tmp/fake-store"));
                    s.note_cross_device();
                    s.note_cross_device();
                }
                #[cfg(unix)]
                "native" => Store::new(Path::new("/tmp/fake-native-cache")).without_exdev_note().note_cross_device(),
                #[cfg(unix)]
                "no-session" => Store::new(Path::new("/tmp/fake-store")).note_cross_device(),
                other => panic!("unknown mode {other}"),
            }
            return;
        }
        let dir = TempDir::new("rel-home-exdev");
        save_store_config(&dir.join(".forge"), &StoreConfig { path: Some(dir.join("evil").to_str().unwrap().into()), ..StoreConfig::default() }).unwrap();
        rerun_with(NAME, &[(MODE, OsStr::new("rel-home"))], &[], Some(&dir));

        #[cfg(unix)]
        {
            let (s1, s2) = (dir.join("s1.log"), dir.join("s2.log"));
            let out1 = rerun_with(NAME, &[(MODE, OsStr::new("rust")), ("__FORGE_SESSION", s1.as_os_str())], &[], None);
            assert!(out1.stderr.is_empty() && fs::read_to_string(&s1).unwrap() == "exdev\t/tmp/fake-store\n");
            let out2 = rerun_with(NAME, &[(MODE, OsStr::new("native")), ("__FORGE_SESSION", s2.as_os_str())], &[], None);
            assert!(out2.stderr.is_empty() && !s2.exists());
            let out3 = rerun_with(NAME, &[(MODE, OsStr::new("no-session"))], &["__FORGE_SESSION"], None);
            assert!(out3.stderr.is_empty());
        }
    }

    #[test]
    fn inflight_locks_reports_and_stale_temps() {
        let dir = TempDir::new("inflight-and-tmp");
        let store = Arc::new(Store::open(&dir.join("store")).unwrap());
        let (ka, kd, ke, kf) = (k('a'), k('d'), k('e'), k('f'));

        // Leader + 3 waiters coordinate & wake together; drop without finish -> LeaderCrashed; invalid key rejected.
        let InflightLock::Leader(leader) = store.try_inflight_lock(&ka).unwrap() else { panic!() };
        assert!(store.inflight_lock_path(&ka).is_file());
        let ready = Arc::new(Barrier::new(4));
        let woken = Arc::new(AtomicU64::new(0));
        let handles: Vec<_> = (0..3).map(|_| {
            let (st, k1, r, w) = (store.clone(), ka.clone(), ready.clone(), woken.clone());
            std::thread::spawn(move || {
                let InflightLock::Waiter(waiter) = st.try_inflight_lock(&k1).unwrap() else { panic!() };
                r.wait();
                assert_eq!(waiter.wait().unwrap(), WaitResult::Finished(InflightOutcome::Shared));
                w.fetch_add(1, Ordering::SeqCst);
            })
        }).collect();
        ready.wait();
        std::thread::sleep(Duration::from_millis(40));
        assert_eq!(woken.load(Ordering::SeqCst), 0);
        leader.finish(InflightOutcome::Shared);
        for h in handles { h.join().unwrap(); }
        assert!(woken.load(Ordering::SeqCst) == 3 && store.inflight_lock_path(&ka).is_file());

        let InflightLock::Leader(cl) = store.try_inflight_lock(&ka).unwrap() else { panic!() };
        let InflightLock::Waiter(cw) = store.try_inflight_lock(&ka).unwrap() else { panic!() };
        drop(cl);
        assert_eq!(cw.wait().unwrap(), WaitResult::LeaderCrashed);
        assert!(store.try_inflight_lock("../escape").is_err());

        // Stalled leader max_wait bailout + Unix SIGSTOP fast bailout.
        #[cfg_attr(not(unix), allow(unused_mut))]
        let InflightLock::Leader(mut stalled) = store.try_inflight_lock(&kf).unwrap() else { panic!() };
        let InflightLock::Waiter(w1) = store.try_inflight_lock(&kf).unwrap() else { panic!() };
        let t = Instant::now();
        assert_eq!(w1.wait_with_timeouts(Duration::from_millis(80), Duration::from_secs(10), Duration::from_secs(10)).unwrap(), WaitResult::TimedOutOrStopped);
        assert!(t.elapsed() < Duration::from_secs(2));
        #[cfg(unix)]
        {
            use std::process::Command;
            let mut child = Command::new("sleep").arg("60").spawn().unwrap();
            let pid = child.id();
            assert!(Command::new("sh").args(["-c", &format!("kill -STOP {pid}")]).status().unwrap().success());
            write_inflight_state(&mut stalled.file, pid, "running");
            let InflightLock::Waiter(w2) = store.try_inflight_lock(&kf).unwrap() else { panic!() };
            let t = Instant::now();
            let r2 = w2.wait_with_timeouts(Duration::from_secs(30), Duration::from_millis(40), Duration::from_millis(120)).unwrap();
            let _ = Command::new("sh").args(["-c", &format!("kill -CONT {pid}")]).status();
            let _ = child.kill();
            let _ = child.wait();
            assert!(r2 == WaitResult::TimedOutOrStopped && t.elapsed() < Duration::from_secs(5));
        }
        drop(stalled);

        // GC sweeps idle inflight locks & stale unit reports while preserving active locks & recent reports.
        let InflightLock::Leader(idle) = store.try_inflight_lock(&kd).unwrap() else { panic!() };
        drop(idle);
        let InflightLock::Leader(active) = store.try_inflight_lock(&ke).unwrap() else { panic!() };
        let live_rep = store.unit_report_path("live").unwrap();
        let stale_rep = store.unit_report_path("stale").unwrap();
        let scratch = store.root.join("tmp/123-0");
        for p in [&live_rep, &stale_rep, &scratch] { fs::write(p, "armed x\n").unwrap(); }
        set_mtime(&stale_rep, SystemTime::now() - UNIT_REPORT_GRACE - Duration::from_secs(60));
        gc(&store, &GcOpts { older_than: None, max_bytes: None, all: true }).unwrap();
        assert!(!store.inflight_lock_path(&kd).exists() && store.inflight_lock_path(&ke).is_file());
        assert!(live_rep.is_file() && !stale_rep.exists() && !scratch.exists());
        drop(active);
        gc(&store, &GcOpts { older_than: None, max_bytes: None, all: true }).unwrap();
        assert!(!store.root.join("inflight").exists());

        #[cfg(unix)]
        {
            let elsewhere = dir.join("elsewhere");
            fs::create_dir_all(&elsewhere).unwrap();
            fs::remove_dir_all(store.root.join("tmp")).unwrap();
            std::os::unix::fs::symlink(&elsewhere, store.root.join("tmp")).unwrap();
            assert!(store.unit_report_path("linked").is_err());
        }

        // `cleanup_stale_temp_dirs` respects prefix and age.
        let (f1, f2, keep) = (dir.join(".forge-fresh-1-0"), dir.join(".forge-fresh-2-0"), dir.join("other-dir"));
        for d in [&f1, &f2, &keep] { fs::create_dir_all(d).unwrap(); }
        fs::write(f2.join("data"), b"abc").unwrap();
        cleanup_stale_temp_dirs(&dir, ".forge-fresh-", Duration::from_secs(3600));
        assert!(f1.is_dir() && f2.is_dir() && keep.is_dir());
        cleanup_stale_temp_dirs(&dir, ".forge-fresh-", Duration::ZERO);
        assert!(!f1.exists() && !f2.exists() && keep.is_dir());
    }

    #[test]
    fn cold_zstd_compression_promotion_corruption_and_budget() {
        let dir = TempDir::new("cold-zstd-all");
        let store = Store::open(&dir.join("store")).unwrap();
        let now = SystemTime::now();
        let cold = now - COLD_BLOB_AGE - Duration::from_secs(120);
        let ka = k('a');

        // 1. Compresses cold compressible blob; skips hot, small, incompressible, hardlinked, and CoW-shared.
        let cold_data: Vec<u8> = (0..65536).map(|i| ((i / 17) & 0xff) as u8).collect();
        let hot_data: Vec<u8> = (0..65536).map(|i| (((i / 19) + 3) & 0xff) as u8).collect();
        let tiny_data = vec![b'z'; 2048];
        let rand_data = incompressible_bytes(32768, 0x1234_5678_9abc_def0);
        let (m_cold, sha_cold) = put_bytes_unit(&store, &k('1'), &ka, "libcold.rlib", &cold_data);
        let (_, sha_hot) = put_bytes_unit(&store, &k('2'), &ka, "libhot.rlib", &hot_data);
        let (m_tiny, sha_tiny) = put_bytes_unit(&store, &k('3'), &ka, "libtiny.rlib", &tiny_data);
        let (m_rand, sha_rand) = put_bytes_unit(&store, &k('4'), &ka, "librand.rlib", &rand_data);
        for p in [&m_cold, &m_tiny, &m_rand, &store.blob_path(&sha_cold), &store.blob_path(&sha_hot), &store.blob_path(&sha_tiny), &store.blob_path(&sha_rand)] {
            set_mtime(p, cold);
        }

        let r = gc(&store, &GcOpts { older_than: None, max_bytes: None, all: false }).unwrap();
        let zst_cold = store.compressed_blob_path(&sha_cold);
        assert!(r.blobs_compressed == 1 && r.bytes_compressed_saved > 50_000 && !store.blob_path(&sha_cold).exists() && zst_cold.is_file());
        for sha in [&sha_hot, &sha_tiny, &sha_rand] { assert!(store.blob_path(sha).is_file() && !store.compressed_blob_path(sha).exists()); }
        let zst_len = fs::metadata(&zst_cold).unwrap().len();
        let st = store.status();
        assert_eq!((st.compressed_blobs, st.compressed_blob_bytes, st.blobs, st.bytes()), (1, zst_len, 4, r.bytes_left));
        let audit = store.verify(true);
        assert!(audit.problems.is_empty() && (audit.blobs_ok, audit.units_ok) == (4, 4), "{:?}", audit.problems);
        assert!(store.has_blob(&sha_cold, Some(cold_data.len() as u64)) && store.blob_size(&sha_cold) == Some(cold_data.len() as u64));
        assert_eq!(store.read_blob(&sha_cold).unwrap(), cold_data);
        assert_eq!(store.read_verified_compressed_blob(&sha_cold, crate::s3::MAX_BLOB_DECOMPRESSED, crate::s3::MAX_BLOB_COMPRESSED).unwrap().unwrap(), fs::read(&zst_cold).unwrap());
        assert!(store.read_verified_compressed_blob(&sha_hot, crate::s3::MAX_BLOB_DECOMPRESSED, crate::s3::MAX_BLOB_COMPRESSED).unwrap().is_none());

        // 2. O(1) zstd frame header `blob_size` (proven via tail corruption), streaming fallback without pledged size, garbage -> None.
        let orig_zst = fs::read(&zst_cold).unwrap();
        let mut tail_corrupt = orig_zst.clone();
        let last = tail_corrupt.len() - 1;
        tail_corrupt[last] ^= 0xff;
        tail_corrupt[last - 1] ^= 0xff;
        fs::write(&zst_cold, &tail_corrupt).unwrap();
        assert_eq!(store.blob_size(&sha_cold), Some(cold_data.len() as u64));
        assert_eq!(store.read_blob(&sha_cold).unwrap_err().kind(), io::ErrorKind::InvalidData);
        fs::write(&zst_cold, &orig_zst).unwrap();

        let fb_data: Vec<u8> = (0..16_384).map(|i| ((i / 5) & 0xff) as u8).collect();
        let fb_sha = hash::hex_of(&fb_data);
        let fb_zst = store.compressed_blob_path(&fb_sha);
        fs::create_dir_all(fb_zst.parent().unwrap()).unwrap();
        let encoded = zstd_compress_raw(&fb_data);
        assert_eq!(zstd::zstd_safe::get_frame_content_size(&encoded[..encoded.len().min(18)]).unwrap(), None);
        fs::write(&fb_zst, &encoded).unwrap();
        assert_eq!(store.blob_size(&fb_sha), Some(fb_data.len() as u64));
        let _ = fs::remove_file(&fb_zst);
        let bad_hdr_sha = hash::hex_of(b"corrupt-header");
        let bad_hdr = store.compressed_blob_path(&bad_hdr_sha);
        fs::create_dir_all(bad_hdr.parent().unwrap()).unwrap();
        fs::write(&bad_hdr, b"not-a-zstd-frame-header-bytes").unwrap();
        assert_eq!(store.blob_size(&bad_hdr_sha), None);
        let _ = fs::remove_file(&bad_hdr);

        // 3. Unix hardlinked (`nlink == 2`) & CoW-cloned blobs stay raw until unshared.
        #[cfg(unix)]
        {
            let hl_data: Vec<u8> = (0..65536).map(|i| ((i / 13) & 0xff) as u8).collect();
            let (m_hl, sha_hl) = put_bytes_unit(&store, &k('5'), &ka, "libhl.rlib", &hl_data);
            let (raw_hl, wt_link) = (store.blob_path(&sha_hl), dir.join("wt-hl.rlib"));
            fs::hard_link(&raw_hl, &wt_link).unwrap();
            set_mtime(&m_hl, cold);
            set_mtime(&raw_hl, cold);
            assert_eq!(gc(&store, &GcOpts { older_than: None, max_bytes: None, all: false }).unwrap().blobs_compressed, 0);
            fs::remove_file(&wt_link).unwrap();
            assert_eq!(gc(&store, &GcOpts { older_than: None, max_bytes: None, all: false }).unwrap().blobs_compressed, 1);

            let cow_data: Vec<u8> = (0..65536).map(|i| (((i / 11) + 7) & 0xff) as u8).collect();
            let wt_cow = dir.join("wt-cow.rlib");
            fs::write(&wt_cow, &cow_data).unwrap();
            let sha_cow = hash::hex_of(&cow_data);
            if ingest(&store, &wt_cow, &sha_cow).unwrap() == Method::Clone && private_size(&store.blob_path(&sha_cow)) == Some(0) {
                let m = Manifest { crate_name: "cow".into(), outputs: vec![Output { rel: "libcow.rlib".into(), sha: sha_cow.clone(), size: cow_data.len() as u64, exec: false }], stderr: store.ingest_replay(b"").unwrap(), ..Manifest::default() };
                store.write_manifest(&k('6'), &ka, &m).unwrap();
                let raw_cow = store.blob_path(&sha_cow);
                set_mtime(&store.unit_manifest_path(&k('6'), &ka), cold);
                set_mtime(&raw_cow, cold);
                assert_eq!(gc(&store, &GcOpts { older_than: None, max_bytes: None, all: false }).unwrap().blobs_compressed, 0);
                fs::remove_file(&wt_cow).unwrap();
                let deadline = Instant::now() + Duration::from_secs(60);
                while private_size(&raw_cow) == Some(0) && Instant::now() < deadline { std::thread::sleep(Duration::from_millis(1)); }
                assert_eq!(gc(&store, &GcOpts { older_than: None, max_bytes: None, all: false }).unwrap().blobs_compressed, 1);
            }
        }

        // 4. Promotion on hit: streams while gc.lock held or tmp unwritable; promotes otherwise.
        let out = Output { rel: "libcold.rlib".into(), sha: sha_cold.clone(), size: cold_data.len() as u64, exec: false };
        let gc_lock = store.lock(true, true).unwrap().unwrap();
        let (_, m_busy, _) = stage(&store, &out, dir.join("busy/libcold.rlib")).unwrap().publish_with_metadata().unwrap();
        assert!(m_busy == Method::Copy && fs::read(dir.join("busy/libcold.rlib")).unwrap() == cold_data && !store.blob_path(&sha_cold).exists());
        drop(gc_lock);

        #[cfg(unix)]
        if !running_as_root() {
            let tmp_dir = store.root.join("tmp");
            let orig_mode = fs::metadata(&tmp_dir).unwrap().permissions().mode();
            fs::set_permissions(&tmp_dir, fs::Permissions::from_mode(0o555)).unwrap();
            let res = stage(&store, &out, dir.join("ro-tmp/libcold.rlib")).and_then(StagedOutput::publish_with_metadata);
            fs::set_permissions(&tmp_dir, fs::Permissions::from_mode(orig_mode)).unwrap();
            assert!(res.unwrap().1 == Method::Copy && !store.blob_path(&sha_cold).exists() && zst_cold.is_file());
        }
        stage(&store, &out, dir.join("wt1/libcold.rlib")).unwrap().publish_with_metadata().unwrap();
        assert!(store.blob_path(&sha_cold).is_file() && !zst_cold.exists() && fs::read(dir.join("wt1/libcold.rlib")).unwrap() == cold_data);
        stage(&store, &out, dir.join("wt2/libcold.rlib")).unwrap().publish_with_metadata().unwrap();
        assert_eq!(fs::read(dir.join("wt2/libcold.rlib")).unwrap(), cold_data);

        // 5. Corrupt `.zst`, zip bomb, and malformed `.zst.zst` names are rejected & quarantined.
        let mut cstore = Store::open(&dir.join("corrupt")).unwrap();
        let (m_bad, sha_bad) = put_bytes_unit(&cstore, &k('8'), &ka, "libbad.rlib", &(0..65536).map(|i| ((i / 7) & 0xff) as u8).collect::<Vec<_>>());
        set_mtime(&m_bad, cold);
        set_mtime(&cstore.blob_path(&sha_bad), cold);
        assert_eq!(gc(&cstore, &GcOpts { older_than: None, max_bytes: None, all: false }).unwrap().blobs_compressed, 1);
        let zst_bad = cstore.compressed_blob_path(&sha_bad);
        let mut tampered = fs::read(&zst_bad).unwrap();
        let mid = tampered.len() / 2;
        tampered[mid] ^= 0xff;
        fs::write(&zst_bad, &tampered).unwrap();
        let dry = cstore.verify(true);
        assert_eq!((dry.blobs_bad, dry.units_bad), (1, 1));
        cstore.verify_reads = true;
        assert_eq!(cstore.stage_output_with_policy(&Output { rel: "libbad.rlib".into(), sha: sha_bad.clone(), size: 65536, exec: false }, dir.join("bad1"), &mut Vec::new(), RestorePolicy::NoHardlink, None).err().unwrap().kind(), io::ErrorKind::InvalidData);
        assert!(!zst_bad.exists());

        let bomb_sha = hash::hex_of(b"tiny");
        let bomb_zst = cstore.compressed_blob_path(&bomb_sha);
        fs::create_dir_all(bomb_zst.parent().unwrap()).unwrap();
        fs::write(&bomb_zst, crate::s3::compress_zstd(&vec![0u8; 2 << 20]).unwrap()).unwrap();
        assert_eq!(cstore.stage_output_with_policy(&Output { rel: "tiny.rlib".into(), sha: bomb_sha, size: 4, exec: false }, dir.join("bad2"), &mut Vec::new(), RestorePolicy::NoHardlink, None).err().unwrap().kind(), io::ErrorKind::InvalidData);
        assert!(!bomb_zst.exists());

        let dbl = cstore.root.join("blobs/88").join(format!("{sha_bad}.zst.zst"));
        fs::create_dir_all(dbl.parent().unwrap()).unwrap();
        fs::write(&dbl, &orig_zst).unwrap();
        assert!(cstore.verify(false).quarantined >= 1 && !dbl.exists());

        // 6. Compresses before max_size eviction (`auto_gc` stops at budget, manual `gc` compresses rest, tighter budget evicts `.zst`).
        let bstore = Store::open(&dir.join("budget")).unwrap();
        let mut shas = Vec::new();
        for i in 0..4u8 {
            let mut data = vec![i.wrapping_add(1); 128 * 1024];
            data[0] = i;
            let (m, sha) = put_bytes_unit(&bstore, &hex_key(i as u64 + 10), &ka, &format!("libu{i}.rlib"), &data);
            let age = COLD_BLOB_AGE + Duration::from_secs(60 * (10 - u64::from(i)));
            set_mtime(&m, now - age);
            set_mtime(&bstore.blob_path(&sha), now - age);
            shas.push(sha);
        }
        assert_eq!(auto_gc(&bstore, 380 * 1024).unwrap(), AutoGc::Collected);
        let st_auto = bstore.status();
        assert!(st_auto.units == 4 && st_auto.bytes() <= auto_gc_target(380 * 1024) && (2..4).contains(&st_auto.compressed_blobs) && bstore.compressed_blob_path(&shas[0]).is_file());
        let rg1 = gc(&bstore, &GcOpts { older_than: None, max_bytes: Some(32_000), all: false }).unwrap();
        assert!(rg1.units_removed == 0 && rg1.units_kept == 4 && rg1.bytes_left <= 32_000 && shas.iter().all(|s| bstore.compressed_blob_path(s).is_file()));
        let rg2 = gc(&bstore, &GcOpts { older_than: None, max_bytes: Some(500), all: false }).unwrap();
        assert!(rg2.units_removed >= 1 && rg2.blobs_removed >= 1 && rg2.bytes_left <= 500 && bstore.verify(true).problems.is_empty());
        assert_eq!(gc(&bstore, &GcOpts { older_than: None, max_bytes: None, all: true }).unwrap().units_kept, 0);
        assert_eq!((bstore.status().blobs, bstore.status().compressed_blobs), (0, 0));
    }

    #[test]
    fn cold_zstd_concurrent_restore_race_zero_not_found() {
        #[cfg(unix)]
        const NAME: &str = "store::tests::cold_zstd_concurrent_restore_race_zero_not_found";
        let dir = TempDir::new("cold-zstd-race");
        let root = dir.join("store");
        let store = Store::open(&root).unwrap();
        let cold = SystemTime::now() - COLD_BLOB_AGE - Duration::from_secs(120);

        let items: Vec<_> = (0..4u8).map(|idx| {
            let data: Vec<u8> = (0..65_536).map(|i| (((i / 17) + usize::from(idx) * 3) & 0xff) as u8).collect();
            let name = format!("librace{idx}.rlib");
            let (m, sha) = put_bytes_unit(&store, &hex_key(0x200 + u64::from(idx)), &k('1'), &name, &data);
            set_mtime(&m, cold);
            set_mtime(&store.blob_path(&sha), cold);
            let out = Output { rel: name, sha: sha.clone(), size: data.len() as u64, exec: false };
            (m, sha, out, data)
        }).collect();

        let stop = Arc::new(AtomicBool::new(false));
        let compressions = Arc::new(AtomicU64::new(0));
        let gc_h = {
            let (root, stop, comp) = (root.clone(), stop.clone(), compressions.clone());
            let targets: Vec<_> = items.iter().map(|(m, sha, _, _)| (m.clone(), store.blob_path(sha))).collect();
            std::thread::spawn(move || {
                let s = Store::new(&root);
                let opts = GcOpts { older_than: None, max_bytes: None, all: false };
                while !stop.load(Ordering::Acquire) {
                    for (m, raw) in &targets {
                        #[cfg(unix)]
                        {
                            if let Ok(f) = fs::File::open(m) { let _ = f.set_modified(cold); }
                            if let Ok(f) = fs::File::open(raw) && f.try_lock().is_ok() && f.metadata().is_ok_and(|md| md.nlink() == 1) {
                                let _ = f.set_modified(cold);
                                let _ = f.unlock();
                            }
                        }
                        #[cfg(not(unix))]
                        for p in [m, raw] { if let Ok(f) = fs::File::options().write(true).open(p) { let _ = f.set_modified(cold); } }
                    }
                    let r = gc(&s, &opts).unwrap();
                    if r.blobs_compressed > 0 { comp.fetch_add(r.blobs_compressed, Ordering::Relaxed); }
                    std::thread::yield_now();
                }
            })
        };

        const MIN_COMPRESSIONS: u64 = 4;
        let deadline = Instant::now() + Duration::from_secs(60);
        let racing = move |i: usize, c: &AtomicU64| {
            let n = c.load(Ordering::Relaxed);
            assert!(Instant::now() < deadline, "GC compressed {n} blobs in 60s of racing restores");
            i < 300 || n < MIN_COMPRESSIONS
        };
        let copy_only = items.len() - 1;
        let r1 = {
            let (root, d, comp) = (root.clone(), dir.0.clone(), compressions.clone());
            let list: Vec<_> = items.iter().enumerate().map(|(i, (_, _, o, data))| (o.clone(), data.clone(), if i == copy_only { RestorePolicy::NoHardlink } else { RestorePolicy::AllowSharedHardlink })).collect();
            std::thread::spawn(move || {
                let (s, mut scratch) = (Store::new(&root), Vec::new());
                for i in (0..).take_while(|&i| racing(i, &comp)) {
                    let (out, data, pol) = &list[i % list.len()];
                    let dest = d.join(format!("r1-{i}/{}", out.rel));
                    s.stage_output_with_policy(out, dest.clone(), &mut scratch, *pol, None).unwrap().publish_with_metadata().unwrap();
                    assert_eq!(fs::read(&dest).unwrap(), *data);
                    let _ = fs::remove_file(&dest);
                }
            })
        };
        let r2 = {
            let (root, d, comp) = (root.clone(), dir.0.clone(), compressions.clone());
            let list: Vec<_> = items.iter().map(|(_, sha, o, data)| (sha.clone(), o.clone(), data.clone())).collect();
            std::thread::spawn(move || {
                let (s, mut scratch) = (Store::new(&root), Vec::new());
                for i in (0..).take_while(|&i| racing(i, &comp)) {
                    let (sha, out, data) = &list[i % list.len()];
                    let dest = d.join(format!("r2-{i}/{}", out.rel));
                    s.stage_output_with_policy(out, dest.clone(), &mut scratch, RestorePolicy::NoHardlink, None).unwrap().publish_with_metadata().unwrap();
                    assert_eq!(fs::read(&dest).unwrap(), *data);
                    let _ = fs::remove_file(&dest);
                    assert_eq!((s.read_blob(sha).unwrap(), s.blob_size(sha)), (data.clone(), Some(data.len() as u64)));
                }
            })
        };
        r1.join().unwrap();
        r2.join().unwrap();
        stop.store(true, Ordering::Release);
        gc_h.join().unwrap();
        assert!(compressions.load(Ordering::Relaxed) >= MIN_COMPRESSIONS && items.iter().all(|(m, _, _, _)| m.is_file()) && store.verify(true).problems.is_empty());

        #[cfg(unix)]
        if std::env::var("FORGE_STORE_LINK_MODE").ok().as_deref() != Some("hardlink") {
            rerun_with(NAME, &[("FORGE_STORE_LINK_MODE", OsStr::new("hardlink"))], &[], None);
        }
    }

    #[test]
    fn gc_compression_does_not_hold_exclusive_lock_during_zstd_work() {
        let dir = TempDir::new("cold-zstd-lockfree");
        let root = dir.join("store");
        let store = Store::open(&root).unwrap();
        let cold = SystemTime::now() - COLD_BLOB_AGE - Duration::from_secs(120);
        let blob_len = 4 * 1024 * 1024usize;
        for idx in 0..10u8 {
            let mut base = incompressible_bytes(16 * 1024, 0x9e37_79b9_7f4a_7c15 ^ u64::from(idx).wrapping_mul(0xbf58_476d_1ce4_e5b9));
            let mut data = Vec::with_capacity(blob_len);
            for c in 0..(blob_len / base.len()) {
                base[0] ^= (c & 0xff) as u8;
                base[123] ^= ((c >> 4) & 0xff) as u8;
                base[4096] ^= idx;
                data.extend_from_slice(&base);
            }
            let (m, sha) = put_bytes_unit(&store, &hex_key(0x100 + u64::from(idx)), &k('c'), &format!("libbig{idx}.rlib"), &data);
            set_mtime(&m, cold);
            set_mtime(&store.blob_path(&sha), cold);
        }
        let (started, done) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
        let h = {
            let (root, started, done) = (root.clone(), started.clone(), done.clone());
            std::thread::spawn(move || {
                let s = Store::new(&root);
                started.store(true, Ordering::Release);
                let r = gc(&s, &GcOpts { older_than: None, max_bytes: None, all: false }).unwrap();
                done.store(true, Ordering::Release);
                r
            })
        };
        while !started.load(Ordering::Acquire) { std::thread::yield_now(); }
        let mut during = 0u64;
        while !done.load(Ordering::Acquire) {
            if let Some(lock) = store.write_lock().unwrap() {
                if fs::read_dir(root.join("v2/tmp")).is_ok_and(|mut e| e.next().is_some()) { during += 1; }
                drop(lock);
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        let rep = h.join().unwrap();
        assert!(rep.blobs_compressed >= 1 && during >= 1 && fs::read_dir(root.join("v2/tmp")).unwrap().next().is_none() && store.verify(true).problems.is_empty());
    }

    #[test]
    fn retry_helpers_and_file_identity() {
        // 1. `retry_denied`.
        let tries = |denied: usize, kind: io::ErrorKind, retry: bool| {
            let mut n = 0;
            let done = retry_denied(|| retry, || { n += 1; if n > denied { Ok(()) } else { Err(kind.into()) } });
            (n, done.map_err(|e| e.kind()))
        };
        let (pd, nf, inv) = (io::ErrorKind::PermissionDenied, io::ErrorKind::NotFound, io::ErrorKind::InvalidData);
        assert_eq!((tries(0, pd, true), tries(3, pd, true), tries(9, pd, true), tries(9, pd, false), tries(9, io::ErrorKind::AlreadyExists, true)),
            ((1, Ok(())), (4, Ok(())), (4, Err(pd)), (1, Err(pd)), (1, Err(io::ErrorKind::AlreadyExists))));

        // 2. `retry_raw_or_compressed` delete-pending & PermissionDenied preservation table.
        assert!(is_missing_or_delete_pending(&nf.into(), false) && is_missing_or_delete_pending(&nf.into(), true));
        assert!(!is_missing_or_delete_pending(&pd.into(), false) && is_missing_or_delete_pending(&pd.into(), true));
        assert!(!is_missing_or_delete_pending(&inv.into(), false) && !is_missing_or_delete_pending(&inv.into(), true));
        assert_eq!(is_missing_or_win_delete_pending(&pd.into()), cfg!(windows));

        let run = |raw_seq: &[Result<&'static str, io::ErrorKind>], zst_seq: &[Result<&'static str, io::ErrorKind>], win: bool| {
            let (mut rc, mut zc) = (0usize, 0usize);
            let res = retry_raw_or_compressed(
                || { let r = raw_seq[rc.min(raw_seq.len() - 1)]; rc += 1; r.map_err(io::Error::from) },
                || { let r = zst_seq[zc.min(zst_seq.len() - 1)]; zc += 1; r.map_err(io::Error::from) },
                win,
            );
            (res.map_err(|e| e.kind()), rc, zc)
        };
        assert_eq!(run(&[Err(pd)], &[Ok("zst")], true), (Ok("zst"), 1, 1));
        assert_eq!(run(&[Err(nf), Ok("raw")], &[Err(pd)], true), (Ok("raw"), 2, 1));
        assert_eq!(run(&[Err(pd)], &[Err(nf)], true), (Err(pd), BLOB_TRANSITION_ATTEMPTS, BLOB_TRANSITION_ATTEMPTS));
        assert_eq!(run(&[Err(nf)], &[Err(pd)], true), (Err(pd), BLOB_TRANSITION_ATTEMPTS, BLOB_TRANSITION_ATTEMPTS));
        assert_eq!(run(&[Err(pd)], &[Err(inv)], true), (Err(inv), 1, 1));
        assert_eq!(run(&[Err(pd), Err(nf)], &[Err(nf)], true), (Err(nf), BLOB_TRANSITION_ATTEMPTS, BLOB_TRANSITION_ATTEMPTS));
        assert_eq!(run(&[Err(pd)], &[Ok("nope")], false), (Err(pd), 1, 0));
        assert_eq!(run(&[Err(nf)], &[Err(pd)], false), (Err(pd), 1, 1));

        let dir = TempDir::new("retry-and-identity");
        #[cfg(unix)]
        if !running_as_root() {
            let s = Store::open(&dir.join("store")).unwrap();
            let sha = s.ingest_bytes(b"perm-check").unwrap();
            let raw = s.blob_path(&sha);
            fs::set_permissions(&raw, fs::Permissions::from_mode(0o000)).unwrap();
            let err = s.read_blob(&sha).unwrap_err();
            fs::set_permissions(&raw, fs::Permissions::from_mode(0o600)).unwrap();
            assert_eq!(err.kind(), pd);
        }

        // 3. `FileIdentity` hardlinks, mtime-preserving rewrite, settled, DirIdentity.
        let (a, copy, link) = (dir.join("a.bin"), dir.join("copy.bin"), dir.join("link.bin"));
        fs::write(&a, b"first-content").unwrap();
        fs::write(&copy, b"first-content").unwrap();
        fs::hard_link(&a, &link).unwrap();
        let (id_a, id_f, id_c, id_l) = (FileIdentity::from_path(&a).unwrap(), FileIdentity::from_file(&fs::File::open(&a).unwrap()).unwrap(), FileIdentity::from_path(&copy).unwrap(), FileIdentity::from_path(&link).unwrap());
        assert!(id_a == id_f && id_a.same_file(&id_l) && !id_a.same_file(&id_c) && id_a.settled(SystemTime::now() + Duration::from_secs(3)));
        let old_m = fs::metadata(&a).unwrap().modified().unwrap();
        std::thread::sleep(Duration::from_millis(25));
        let mut f = fs::File::options().write(true).truncate(true).open(&a).unwrap();
        f.write_all(b"other-content").unwrap();
        f.set_modified(old_m).unwrap();
        drop(f);
        let id_after = FileIdentity::from_path(&a).unwrap();
        assert!(id_a.same_file(&id_after) && id_a.len == id_after.len && id_a != id_after);
        let sub = dir.join("sub");
        fs::create_dir(&sub).unwrap();
        assert_eq!(FileIdentity::dir_from_path(&sub), DirIdentity::Dir(FileIdentity::from_path(&sub)));
        assert_eq!((FileIdentity::dir_from_path(&a), FileIdentity::dir_from_path(&dir.join("missing"))), (DirIdentity::NotDir, DirIdentity::NotFound));
    }

    #[test]
    fn incremental_v2_packs_verify_caps_and_gc() {
        let dir = TempDir::new("incr-v2-all");
        let store = Store::open(&dir.join("store")).unwrap();
        let (k1, k2) = (k('1'), k('2'));

        // 1. Record parsing, validation, lock name, and clean unit manifests.
        let m = put(&store, &dir, &k1, &k2, "demo", b"compiled-rlib-bytes");
        assert!(!m.to_text().contains("incr-dir\t") && !m.to_text().contains("incr\t"));
        assert_eq!(incremental_session_lock_name("s-howcaw3rsk-0zdx1xt-b5how2pned5yt0iaelvcgkj5w"), Some("s-howcaw3rsk-0zdx1xt.lock".into()));
        assert_eq!((incremental_session_lock_name("s-a-b-working"), incremental_session_lock_name("s-a-b.lock")), (None, None));
        let sample = IncrementalSession { crate_dir: "foo-1abc".into(), session_dir: "s-1-2-abc".into(), payload: IncrementalPayload::V2(IncrementalPack { sha: k('a'), compressed_bytes: 10, raw_bytes: 20, file_count: 1 }) };
        let stxt = sample.to_text();
        assert_eq!(IncrementalSession::parse(&stxt), Some(sample.clone()));
        assert!(store.write_incremental("../escape", &k2, &sample).is_err());
        for bad in [
            stxt.replace("foo-1abc", "../escape"),
            stxt.replace("s-1-2-abc", "s-1-2-working"),
            stxt.replace("s-1-2-abc", "not-a-session"),
            stxt.replace(&k('a'), "bad-sha"),
            stxt.lines().filter(|l| !l.starts_with("pack\t")).map(|l| format!("{l}\n")).collect(),
            stxt.lines().filter(|l| !l.starts_with("crate-dir\t")).map(|l| format!("{l}\n")).collect(),
            stxt.replacen("crate-dir\tfoo-1abc\n", "crate-dir\tfoo-1abc\ncrate-dir\tfoo-1abc\n", 1),
            format!("forge-incr\t2\ncrate-dir\tx\nsession-dir\ts-1-2-abc\npack\t{}\t10\t{}\t1\nend\n", k('a'), MAX_INCREMENTAL_SESSION_BYTES + 1),
            format!("forge-incr\t2\ncrate-dir\tx\nsession-dir\ts-1-2-abc\npack\t{}\t10\t10\t{}\nend\n", k('a'), MAX_INCR_FILES + 1),
            format!("forge-incr\t2\ncrate-dir\tx\nsession-dir\ts-1-2-abc\npack\t{}\t0\t10\t1\nend\n", k('a')),
        ] {
            assert!(IncrementalSession::parse(&bad).is_none(), "{bad}");
        }

        // 2. Deterministic solid V2 staging, publish, peek, restore (0644/nlink=1/.lock/no-clobber), and missing-pack verify preserves unit.
        let src = dir.join("src");
        fs::create_dir_all(src.join("nested")).unwrap();
        let (dep, obj, sub) = (b"dep-graph-content-repeated-".repeat(256), b"object-code-payload-".repeat(512), b"nested-file-data".as_slice());
        let (f_dep, f_obj, f_sub) = (src.join("dep-graph.bin"), src.join("cgu0.o"), src.join("nested/work-products.bin"));
        fs::write(&f_dep, &dep).unwrap();
        fs::write(&f_obj, &obj).unwrap();
        fs::write(&f_sub, sub).unwrap();
        let files = vec![("nested/work-products.bin".into(), f_sub, sub.len() as u64), ("dep-graph.bin".into(), f_dep, dep.len() as u64), ("cgu0.o".into(), f_obj, obj.len() as u64)];
        let exp_raw = (dep.len() + obj.len() + sub.len()) as u64;

        let staged = store.stage_incremental_pack(&k1, "demo-1abc", "s-1000-2000-abcdef", &files, max_incremental_pack_bytes(DEFAULT_INCR_MAX_BYTES), 0, |_| false).unwrap().unwrap();
        assert!(staged.pack.file_count == 3 && staged.pack.raw_bytes == exp_raw && staged.pack.compressed_bytes < exp_raw);
        let pack_sha = staged.pack.sha.clone();
        let rev: Vec<_> = files.iter().rev().cloned().collect();
        assert_eq!(store.stage_incremental_pack(&k1, "demo-1abc", "s-1000-2000-abcdef", &rev, 16 << 20, 0, |_| false).unwrap().unwrap().pack.sha, pack_sha);
        assert!(store.write_incremental_pack(&k1, &k2, staged).unwrap());
        assert_eq!(store.peek_incremental_crate_dir(&k1, &k2).as_deref(), Some("demo-1abc"));
        let session = store.read_incremental(&k1, &k2).unwrap();
        assert_eq!((store.status().incr_sessions, store.status().incr_bytes), (1, fs::metadata(store.incr_pack_path(&pack_sha)).unwrap().len()));
        assert!(store.verify(true).problems.is_empty());

        let incr_dir = dir.join("wt2/incremental");
        assert!(store.restore_incremental_session(&session, &incr_dir).unwrap());
        let restored = incr_dir.join("demo-1abc/s-1000-2000-abcdef");
        assert_eq!((fs::read(restored.join("dep-graph.bin")).unwrap(), fs::read(restored.join("cgu0.o")).unwrap(), fs::read(restored.join("nested/work-products.bin")).unwrap()), (dep, obj, sub.to_vec()));
        assert!(incr_dir.join("demo-1abc/s-1000-2000.lock").is_file());
        #[cfg(unix)]
        {
            let md = fs::symlink_metadata(restored.join("cgu0.o")).unwrap();
            assert_eq!((md.permissions().mode() & 0o777, md.nlink()), (0o644, 1));
        }
        // Existing finalized session is never clobbered.
        let sentinel = dir.join("wt3/incremental/demo-1abc/s-local-1-9999");
        fs::create_dir_all(&sentinel).unwrap();
        fs::write(sentinel.join("keep.bin"), b"local").unwrap();
        assert!(!store.restore_incremental_session(&session, &dir.join("wt3/incremental")).unwrap() && fs::read(sentinel.join("keep.bin")).unwrap() == b"local");

        // Busy `incr.lock` skips publish, cleans up tmp, and `collect` reports `incr.lock` busy/timed-out.
        let excl = store.incr_lock(true, true).unwrap().unwrap();
        let blocked = store.stage_incremental_pack(&k1, "demo-1abc", "s-1000-2000-abcdef", &files, 16 << 20, 0, |_| false).unwrap().unwrap();
        let StagedData::Solid(tmp) = &blocked.data else { panic!() };
        let blocked_tmp = tmp.path.clone();
        assert!(!store.write_incremental_pack(&k1, &k2, blocked).unwrap() && !blocked_tmp.exists());
        let noop = GcOpts { older_than: None, max_bytes: None, all: false };
        assert_eq!(store.gc_with_lock_timeout_and_incr(&noop, None, Duration::ZERO).unwrap_err().to_string(), "incr.lock is busy");
        assert!(store.gc_with_lock_timeout_and_incr(&noop, None, Duration::from_millis(10)).unwrap_err().to_string().contains("incr.lock"));
        drop(excl);

        // Missing pack quarantines ONLY `v2/incr`, keeping compiled unit in `v2/units/` intact.
        let valid_zst = fs::read(store.incr_pack_path(&pack_sha)).unwrap();
        fs::remove_file(store.incr_pack_path(&pack_sha)).unwrap();
        assert!(store.restore_incremental_session(&session, &dir.join("wt4/incremental")).is_err());
        let vm = store.verify(false);
        assert_eq!((vm.units_ok, vm.units_bad, vm.quarantined), (1, 0, 1), "{vm:?}");
        assert!(store.read_incremental(&k1, &k2).is_none() && store.manifests(&k1).count() == 1 && store.verify(true).problems.is_empty());

        // 3. Per-pack cap, cross-chunk leak detection (incl. 5000B needle), and bad-pack rejection table.
        assert_eq!(store.stage_incremental_pack(&k1, "demo-1abc", "s-1000-2000-abcdef", &files, 1, 0, |_| false).unwrap().err(), Some(PackRefusal::TooLarge));
        let big = src.join("big.bin");
        for (marker, offset) in [(b"/leaked/checkout/path".to_vec(), 7usize), ({ let mut v = vec![b'A'; 5000]; v[0] = b'<'; v[4999] = b'>'; v }, 4500)] {
            let mut bytes = vec![b'x'; 264 * 1024];
            bytes[256 * 1024 - offset..256 * 1024 - offset + marker.len()].copy_from_slice(&marker);
            fs::write(&big, &bytes).unwrap();
            assert_eq!(store.stage_incremental_pack(&k1, "demo-1abc", "s-1000-2000-abcdef", &[("big.bin".into(), big.clone(), bytes.len() as u64)], 16 << 20, marker.len(), |c| c.windows(marker.len()).any(|w| w == marker.as_slice())).unwrap().err(), Some(PackRefusal::Leak));
        }

        let check_bad = |label: &str, zst: &[u8], sha: &str, raw_len: u64, count: u32| {
            let p = store.incr_pack_path(sha);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(&p, zst).unwrap();
            let bs = IncrementalSession { crate_dir: format!("bad-{label}"), session_dir: "s-1000-2000-abcdef".into(), payload: IncrementalPayload::V2(IncrementalPack { sha: sha.into(), compressed_bytes: zst.len() as u64, raw_bytes: raw_len, file_count: count }) };
            let t = dir.join(format!("bad-{label}"));
            assert!(store.restore_incremental_session(&bs, &t).is_err(), "{label}");
            let cd = t.join(format!("bad-{label}"));
            assert!(!has_finalized_incremental_session(&cd));
            assert_eq!(fs::read_dir(&cd).into_iter().flatten().flatten().filter(|e| e.file_name().to_string_lossy().starts_with(".forge-incr-tmp-")).count(), 0);
            let _ = fs::remove_file(&p);
        };
        check_bad("sha-mismatch", &valid_zst, &k('f'), exp_raw, 3);
        check_bad("corrupt-zstd", b"not-a-valid-zstd-frame", &k('e'), 10, 1);
        let mk_raw = |magic: &[u8; 8], entries: &[(&str, &[u8])], extra: &[u8]| {
            let mut r = Vec::new();
            r.extend_from_slice(magic);
            r.extend_from_slice(&(entries.len() as u32).to_le_bytes());
            for (name, body) in entries {
                r.extend_from_slice(&(name.len() as u16).to_le_bytes());
                r.extend_from_slice(name.as_bytes());
                r.extend_from_slice(&(body.len() as u64).to_le_bytes());
                r.extend_from_slice(body);
            }
            r.extend_from_slice(extra);
            (hash::hex_of(&r), zstd_compress_raw(&r))
        };
        for (lbl, (sha, zst), rlen, cnt) in [
            ("bad-magic", mk_raw(b"BADMAGIC", &[("a.bin", b"x")], &[]), 1, 1),
            ("traversal", mk_raw(&INCR_PACK_MAGIC, &[("../escape.bin", b"a")], &[]), 1, 1),
            ("lock", mk_raw(&INCR_PACK_MAGIC, &[("foo.lock", b"a")], &[]), 1, 1),
            ("working", mk_raw(&INCR_PACK_MAGIC, &[("s-1-working/a", b"a")], &[]), 1, 1),
            ("dup-name", mk_raw(&INCR_PACK_MAGIC, &[("a.bin", b"x"), ("a.bin", b"x")], &[]), 2, 2),
            ("trailing", mk_raw(&INCR_PACK_MAGIC, &[("a.bin", b"x")], b"!"), 1, 1),
        ] {
            check_bad(lbl, &zst, &sha, rlen, cnt);
        }
        for raw in [
            [&INCR_PACK_MAGIC[..], &(MAX_INCR_FILES + 1).to_le_bytes()[..]].concat(),
            [&INCR_PACK_MAGIC[..], &1u32.to_le_bytes()[..], &5u16.to_le_bytes()[..], &b"a.bin"[..], &(MAX_INCREMENTAL_SESSION_BYTES + 1).to_le_bytes()[..]].concat(),
        ] {
            let p = dir.join("cap.zst");
            fs::write(&p, zstd_compress_raw(&raw)).unwrap();
            assert!(verify_incremental_pack(&p, &hash::hex_of(&raw), None, None, None).is_err());
        }

        // 4. `gc_incremental` 85% watermark + LRU touch + orphan sweep leaving compiled units untouched + `gc` sheds packs before units.
        let lru = Store::open(&dir.join("lru")).unwrap();
        let k9 = k('9');
        let entries: Vec<_> = (0..4u8).map(|i| {
            let ki = format!("{:02x}", i + 0x10).repeat(32);
            put(&lru, &dir, &ki, &k9, &format!("c{i}"), &vec![i + 1; 4096]);
            let sess = write_incr_pack(&lru, &dir, &ki, &k9, &format!("c{i}"), &incompressible_bytes(20_000, i as u64 + 1));
            let IncrementalPayload::V2(pk) = sess.payload else { panic!() };
            (ki, pk.sha, pk.compressed_bytes)
        }).collect();
        let now = SystemTime::now();
        for (i, (ki, _, _)) in entries.iter().enumerate() { set_mtime(&lru.incr_path(ki, &k9), now - Duration::from_secs(((4 - i) * 100) as u64)); }
        lru.touch(&lru.incr_path(&entries[0].0, &k9));
        let orphan_p = lru.incr_pack_path(&k('c'));
        fs::create_dir_all(orphan_p.parent().unwrap()).unwrap();
        fs::write(&orphan_p, b"orphan").unwrap();

        let budget = entries[0].2 * 2 + entries[0].2 / 2;
        let rep = lru.gc_incremental(budget).unwrap().unwrap();
        assert_eq!((rep.sessions_removed, rep.sessions_kept, rep.packs_removed), (2, 2, 3));
        assert!(rep.bytes_left <= incr_gc_target(budget) && !orphan_p.exists());
        assert!(lru.read_incremental(&entries[0].0, &k9).is_some() && lru.read_incremental(&entries[3].0, &k9).is_some());
        assert!(lru.read_incremental(&entries[1].0, &k9).is_none() && lru.read_incremental(&entries[2].0, &k9).is_none());
        assert!(lru.status().units == 4 && lru.verify(true).problems.is_empty());

        let tight = lru.status().bytes() - lru.status().incr_bytes;
        let g = gc(&lru, &GcOpts { older_than: None, max_bytes: Some(tight), all: false }).unwrap();
        assert_eq!((g.units_removed, g.units_kept, lru.status().incr_sessions, lru.status().incr_bytes, lru.status().bytes()), (0, 4, 0, 0, g.bytes_left));

        // 5. Shared-pack refcounting in both `gc_incremental` and full `collect`.
        let sh = Store::open(&dir.join("shared")).unwrap();
        let (ka, kb, kc) = ("a1".repeat(32), "b2".repeat(32), "c3".repeat(32));
        for (ki, nm) in [(&ka, "a"), (&kb, "b"), (&kc, "c")] { put(&sh, &dir, ki, &k9, nm, nm.as_bytes()); }
        let (p_sh, p_ot) = (incompressible_bytes(20_000, 11), incompressible_bytes(20_000, 22));
        let sa = write_incr_pack(&sh, &dir, &ka, &k9, "a", &p_sh);
        let sb = write_incr_pack(&sh, &dir, &kb, &k9, "b", &p_sh);
        let sc = write_incr_pack(&sh, &dir, &kc, &k9, "c", &p_ot);
        let (IncrementalPayload::V2(pa), IncrementalPayload::V2(pc)) = (&sa.payload, &sc.payload) else { panic!() };
        assert_eq!(sa.pack_sha(), sb.pack_sha());
        for (ki, age) in [(&ka, 300), (&kc, 200), (&kb, 100)] { set_mtime(&sh.incr_path(ki, &k9), now - Duration::from_secs(age)); }
        let r1 = sh.gc_incremental(pa.compressed_bytes + pc.compressed_bytes / 2).unwrap().unwrap();
        assert_eq!((r1.sessions_removed, r1.sessions_kept, r1.packs_removed), (2, 1, 1));
        assert!(sh.read_incremental(&kb, &k9).is_some() && sh.incr_pack_path(&pa.sha).is_file() && !sh.incr_pack_path(&pc.sha).exists());
        assert_eq!(sh.gc_incremental(0).unwrap().unwrap().packs_removed, 1);
        assert!(!sh.incr_pack_path(&pa.sha).exists());

        write_incr_pack(&sh, &dir, &ka, &k9, "a", &p_sh);
        write_incr_pack(&sh, &dir, &kb, &k9, "b", &p_sh);
        set_mtime(&sh.unit_manifest_path(&ka, &k9), now - Duration::from_secs(7200));
        let g1 = gc(&sh, &GcOpts { older_than: Some(Duration::from_secs(3600)), max_bytes: None, all: false }).unwrap();
        assert!(g1.units_removed == 1 && sh.read_incremental(&ka, &k9).is_none() && sh.read_incremental(&kb, &k9).is_some() && sh.incr_pack_path(&pa.sha).is_file());
        gc(&sh, &GcOpts { older_than: None, max_bytes: None, all: true }).unwrap();
        assert!(!sh.incr_pack_path(&pa.sha).exists());
    }
}
