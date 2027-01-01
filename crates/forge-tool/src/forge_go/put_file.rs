//! Puts of finished archives by name, for the packaged driver only.
//! Base64 through a pipe costs both sides several copies of each archive,
//! and every other request waits behind it. The driver names the archive in
//! its private work directory instead. An APFS clone taken here can no
//! longer change, and both of its digests come from the clone itself.

use super::{BODY_CHUNK, Entry, Helper, MAX_ACTION_ID, stage_stamp, staged_whole};
use crate::sha256::Sha256;
use crate::store;
use std::ffi::OsString;
use std::fs;
use std::io::{self, Read};
use std::os::unix::ffi::OsStringExt;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::time::SystemTime;

/// The command, unknown to an unmodified cmd/go.
pub(super) const COMMAND: &str = "forge-put-file";
/// The most bytes of a path (`PATH_MAX` of macOS).
pub(super) const MAX_PATH: u64 = 1024;

pub(super) fn path(bytes: Vec<u8>) -> PathBuf {
    OsString::from_vec(bytes).into()
}

impl Helper {
    /// Stages a clone of `path` as the output of `action`. Like a put, but
    /// the output ID is the one this side computed.
    pub(super) fn put_file(&self, action: &[u8], path: &Path) -> Result<(Entry, String), String> {
        if action.is_empty() || action.len() > MAX_ACTION_ID || !path.is_absolute() {
            return Err("a put needs an ActionID and an absolute path".into());
        }
        let tmp = self.temp_path();
        let staged = self.stage_clone(path, &tmp);
        if staged.is_err() {
            let _ = fs::remove_file(&tmp);
        }
        let (entry, blob) = staged.map_err(|e| format!("cannot stage {}: {e}", path.display()))?;
        self.recent.lock().unwrap_or_else(|e| e.into_inner()).insert(action.to_vec(), (entry.clone(), blob.clone()));
        Ok((entry, blob))
    }

    fn stage_clone(&self, path: &Path, tmp: &Path) -> io::Result<(Entry, String)> {
        if !fs::symlink_metadata(path)?.is_file() {
            return Err(io::Error::other("not a regular file"));
        }
        store::with_private_parent(tmp, || store::clone_or_copy(path, tmp))?;
        let mut file = store::open_regular(tmp)?;
        file.set_permissions(fs::Permissions::from_mode(0o600))?;
        file.set_modified(SystemTime::now())?;
        let size = file.metadata()?.len();
        let (mut sha, mut blake3, mut len) = (Sha256::new(), blake3::Hasher::new(), 0u64);
        let mut buffer = vec![0; BODY_CHUNK];
        loop {
            let n = file.read(&mut buffer)?;
            if n == 0 {
                break;
            }
            sha.update(&buffer[..n]);
            blake3.update(&buffer[..n]);
            len += n as u64;
        }
        if len != size {
            return Err(io::Error::other("the clone changed"));
        }
        let output_id = sha.finish();
        let blob = blake3.finalize().to_hex().to_string();
        let dest = self.staged(&output_id);
        if dest.to_str().is_none() {
            return Err(io::Error::other("the cache path is not Unicode"));
        }
        if let Err(e) = store::with_private_parent(&dest, || fs::rename(tmp, &dest)) {
            if !staged_whole(&dest, len, &blob, None, None) {
                return Err(e);
            }
            let _ = fs::remove_file(tmp);
        }
        let stamp = fs::symlink_metadata(&dest).ok().and_then(|md| stage_stamp(&dest, &md, &blob));
        Ok((Entry { output_id, size: len, path: dest, created: store::now_secs(), stamp }, blob))
    }

    pub(super) fn put_failed(&self) {
        self.counts.errors.fetch_add(1, Ordering::Relaxed);
    }
}
