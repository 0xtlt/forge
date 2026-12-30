//! Verify a bounded raw package on the private copy made by APFS.
//! Other files and failed attempts go through the store's normal restore,
//! which also handles compression and quarantines corrupt blobs.

use super::{Job, Output, Store, hash, store};
use crate::store::FileIdentity;
use std::fs;
use std::io::Read;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::Path;
use std::sync::{Arc, mpsc};
use std::time::SystemTime;

pub(super) fn checked_clone(
    store: &Store,
    output: &Output,
    dest: &Path,
    legacy: Option<&[u8; 32]>,
    reader: Option<&dyn Fn(Job)>,
) -> Option<(store::Method, fs::Metadata)> {
    if !(1 << 20..=16 << 20).contains(&output.size) || store::link_mode() != store::LinkMode::Auto {
        return None;
    }
    let raw = store.blob_path(&output.sha);
    if store.blob_size(&output.sha)? != output.size || !fs::symlink_metadata(&raw).ok()?.is_file() {
        return None;
    }
    let temp = store::temp_sibling(dest);
    let method = store::clone_or_copy(&raw, &temp).ok()?;
    if let Some(md) = verify(&temp, output, legacy, reader)
        && fs::rename(&temp, dest).is_ok()
    {
        return Some((method, md));
    }
    let _ = fs::remove_file(temp);
    None
}

fn verify(path: &Path, output: &Output, legacy: Option<&[u8; 32]>, reader: Option<&dyn Fn(Job)>) -> Option<fs::Metadata> {
    let file = store::open_regular(path).ok()?;
    let attrs = file.metadata().ok()?;
    if attrs.nlink() != 1 || attrs.len() != output.size {
        return None;
    }
    file.set_permissions(fs::Permissions::from_mode(0o600)).ok()?;
    file.set_modified(SystemTime::now()).ok()?;
    let before = file.metadata().ok()?;
    let id = FileIdentity::from_metadata(&before)?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(output.size as usize + 1).ok()?;
    if file.take(output.size + 1).read_to_end(&mut bytes).ok()? as u64 != output.size {
        return None;
    }
    let valid = if let (Some(key), Some(queue)) = (legacy, reader) {
        // Only the protocol reader can wait for a worker. Workers check
        // both IDs themselves, so a busy pool never waits on its own queue.
        let bytes = Arc::new(bytes);
        let (reply, result) = mpsc::channel();
        queue(Job::Verify { bytes: Arc::clone(&bytes), expected: output.sha.clone(), reply });
        let matches = crate::sha256::matches(&bytes, &hash::hex(key));
        result.recv().ok()? && matches
    } else {
        hash::matches(&bytes, &output.sha) && legacy.is_none_or(|key| crate::sha256::matches(&bytes, &hash::hex(key)))
    };
    let after = fs::symlink_metadata(path).ok()?;
    (valid && after.is_file() && FileIdentity::from_metadata(&after)? == id).then_some(before)
}
