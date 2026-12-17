//! Verification of the Cargo fingerprint-scan cache.
//!
//! A sealed guard records Cargo's `.rustc_info.json` identity and content
//! hash plus the hash of the validated scan cache. A matching guard proves
//! no Cargo invocation rewrote `.rustc_info.json` or changed the cache since
//! it was sealed; the file identity detects a rewrite even when the content
//! returns to an earlier value. Cargo rewrites `.rustc_info.json` when its
//! rustc or wrapper configuration changes.

use std::fs;
use std::io::Read;
use std::path::Path;

pub(crate) const SCAN_CACHE_FILE: &str = ".forge-fp-scan";
pub(crate) const GUARD_FILE: &str = ".forge-fp-guard";
const GUARD_MAGIC: &[u8; 5] = b"FFPG\x03";
const HASH_LEN: usize = 32;
const IDENTITY_LEN: usize = 64;
const GUARD_LEN: usize = GUARD_MAGIC.len() + IDENTITY_LEN + HASH_LEN * 2;

fn file_hash(path: &Path) -> Option<[u8; HASH_LEN]> {
    let bytes = fs::read(path).ok()?;
    Some(*blake3::hash(&bytes).as_bytes())
}

fn encode_identity(identity: &crate::store::FileIdentity, out: &mut Vec<u8>) {
    out.extend_from_slice(&identity.dev.to_le_bytes());
    out.extend_from_slice(&identity.ino.to_le_bytes());
    out.extend_from_slice(&identity.len.to_le_bytes());
    out.extend_from_slice(&identity.mtime.to_le_bytes());
    out.extend_from_slice(&identity.mtime_nsec.to_le_bytes());
    out.extend_from_slice(&identity.ctime.to_le_bytes());
    out.extend_from_slice(&identity.ctime_nsec.to_le_bytes());
}

fn decode_identity(bytes: &[u8]) -> Option<crate::store::FileIdentity> {
    let bytes: &[u8; IDENTITY_LEN] = bytes.try_into().ok()?;
    let u64_at = |start: usize| -> Option<u64> { Some(u64::from_le_bytes(bytes.get(start..start + 8)?.try_into().ok()?)) };
    let i64_at = |start: usize| -> Option<i64> { Some(i64::from_le_bytes(bytes.get(start..start + 8)?.try_into().ok()?)) };
    Some(crate::store::FileIdentity {
        dev: u64_at(0)?,
        ino: u128::from_le_bytes(bytes.get(8..24)?.try_into().ok()?),
        len: u64_at(24)?,
        mtime: i64_at(32)?,
        mtime_nsec: i64_at(40)?,
        ctime: i64_at(48)?,
        ctime_nsec: i64_at(56)?,
    })
}

fn rustc_info_state(target_root: &Path) -> Option<(crate::store::FileIdentity, [u8; HASH_LEN])> {
    let mut file = fs::File::open(target_root.join(".rustc_info.json")).ok()?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).ok()?;
    let identity = crate::store::FileIdentity::from_file(&file)?;
    Some((identity, *blake3::hash(&bytes).as_bytes()))
}

pub(crate) fn guard_matches(profile_dir: &Path, target_root: &Path) -> bool {
    let Ok(raw) = fs::read(profile_dir.join(GUARD_FILE)) else { return false };
    if raw.len() != GUARD_LEN || &raw[..GUARD_MAGIC.len()] != GUARD_MAGIC {
        return false;
    }
    let rest = &raw[GUARD_MAGIC.len()..];
    let Some(identity) = decode_identity(&rest[..IDENTITY_LEN]) else { return false };
    let Some((current_identity, rustc_info)) = rustc_info_state(target_root) else { return false };
    let Some(cache) = file_hash(&profile_dir.join(SCAN_CACHE_FILE)) else { return false };
    identity == current_identity
        && rest[IDENTITY_LEN..IDENTITY_LEN + HASH_LEN] == rustc_info
        && rest[IDENTITY_LEN + HASH_LEN..] == cache
}

pub(crate) fn seal(profile_dir: &Path, target_root: &Path) -> bool {
    let (Some((identity, rustc_info)), Some(cache)) = (
        rustc_info_state(target_root),
        file_hash(&profile_dir.join(SCAN_CACHE_FILE)),
    ) else {
        unseal(profile_dir);
        return false;
    };
    let mut bytes = Vec::with_capacity(GUARD_LEN);
    bytes.extend_from_slice(GUARD_MAGIC);
    encode_identity(&identity, &mut bytes);
    bytes.extend_from_slice(&rustc_info);
    bytes.extend_from_slice(&cache);
    if write_atomic(&profile_dir.join(GUARD_FILE), &bytes).is_ok() {
        true
    } else {
        unseal(profile_dir);
        false
    }
}

pub(crate) fn unseal(profile_dir: &Path) {
    let _ = fs::remove_file(profile_dir.join(GUARD_FILE));
}

fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = crate::store::temp_sibling(path);
    fs::write(&tmp, bytes)?;
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, SystemTime};

    #[test]
    fn guard_tracks_cargo_rustc_info_and_scan_cache() {
        let dir = crate::store::test_dir("fingerprint-guard");
        let target = dir.join("target");
        let profile = target.join("debug");
        let info = target.join(".rustc_info.json");
        fs::create_dir_all(&profile).unwrap();
        fs::write(profile.join(SCAN_CACHE_FILE), b"cache").unwrap();
        fs::write(&info, br#"{"rustc_fingerprint":1}"#).unwrap();
        assert!(!guard_matches(&profile, &target));

        assert!(seal(&profile, &target));
        assert!(guard_matches(&profile, &target));

        fs::write(&info, br#"{"rustc_fingerprint":2}"#).unwrap();
        assert!(!guard_matches(&profile, &target));
        assert!(seal(&profile, &target));
        assert!(guard_matches(&profile, &target));

        let original = fs::read(&info).unwrap();
        fs::write(&info, br#"{"rustc_fingerprint":3}"#).unwrap();
        fs::write(&info, &original).unwrap();
        let file = fs::OpenOptions::new().write(true).open(&info).unwrap();
        file.set_modified(SystemTime::now() + Duration::from_secs(60)).unwrap();
        drop(file);
        assert!(!guard_matches(&profile, &target), "a rewritten rustc-info file must invalidate the guard even with the same content");
        assert!(seal(&profile, &target));
        assert!(guard_matches(&profile, &target));

        fs::write(profile.join(SCAN_CACHE_FILE), b"cache-rewritten").unwrap();
        assert!(!guard_matches(&profile, &target));
        assert!(seal(&profile, &target));
        assert!(guard_matches(&profile, &target));

        fs::write(profile.join(GUARD_FILE), b"FFPG\x03short").unwrap();
        assert!(!guard_matches(&profile, &target));
        assert!(seal(&profile, &target));
        fs::remove_file(profile.join(SCAN_CACHE_FILE)).unwrap();
        assert!(!guard_matches(&profile, &target));
        assert!(!seal(&profile, &target));
        assert!(!profile.join(GUARD_FILE).exists());
        fs::remove_file(&info).unwrap();
        assert!(!guard_matches(&profile, &target));
        assert!(!seal(&profile, &target));
        unseal(&profile);
        fs::remove_dir_all(dir).unwrap();
    }
}
