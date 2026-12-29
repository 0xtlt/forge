//! Zig 0.17 rechecks discovered files by content, but a new inode on a
//! primary C input can still invalidate a whole compilation. A Cargo script
//! may have just recreated the same source tree under OUT_DIR. For absolute
//! paths only, record which content-based stat hints matched the original
//! files. Refresh those hints after independently verifying the bytes again.
//!
//! Only the private, locked working copy is ever updated. Never edit a
//! path, file size, digest, metadata-only entry or directory. The caller
//! verifies the whole checkout, toolchain, work tree (including the proofs)
//! and invocation. Zig still executes the build and validates its graph.

use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::fs;
use std::io::{Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::Path;

use crate::{hash::Hasher, private_tmp::PrivateDir, store};

const PROOFS: &str = "verified-inputs";
const LIMIT: usize = 4096;
const MAX_SIZE: u64 = 16 << 20;
// A manifest may name the same file many times. Bound the total work
// independently of the size of the cache and the source tree.
const PROOF_BUDGET: u64 = 256 << 20;

pub(super) fn supported(env: &[u8]) -> bool {
    cfg!(all(target_endian = "little", target_pointer_width = "64"))
        && env
            .split(|&b| b == b'\n')
            .any(|line| line.trim_ascii() == b".version = \"0.17.0\",")
}

fn read(path: &Path) -> Option<Vec<u8>> {
    let file = store::open_regular(path).ok()?;
    let len = file.metadata().ok()?.len();
    if len > MAX_SIZE {
        return None;
    }
    let mut data = Vec::new();
    file.take(len + 1).read_to_end(&mut data).ok()?;
    (data.len() as u64 == len).then_some(data)
}

fn proof(cwd: &Path, file: &Path, header: &[u8], budget: &mut u64) -> Option<(String, [u8; 16])> {
    let rel = file.strip_prefix(cwd).ok()?;
    *budget = budget.checked_sub(1024)?;
    if !super::tree::relative(rel) || rel.starts_with(".git") || file.canonicalize().ok()? != file {
        return None;
    }
    let md = fs::symlink_metadata(file).ok()?;
    if !md.is_file() || header[..8] != md.len().to_le_bytes() {
        return None;
    }
    let before = store::FileIdentity::from_metadata(&md)?;
    *budget = budget.checked_sub(md.len())?;
    let bytes = read(file)?;
    if store::FileIdentity::from_path(file)? != before
        || [b"__TIMESTAMP__".as_slice(), b"__TIME__", b"__DATE__"]
            .iter()
            .any(|needle| memchr::memmem::find(&bytes, needle).is_some())
    {
        return None;
    }
    let mtime = md
        .mtime()
        .checked_mul(1_000_000_000)?
        .checked_add(md.mtime_nsec())?;
    if mtime <= 0 || md.ino() == 0 {
        return None;
    }
    let mut stamp = [0; 16];
    stamp[..8].copy_from_slice(&md.ino().to_le_bytes());
    stamp[8..].copy_from_slice(&mtime.to_le_bytes());
    let mut hash = Hasher::derive_key("forge zig verified input v1");
    hash.field(file.as_os_str().as_bytes());
    hash.field(header);
    hash.field(bytes);
    Some((hash.hex(), stamp))
}

// std.Build.Cache.Manifest.File has three 64-bit stat fields, a 16-byte
// digest, flags and a NUL-terminated name. A final NUL seals the manifest.
fn records(data: &mut [u8], mut visit: impl FnMut(&Path, &mut [u8])) -> Option<()> {
    let mut rest = data;
    for _ in 0..LIMIT {
        if rest == [0] {
            return Some(());
        }
        let (header, tail) = rest.split_at_mut_checked(41)?;
        let end = memchr::memchr(0, tail)?;
        if end == 0 {
            return None;
        }
        let path = Path::new(OsStr::from_bytes(&tail[..end]));
        if header[40] == 0 && path.is_absolute() && header[8..24] != [0; 16] {
            visit(path, header);
        }
        rest = &mut tail[end + 1..];
    }
    None
}

fn manifests(work: &Path, mut visit: impl FnMut(&Path, Vec<u8>)) -> Option<()> {
    let dir = work.join("local/h");
    if dir.canonicalize().ok()? != dir {
        return None;
    }
    let mut budget = 64 << 20;
    for entry in fs::read_dir(dir).ok()?.take(LIMIT) {
        let path = entry.ok()?.path();
        let name = path.file_name()?.as_bytes();
        if name.len() == 32
            && name.iter().all(u8::is_ascii_hexdigit)
            && let Some(data) = read(&path)
        {
            if data.len() > budget {
                return None;
            }
            budget -= data.len();
            visit(&path, data);
        }
    }
    Some(())
}

fn replace(work: &Path, path: &Path, data: &[u8]) -> Option<()> {
    let staging = PrivateDir::new_in(work, "zig-input").ok()?;
    staging.create_file("new").ok()?.write_all(data).ok()?;
    fs::rename(staging.path().join("new"), path).ok()
}

pub(super) fn record(work: &Path, cwd: &Path) -> Option<()> {
    let mut proofs = BTreeSet::new();
    let mut budget = PROOF_BUDGET;
    let dest = work.join(PROOFS);
    if !super::absent(&dest) {
        fs::remove_file(&dest).ok()?;
    }
    manifests(work, |_, mut data| {
        let mut verified = Vec::new();
        if records(&mut data, |file, header| {
            if proofs.len() + verified.len() < LIMIT
                && let Some((id, stamp)) = proof(cwd, file, header, &mut budget)
                && header[8..24] == stamp
            {
                verified.push(id);
            }
        })
        .is_some()
        {
            proofs.extend(verified);
        }
    })?;
    if !proofs.is_empty() {
        replace(work, &dest, &serde_json::to_vec(&proofs).ok()?)?;
    }
    Some(())
}

pub(super) fn refresh(work: &Path, cwd: &Path) -> Option<()> {
    let mut budget = PROOF_BUDGET;
    let proofs: BTreeSet<String> = serde_json::from_slice(&read(&work.join(PROOFS))?).ok()?;
    manifests(work, |path, mut data| {
        let mut changed = false;
        if records(&mut data, |file, header| {
            if let Some((id, stamp)) = proof(cwd, file, header, &mut budget)
                && proofs.contains(&id)
                && header[8..24] != stamp
            {
                header[8..24].copy_from_slice(&stamp);
                changed = true;
            }
        })
        .is_some()
            && changed
        {
            let _ = replace(work, path, &data);
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    fn entry(file: &Path, flags: u8) -> Vec<u8> {
        let md = fs::metadata(file).unwrap();
        let mut data = md.len().to_le_bytes().to_vec();
        data.extend(md.ino().to_le_bytes());
        data.extend((md.mtime() * 1_000_000_000 + md.mtime_nsec()).to_le_bytes());
        data.extend([0xab; 16]);
        data.push(flags);
        data.extend(file.as_os_str().as_bytes());
        data.extend([0; 2]);
        data
    }

    #[test]
    fn refresh_changes_only_the_stamp_of_a_proven_absolute_file() {
        let tmp = PrivateDir::new("zig-manifest").unwrap();
        let root = tmp.path().canonicalize().unwrap();
        let cwd = root.join("source");
        fs::create_dir(&cwd).unwrap();
        let work = root.join("work");
        fs::create_dir_all(work.join("local/h")).unwrap();
        let path = work.join("local/h").join("a".repeat(32));
        let input = cwd.join("source.c");
        let replacement = cwd.join("new");
        fs::write(&input, "int a;").unwrap();
        let stamp = fs::metadata(&input).unwrap().modified().unwrap();
        let original = entry(&input, 0);
        fs::write(&path, &original).unwrap();
        record(&work, &cwd).unwrap();
        fs::write(&replacement, "int b;").unwrap();
        fs::File::open(&replacement)
            .unwrap()
            .set_modified(stamp)
            .unwrap();
        fs::rename(&replacement, &input).unwrap();
        refresh(&work, &cwd).unwrap();
        assert_eq!(fs::read(&path).unwrap(), original);
        fs::write(&input, "int a;").unwrap();
        refresh(&work, &cwd).unwrap();
        let current = fs::read(&path).unwrap();
        assert_eq!(current, entry(&input, 0));
        assert_ne!(original[8..24], current[8..24]);
        assert_eq!(original[24..], current[24..]);
        assert_eq!(original[..8], current[..8]);
        let mut broken = original.clone();
        broken.pop();
        fs::write(&path, &broken).unwrap();
        refresh(&work, &cwd).unwrap();
        assert_eq!(fs::read(&path).unwrap(), broken);
        for flags in [1, 2, 4, 16, 255] {
            fs::write(&path, entry(&input, flags)).unwrap();
            record(&work, &cwd).unwrap();
            assert!(!work.join(PROOFS).exists());
        }
        let other = root.join("outside.c");
        fs::write(&other, "int a;").unwrap();
        fs::remove_file(&input).unwrap();
        symlink(&other, &input).unwrap();
        for file in [&other, &input] {
            fs::write(&path, entry(file, 0)).unwrap();
            record(&work, &cwd).unwrap();
            assert!(!work.join(PROOFS).exists());
        }
    }

    #[test]
    fn unrecognized_formats_do_not_get_stat_hints() {
        assert!(!supported(b".version = \"0.17.1\","));
        assert!(!supported(b".version = \"0.17.0-dev\","));
        for len in 0..42 {
            let mut data = vec![1; len];
            assert!(records(&mut data, |_, _| panic!("partial record")).is_none());
        }
    }
}
