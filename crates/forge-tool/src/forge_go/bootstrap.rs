//! Use the standard packages built in this very command's private GOCACHE.
//! Nothing from the caller's store goes into the compiler build. Conversely,
//! import only entries subsequently requested by the real go command, using
//! its complete ActionID (including flags, sources and dependencies).

use super::{Entry, Helper, hash, parse_hex32, stage_stamp, store};
use std::fs;
use std::io::{Read, Write};
use std::path::Path;

/// Go 1.27 cmd/go/internal/cache.DiskCache, v1. Read the bounded index
/// record and verify the actual data, even for an empty output. A different
/// format, a bad entry or a package larger than the cap is an ordinary miss.
fn lookup(cache: &Path, action: &[u8]) -> Option<([u8; 32], Vec<u8>)> {
    if action.len() != 32 {
        return None;
    }
    let id = hash::hex(action);
    let file = |key: &str, suffix: &str| cache.join(&key[..2]).join(format!("{key}-{suffix}"));
    let mut record = String::new();
    store::open_regular(&file(&id, "a")).ok()?.take(176).read_to_string(&mut record).ok()?;
    if record.len() != 175 || !record.ends_with('\n') {
        return None;
    }
    let mut fields = record.split_ascii_whitespace();
    if fields.next()? != "v1" || fields.next()? != id {
        return None;
    }
    let output = fields.next()?;
    let output_id = parse_hex32(output)?;
    let len = fields.next()?.parse::<u64>().ok()?;
    fields.next()?.parse::<u64>().ok()?;
    if fields.next().is_some() || len > 64 << 20 {
        return None;
    }
    let mut data = Vec::new();
    store::open_regular(&file(output, "d")).ok()?.take(len + 1).read_to_end(&mut data).ok()?;
    (data.len() as u64 == len && crate::sha256::matches(&data, output)).then_some((output_id, data))
}

impl Helper {
    pub(super) fn bootstrap_entry(&self, action: &[u8]) -> Option<(Entry, String)> {
        let (output_id, data) = lookup(self.bootstrap.as_deref()?, action)?;
        let blob = hash::hex_of(&data);
        let path = self.staged(&output_id);
        path.to_str()?;
        let tmp = self.temp_path();
        let write = || {
            let mut file = store::with_private_parent(&tmp, || store::create_private_file(&tmp))?;
            file.write_all(&data)?;
            drop(file);
            store::with_private_parent(&path, || fs::rename(&tmp, &path))
        };
        if write().is_err() {
            let _ = fs::remove_file(tmp);
            return None;
        }
        let stamp = fs::symlink_metadata(&path).ok().and_then(|md| stage_stamp(&path, &md, &blob));
        Some((Entry { output_id, size: data.len() as u64, path, stamp, created: store::now_secs() }, blob))
    }
}

#[test]
fn accept_only_the_requested_verified_output_from_the_private_build() {
    let dir = crate::private_tmp::PrivateDir::new("go-bootstrap").unwrap();
    let cache = dir.path();
    let id = [1; 32];
    let blob = crate::sha256::hex_of(b"whole");
    let file = |key: &str, suffix: &str| {
        let shard = cache.join(&key[..2]);
        fs::create_dir_all(&shard).unwrap();
        shard.join(format!("{key}-{suffix}"))
    };
    let index = file(&hash::hex(&id), "a");
    let output = file(&blob, "d");
    let record = |id, size| format!("v1 {} {blob} {size:20} {:20}\n", hash::hex(&[id; 32]), 1);
    let get = || lookup(cache, &id);
    fs::write(&index, record(1, 5)).unwrap();
    fs::write(&output, "whole").unwrap();
    assert_eq!(get().unwrap().1, b"whole");
    assert!(lookup(cache, &[1; 31]).is_none());
    fs::write(&output, "other").unwrap();
    assert!(get().is_none());
    fs::write(&output, "whole").unwrap();
    for bad in [record(2, 5), record(1, 4), record(1, 6), record(1, 5).replace("v1", "v2"), record(1, 5) + "junk"] {
        fs::write(&index, bad).unwrap();
        assert!(get().is_none());
    }
}
