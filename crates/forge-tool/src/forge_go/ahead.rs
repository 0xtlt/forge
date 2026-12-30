//! Speculative reads of last build's manifests. The hint file contains only
//! pairs of names. The current store and the actual request always decide
//! the result, including Go's output ID check and staged file validation.
use super::{Manifest, Store};
use crate::hash::Hasher;
use crate::store::{self, FileIdentity};
use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::SystemTime;

const MAX: usize = 1024;

#[derive(Default)]
pub(super) struct Ahead {
    records: Mutex<HashMap<String, Snapshot>>,
    seen: Mutex<String>,
}

struct Snapshot {
    path: PathBuf,
    stamp: (FileIdentity, FileIdentity),
    manifest: Manifest,
}

fn stamp(path: &Path) -> Option<(FileIdentity, FileIdentity)> {
    let dir = path.parent()?;
    // The store root (v2), units, shard and action must remain real
    // directories. The configured location above v2 may be a symlink.
    for parent in dir.ancestors().skip(1).take(3) {
        if !fs::symlink_metadata(parent).ok()?.is_dir() {
            return None;
        }
    }
    let d = fs::symlink_metadata(dir).ok()?;
    let f = fs::symlink_metadata(path).ok()?;
    let now = SystemTime::now();
    if !d.is_dir() || !f.is_file() || f.len() > 16 * 1024 || !store::settled(&d, now) || !store::settled(&f, now) {
        return None;
    }
    Some((FileIdentity::from_metadata(&d)?, FileIdentity::from_metadata(&f)?))
}

impl Ahead {
    pub(super) fn slot(stage: &Path, scope: &str) -> Option<PathBuf> {
        let mut h = Hasher::derive_key("forge go lookup hints");
        h.field(std::env::current_dir().ok()?.as_os_str().as_encoded_bytes());
        h.field(scope);
        Some(stage.join("tmp").join(format!("hints-{}", h.hex())))
    }
    pub(super) fn read(&self, slot: &Path, store: &Store) -> Option<()> {
        let mut buf = String::new();
        store::open_regular(slot).ok()?.take((129 * MAX) as u64).read_to_string(&mut buf).ok()?;
        for line in buf.lines().take(MAX) {
            let Some((key, blob)) = line.split_at_checked(64) else { continue };
            if !store::valid_blob_id(key) || !store::valid_blob_id(blob) {
                continue;
            }
            let path = store.unit_manifest_path(key, blob);
            let Some(before) = stamp(&path) else { continue };
            // Even a malformed sibling can become valid with an in-place
            // write that leaves the directory timestamp unchanged.
            let Ok(mut names) = fs::read_dir(path.parent()?) else { continue };
            if !matches!(names.next(),Some(Ok(e)) if e.path()==path) || names.next().is_some() {
                continue;
            }
            // The checked path is already the only entry. Open it with
            // the store's no-follow descriptor, without another directory
            // traversal and a second enumeration of the same shard.
            let Ok(mut file) = store::open_regular(&path) else { continue };
            let mut text = String::new();
            if file.by_ref().take(16 * 1024 + 1).read_to_string(&mut text).is_err() || text.len() > 16 * 1024 {
                continue;
            }
            if let Some(manifest) = Manifest::parse(&text)
                && FileIdentity::from_file(&file) == Some(before.1)
            {
                self.records.lock().ok()?.insert(key.to_owned(), Snapshot { path, stamp: before, manifest });
            }
        }
        Some(())
    }
    pub(super) fn take(&self, key: &str) -> Option<(PathBuf, Manifest)> {
        let s = self.records.lock().ok()?.remove(key)?;
        (stamp(&s.path)? == s.stamp).then_some((s.path, s.manifest))
    }
    pub(super) fn record(&self, key: &str, blob: &str) {
        if let Ok(mut s) = self.seen.lock()
            && s.len() < 129 * MAX
        {
            s.push_str(key);
            s.push_str(blob);
            s.push('\n');
        }
    }
    pub(super) fn save(&self, slot: &Path) -> Option<()> {
        let buf = self.seen.lock().ok()?;
        if buf.len() > 129 * 12 {
            store::create_private_dir_all(slot.parent()?).ok()?;
            crate::ir_front_end::write_object(slot, buf.as_bytes()).ok()?;
        }
        Some(())
    }
}

#[test]
fn a_hint_cannot_hide_a_rewrite_or_a_new_sibling() {
    use std::fs::FileTimes;
    let tmp = crate::private_tmp::PrivateDir::new("go-ahead").unwrap();
    let store = Store::open(tmp.path()).unwrap();
    let (a, b, c) = ("a".repeat(64), "b".repeat(64), "c".repeat(64));
    let m = Manifest { crate_name: "go".into(), stderr: b.clone(), ..Manifest::default() };
    store.write_manifest(&a, &b, &m).unwrap();
    let path = store.unit_manifest_path(&a, &b);
    let slot = tmp.path().join("hint");
    fs::write(&slot, format!("bad\n{a}{b}\n")).unwrap();
    let ahead = Ahead::default();
    let read = || ahead.read(&slot, &store).unwrap();
    read();
    assert!(ahead.take(&c).is_none());
    assert_eq!(ahead.take(&a).unwrap().0, path);
    read();
    let old = path.metadata().unwrap().modified().unwrap();
    let data = fs::read_to_string(&path).unwrap();
    let other = data.replace("crate\tgo", "crate\txx");
    assert_ne!(other, data);
    fs::write(&path, other).unwrap();
    fs::File::options().write(true).open(&path).unwrap().set_times(FileTimes::new().set_modified(old)).unwrap();
    assert!(ahead.take(&a).is_none());
    store.write_manifest(&a, &b, &m).unwrap();
    read();
    fs::write(store.unit_manifest_path(&a, &c), b"broken").unwrap();
    assert!(ahead.take(&a).is_none());
    read();
    assert!(ahead.take(&a).is_none());
    store.write_manifest(&a, &c, &m).unwrap();
    assert!(ahead.take(&a).is_none());
    read();
    assert!(ahead.take(&a).is_none());
}
