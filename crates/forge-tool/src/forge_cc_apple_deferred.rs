//! At O0 an initial C++ build can spend longer scanning system headers
//! than lowering the module. Record Clang's dependency list and an identity
//! digest. On first reuse, run the usual include analysis against the
//! original start time. A pending list alone never supplies an object.
use super::{
    CompilerInfo, Hasher, Job, Key, Lang, Probes, Store, explain, lookup, native, read_records,
};
use crate::store::{self, FileIdentity};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashSet};
use std::fs;
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const PREFIX: &str = "apple-pending-v1 ";
const LIMIT: usize = native::MAX_DIRECT_MANIFEST_BYTES;

pub(super) struct Context<'a> {
    pub job: &'a Job,
    pub store: &'a Store,
    pub cwd: &'a Path,
    pub compiler: &'a Path,
    pub driver: &'a str,
    pub info: &'a CompilerInfo,
    pub c: &'a native::Compile,
    pub settings: &'a Path,
}

pub(super) struct Note {
    address: String,
    text: String,
}

#[derive(Serialize, Deserialize)]
struct Record {
    inputs: Vec<PathBuf>,
    search: Vec<(bool, PathBuf)>,
    missing: Vec<PathBuf>,
    started: Duration,
    fingerprint: String,
    object: String,
}

fn address(dk: &native::DirectKeys) -> String {
    let mut h = Hasher::derive_key("forge cc Apple pending C++ scan v1");
    h.field(&dk.exact);
    h.hex()
}

fn checksum(key: &str, body: &str) -> String {
    let mut h = Hasher::derive_key("forge cc Apple C++ dependency list v1");
    h.field(key);
    h.field(body);
    h.hex()
}

impl Note {
    fn new(address: String, data: &Record) -> Option<Self> {
        let body = serde_json::to_string(data).ok()?;
        let text = format!("{PREFIX}{}\n{body}", checksum(&address, &body));
        (text.len() <= LIMIT).then_some(Self { address, text })
    }

    pub(super) fn save(self, store: &Store, source: &str) {
        if let Ok(Some(_lock)) = store.write_lock()
            && store.write_direct(&self.address, &self.text).is_ok()
        {
            explain(&format!("{source}: deferred header scan"));
        }
    }
}

fn decode(address: &str, text: &str) -> Option<Record> {
    let (digest, body) = text.strip_prefix(PREFIX)?.split_once('\n')?;
    if text.len() > LIMIT || digest != checksum(address, body) {
        return None;
    }
    let rec: Record = serde_json::from_str(body).ok()?;
    (rec.inputs.len() <= native::MAX_DIRECT_INCLUDED
        && rec.search.len() + rec.missing.len() <= native::MAX_DIRECT_SEARCH_DIRS
        && store::valid_blob_id(&rec.object))
    .then_some(rec)
}

impl Context<'_> {
    pub(super) fn eligible(&self) -> bool {
        self.job.level == 0
            && self.job.lang == Lang::Cxx
            && self.c.dep.is_none()
            && self.c.pch.is_empty()
            && self.c.options.iter().all(|arg| {
                arg.starts_with("-O")
                    || arg.starts_with("-D")
                    || arg.starts_with("-U")
                    || arg.starts_with("-std=")
                    || arg
                        .strip_prefix("-I")
                        .is_some_and(|s| !s.is_empty() && s != ".")
            })
            && !native::DIRECT_INCLUDE_ENV
                .iter()
                .any(|name| std::env::var_os(name).is_some())
    }

    pub(super) fn pending(&self, dk: &native::DirectKeys) -> Option<String> {
        self.store.read_direct(&address(dk), LIMIT)
    }

    // Hash the files in their original locations, including their device,
    // inode and change times. Include the state of every search root, even
    // missing ones and directories that supplied no dependency.
    fn snapshot(
        &self,
        files: &BTreeSet<PathBuf>,
        info: &CompilerInfo,
        at: SystemTime,
    ) -> Option<(String, HashSet<PathBuf>)> {
        let mut h = Hasher::derive_key("forge cc Apple original header identities v1");
        for file in files {
            h.field(file.as_os_str().as_encoded_bytes());
            h.field(super::super::settled_input(file, at)?.stamp_string());
        }
        let dirs = native::collect_search_dirs(self.compiler, info, self.c, self.driver, self.cwd)?;
        let mut roots = HashSet::new();
        for dir in dirs.recorded_dirs {
            h.field(dir.path.as_os_str().as_encoded_bytes());
            if let Some((dev, ino)) = dir.inode {
                let meta = fs::symlink_metadata(&dir.path).ok()?;
                if !dir.path.is_absolute() || !store::settled(&meta, at) {
                    return None;
                }
                let id = FileIdentity::from_path(&dir.path)?;
                if (id.dev, id.ino as u64) != (dev, ino) || !id.settled(at) {
                    return None;
                }
                h.field(id.stamp_string());
                roots.insert(dir.path);
            } else {
                h.field("missing");
            }
        }
        Some((h.hex(), roots))
    }

    pub(super) fn capture(
        &self,
        dk: &native::DirectKeys,
        key: &Key,
        inputs: &[PathBuf],
    ) -> Option<Note> {
        if key.files.len() < 128 || inputs.len() > native::MAX_DIRECT_INCLUDED {
            return None;
        }
        let paths = self.info.system_dirs.get()?.as_ref()?;
        let (fingerprint, _) = self.snapshot(&key.files, self.info, self.job.started)?;
        let rec = Record {
            inputs: inputs.to_vec(),
            search: paths
                .entries
                .iter()
                .map(|d| match d {
                    native::SearchEntry::Dir(path) => (false, path.clone()),
                    native::SearchEntry::Framework(path) => (true, path.clone()),
                })
                .collect(),
            missing: paths.missing.clone(),
            started: self.job.started.duration_since(UNIX_EPOCH).ok()?,
            fingerprint,
            object: key.exact.clone(),
        };
        Note::new(address(dk), &rec)
    }

    pub(super) fn validate(
        &self,
        dk: &native::DirectKeys,
        text: &str,
        output: &Path,
    ) -> Option<Vec<u8>> {
        let rec = decode(&address(dk), text)?;
        let at = UNIX_EPOCH.checked_add(rec.started)?;
        if at >= self.job.started {
            return None;
        }
        // Keep any rejected record separate from the current compiler probe.
        let info = CompilerInfo::new(self.info.identity.clone(), Probes::BOTH);
        let dirs = native::SystemSearchDirs {
            entries: rec
                .search
                .into_iter()
                .map(|(fw, dir)| {
                    if fw {
                        native::SearchEntry::Framework(dir)
                    } else {
                        native::SearchEntry::Dir(dir)
                    }
                })
                .collect(),
            missing: rec.missing,
        };
        info.system_dirs.set(Some(dirs)).ok()?;
        let files = rec.inputs.iter().map(|p| self.cwd.join(p)).collect();
        let (fingerprint, mut roots) = self.snapshot(&files, &info, at)?;
        if rec.fingerprint != fingerprint {
            return None;
        }
        let mut key = Key {
            exact_only: false,
            direct_exact_only: false,
            shared: rec.object.clone(),
            exact: rec.object,
            files,
            file_records: Vec::new(),
            preprocess_sha: String::new(),
            moved: Default::default(),
            pch: Vec::new(),
        };
        read_records(self.job, self.store, &mut key, self.cwd, self.settings, at)?;
        if key.file_records.is_empty() {
            return None;
        }
        let absent = lookup::missing(self.cwd, self.c, &key, &rec.inputs);
        let draft = native::prepare_direct_after_lookup(
            self.compiler,
            &info,
            self.driver,
            &[],
            self.c,
            Path::new(""),
            &key,
            dk,
            &key.exact,
            true,
            &[],
            self.cwd,
            at,
            absent.as_deref(),
        )?;
        let entry = &draft.entry;
        let source = self.cwd.join(&self.c.source);
        for p in entry
            .absent
            .iter()
            .chain(&entry.present)
            .chain(entry.included.iter().map(|r| &r.path))
        {
            let path = native::expand_direct_path(p, None, self.cwd, false)?;
            if path != source && Some(&path) != absent.as_ref() && !covered(&path, &mut roots, at) {
                return None;
            }
        }
        native::verify_direct_entry(
            entry,
            true,
            self.c,
            None,
            self.cwd,
            &source,
            &dk.source_sha,
            self.job.started,
        )?;
        if self.snapshot(&key.files, &info, at)?.0 != fingerprint {
            return None;
        }
        let stderr = native::restore(self.store, &key.exact, false, output, None, || {
            self.snapshot(&key.files, &info, at).is_some_and(|(current, _)| current == fingerprint)
        })?;
        let _ = native::publish_direct(self.store, draft);
        Some(stderr)
    }
}

// Proving the nearest parent is old does not exclude swapping an entire
// subtree. Require every intermediate directory under a recorded root
// to predate the original compile. Reject aliases below those roots.
fn covered(path: &Path, roots: &mut HashSet<PathBuf>, at: SystemTime) -> bool {
    if path.components().any(|c| c == Component::ParentDir) {
        return false;
    }
    let mut checked = Vec::new();
    for dir in path.ancestors().skip(1) {
        if roots.contains(dir) {
            roots.extend(checked);
            return true;
        }
        match fs::symlink_metadata(dir) {
            Ok(m) if m.is_dir() && store::settled(&m, at) => checked.push(dir.to_owned()),
            Err(e) if e.kind() == ErrorKind::NotFound => (),
            _ => return false,
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_complete_record_bound_to_the_same_command_can_be_validated() {
        let rec = Record {
            inputs: vec!["unit.cpp".into(), "headers/first.h".into()],
            search: vec![
                (false, "/sdk/include".into()),
                (true, "/sdk/frameworks".into()),
            ],
            missing: vec!["/sdk/missing".into()],
            started: Duration::new(1_000_000, 9),
            fingerprint: "initial-state".into(),
            object: "a".repeat(64),
        };
        let note = Note::new("one".into(), &rec).unwrap();
        let other = decode("one", &note.text).unwrap();
        assert_eq!(other.inputs, rec.inputs);
        assert_eq!(other.search, rec.search);
        assert_eq!(other.missing, rec.missing);
        assert_eq!(other.started, rec.started);
        assert_eq!(other.fingerprint, rec.fingerprint);
        assert_eq!(other.object, rec.object);
        assert!(decode("two", &note.text).is_none());
        for corrupt in [
            note.text.replace("first.h", "other.h"),
            note.text.replace("initial-state", "later-state"),
            note.text.replace("frameworks", "headers"),
            note.text.replace("apple-pending-v1", "apple-pending-v2"),
            note.text[..note.text.len() - 1].to_owned(),
        ] {
            assert!(decode("one", &corrupt).is_none());
        }
        let invalid = Record {
            object: "not-an-object".into(),
            ..rec
        };
        assert!(decode("one", &Note::new("one".into(), &invalid).unwrap().text).is_none());
    }

    #[test]
    fn an_untracked_root_or_parent_escape_cannot_prove_a_negative_search() {
        let cwd = std::env::current_dir().unwrap();
        let at = SystemTime::now();
        let mut roots = HashSet::from([cwd.clone()]);
        assert!(covered(&cwd.join("absent.h"), &mut roots, at));
        assert!(!covered(&cwd.join("sub/../other.h"), &mut roots, at));
        assert!(!covered(
            &cwd.parent().unwrap().join("elsewhere.h"),
            &mut roots,
            at
        ));
    }
}
