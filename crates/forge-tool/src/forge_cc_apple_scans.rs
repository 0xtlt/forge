//! Share lexical header scans across translation units in a build. Hash
//! project files each time. SDK files may reuse a digest when their full
//! filesystem identity is unchanged, as for the direct object manifest.
//! Always re-evaluate include resolution for the current search path.

use super::{Store, native};
use crate::hash::Hasher;
use crate::store::FileIdentity;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Component, Path};
use std::time::SystemTime;

#[derive(Serialize, Deserialize)]
struct Scan {
    // The first bit distinguishes quoted includes. The second is include_next.
    directives: Vec<(bool, bool, String)>,
    uses_file_macro: bool,
    file_at_call_site: bool,
    has_line_directive: bool,
    computed: Vec<String>,
}

impl From<&native::FileScan> for Scan {
    fn from(scan: &native::FileScan) -> Self {
        Self {
            directives: scan
                .directives
                .iter()
                .map(|d| (d.kind == native::IncludeKind::Quote, d.next, d.name.clone()))
                .collect(),
            uses_file_macro: scan.uses_file_macro,
            file_at_call_site: scan.file_at_call_site,
            has_line_directive: scan.has_line_directive,
            computed: scan.computed.clone(),
        }
    }
}

impl From<&Scan> for native::FileScan {
    fn from(scan: &Scan) -> Self {
        Self {
            directives: scan
                .directives
                .iter()
                .map(|(quote, next, name)| native::IncludeDirective {
                    kind: if *quote {
                        native::IncludeKind::Quote
                    } else {
                        native::IncludeKind::Angle
                    },
                    next: *next,
                    name: name.clone(),
                })
                .collect(),
            uses_file_macro: scan.uses_file_macro,
            file_at_call_site: scan.file_at_call_site,
            has_line_directive: scan.has_line_directive,
            computed: scan.computed.clone(),
        }
    }
}

#[derive(Default, Deserialize, Serialize)]
pub(super) struct Memo {
    by_content: HashMap<String, Scan>,
    sdk: HashMap<String, String>,
    #[serde(skip)]
    inserted: usize,
}

const LIMIT: usize = native::MAX_DIRECT_MANIFEST_BYTES;

fn checksum(key: &str, body: &str) -> String {
    let mut h = Hasher::derive_key("forge cc Apple header scan table v1");
    h.field(key);
    h.field(body);
    h.hex()
}

impl Memo {
    fn decode(key: &str, text: &str) -> Option<Self> {
        let (digest, body) = text.strip_prefix("header-scans-v1 ")?.split_once('\n')?;
        if text.len() > LIMIT || digest != checksum(key, body) {
            return None;
        }
        let table: Self = serde_json::from_str(body).ok()?;
        (table.by_content.len() <= native::MAX_DIRECT_INCLUDED
            && table.sdk.len() <= native::MAX_DIRECT_INCLUDED)
            .then_some(table)
    }

    fn encode(&self, key: &str) -> Option<String> {
        let body = serde_json::to_string(self).ok()?;
        let text = format!("header-scans-v1 {}\n{body}", checksum(key, &body));
        (text.len() <= LIMIT).then_some(text)
    }

    pub(super) fn load(store: &Store, key: &str) -> Self {
        store
            .read_direct(key, LIMIT)
            .and_then(|text| Self::decode(key, &text))
            .unwrap_or_default()
    }

    fn scan(&mut self, digest: &str, data: &[u8]) -> Option<native::FileScan> {
        if let Some(old) = self.by_content.get(digest) {
            return Some(old.into());
        }
        let scanned = native::scan_headers(data, true)?;
        if self.by_content.len() < native::MAX_DIRECT_INCLUDED {
            self.by_content.insert(digest.to_owned(), (&scanned).into());
            self.inserted += 1;
        }
        Some(scanned)
    }

    fn sdk_id(path: &Path, sdk: &Path, started: SystemTime) -> Option<FileIdentity> {
        let relative = path.strip_prefix(sdk).ok()?;
        if relative.components().any(|c| c == Component::ParentDir) {
            return None;
        }
        let md = std::fs::symlink_metadata(path).ok()?;
        if !md.is_file() {
            return None;
        }
        let id = FileIdentity::from_metadata(&md)?;
        id.settled(started).then_some(id)
    }

    pub(super) fn read(
        &mut self,
        path: &Path,
        sdk: &Path,
        started: SystemTime,
    ) -> Option<native::FileRecord> {
        let id = Self::sdk_id(path, sdk, started);
        if let Some(id) = id
            && let Some(digest) = self.sdk.get(&id.stamp_string())
            && let Some(scan) = self.by_content.get(digest)
        {
            return Some(native::FileRecord {
                path: path.to_owned(),
                resolved: path.canonicalize().ok()?,
                id: Some(id),
                sha: digest.clone(),
                is_symlink: false,
                link_target: None,
                scan: Some(scan.into()),
            });
        }
        let (mut rec, data) = native::read_file_record(path, None)?;
        rec.scan = Some(self.scan(&rec.sha, &data)?);
        if let Some(before) = id
            && !rec.is_symlink
            && rec.id == Some(before)
            && self.sdk.len() < native::MAX_DIRECT_INCLUDED
            && self.by_content.contains_key(&rec.sha)
            && Self::sdk_id(path, sdk, started) == Some(before)
        {
            self.sdk.insert(before.stamp_string(), rec.sha.clone());
            self.inserted += 1;
        }
        Some(rec)
    }

    pub(super) fn save(&self, store: &Store, key: &str) {
        // Avoid rewriting a large table for every TU's private headers.
        if self.inserted >= 16
            && let Some(text) = self.encode(key)
            && let Ok(Some(_lock)) = store.write_lock()
        {
            let _ = store.write_direct(key, &text);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash::hex_of;

    #[test]
    fn only_a_matching_complete_header_table_can_supply_a_scan() {
        let mut memo = Memo::default();
        let data = b"#include \"x.h\"\n#include_next <sys/y.h>\n#if __has_include(<z.h>)\n#endif\nconst char *s = __FILE__;\n";
        let digest = hex_of(data);
        let fresh = memo.scan(&digest, data).unwrap();
        let text = memo.encode("tool").unwrap();
        let mut loaded = Memo::decode("tool", &text).unwrap();
        assert_eq!(loaded.inserted, 0);
        let scan = loaded.scan(&digest, data).unwrap();
        assert_eq!(loaded.inserted, 0);
        assert_eq!(scan.directives, fresh.directives);
        assert_eq!(scan.uses_file_macro, fresh.uses_file_macro);
        assert_eq!(scan.has_line_directive, fresh.has_line_directive);
        assert_eq!(scan.computed, fresh.computed);
        let other = b"#include <changed.h>\n";
        assert_eq!(
            loaded.scan(&hex_of(other), other).unwrap().directives[0].name,
            "changed.h"
        );
        assert_eq!(loaded.inserted, 1);
        let clock = b"const char *s = __TIME__;\n";
        assert!(loaded.scan(&hex_of(clock), clock).is_none());
        assert_eq!(loaded.inserted, 1);
        assert!(Memo::decode("wrong tool", &text).is_none());
        assert!(Memo::decode("tool", &text.replace("x.h", "x.c")).is_none());
        assert!(Memo::decode("tool", &text[..text.len() - 1]).is_none());
    }
    #[test]
    fn sdk_fingerprints_require_settled_regular_files_and_refresh_on_change() {
        use std::{
            fs,
            time::{Duration, UNIX_EPOCH},
        };
        let base = std::env::temp_dir().join(format!(
            "forge-sdk-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let sdk = base.join("sdk");
        fs::create_dir_all(&sdk).unwrap();
        let file = sdk.join("defs.h");
        let alias = sdk.join("alias.h");
        let project = base.join("project.h");
        let first = b"#include <old.h>\n";
        let second = b"#include <new.h>\n";
        fs::write(&file, first).unwrap();
        std::os::unix::fs::symlink(&file, &alias).unwrap();
        fs::write(&project, first).unwrap();
        let mut memo = Memo::default();
        let after = SystemTime::now() + Duration::from_secs(3);
        assert!(Memo::sdk_id(&file, &sdk, UNIX_EPOCH).is_none());
        for p in [&project, &alias, &sdk.join("../project.h")] {
            assert!(Memo::sdk_id(p, &sdk, after).is_none());
            assert_eq!(memo.read(p, &sdk, after).unwrap().sha, hex_of(first));
        }
        assert!(memo.sdk.is_empty());
        assert_eq!(memo.read(&file, &sdk, after).unwrap().sha, hex_of(first));
        assert_eq!(memo.sdk.len(), 1);
        let mut loaded = Memo::decode("scope", &memo.encode("scope").unwrap()).unwrap();
        assert_eq!(loaded.read(&file, &sdk, after).unwrap().sha, hex_of(first));
        assert_eq!(loaded.inserted, 0);
        let next = sdk.join("replace.h");
        fs::write(&next, second).unwrap();
        fs::rename(&next, &file).unwrap();
        let new = loaded.read(&file, &sdk, after).unwrap();
        assert_eq!(new.sha, hex_of(second));
        assert_eq!(new.scan.unwrap().directives[0].name, "new.h");
        fs::remove_dir_all(&base).unwrap();
    }
}
