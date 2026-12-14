use super::{check, invalid, link, string};
use crate::{hash, sha256};
use forge::receipt::{members, metadata_only, relocatable};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet};
use std::io::{self, Read};
use std::path::Path;

// Only independently pinned system inputs may lack a fresh target producer.
// A native member bundled into an otherwise strict rlib is still unknown.
pub(super) fn archive(bytes: &[u8], owner: Option<&Value>) -> io::Result<Value> {
    let mut objects = BTreeMap::new();
    if let Some(unit) = owner {
        for (path, row) in unit["link_inputs"].as_object().ok_or_else(|| invalid("missing object evidence"))? {
            let name = path.rsplit('/').next().unwrap();
            check(objects.insert(name, string(&row["blake3"])?).is_none(), "ambiguous producer object")?;
        }
    }
    let mut result = BTreeMap::new();
    for (name, data) in members(bytes).ok_or_else(|| invalid("thin, invalid or ambiguous archive"))? {
        let data = data.as_ref();
        if owner.is_some() && !(name == "lib.rmeta" && metadata_only(data)) {
            check(relocatable(data) && objects.remove(name).is_some_and(|digest| hash::matches(data, digest)), "unwitnessed or changed rlib member")?;
        }
        result.insert(name, sha256::hex_of(data));
    }
    check(objects.is_empty(), "missing producer object")?;
    Ok(json!(result))
}

pub(super) fn collect(reader: impl Read, binary: &Value, units: &BTreeMap<String, Value>, pins: &Value, sysroot: &Path, needed: &[&str]) -> io::Result<BTreeMap<String, Value>> {
    let mut expected = binary["link_inputs"].as_object().ok_or_else(|| invalid("missing backend inputs"))?.clone();
    let mut files = BTreeMap::new();
    let mut shared = HashSet::new();
    link::reproduce(reader, |path, bytes| {
        let digest = sha256::hex_of(bytes);
        let mut producer = None;
        check(!bytes.starts_with(b"!<thin>\n"), "thin archive unsupported")?;
        let origin = if let Some(row) = expected.remove(path) {
            check(hash::matches(bytes, string(&row["blake3"])?), "backend/linker input mismatch")?;
            if row["role"] != "static" {
                check(relocatable(bytes), "not a target object")?;
                string(&row["role"])?.to_owned()
            } else if Path::new(path).parent() == Some(sysroot) {
                check(pins["system"][path] == digest, "untrusted sysroot archive")?;
                "sysroot".into()
            } else {
                let owner = units.get(path).ok_or_else(|| invalid("missing linked library producer"))?;
                check(owner["kind"] == "rlib" && owner["sha256"] == digest && bytes.starts_with(b"!<arch>\n"), "wrong linked library producer")?;
                check(owner["products"].as_object().is_some_and(|m| m.iter().any(|(p, d)| binary["inputs"][p.as_str()] == *d)), "compiler/linker dependency mismatch")?;
                producer = Some(owner);
                "forge-rlib".into()
            }
        } else if matches!(path, "/response.txt" | "/version.txt") {
            check(!bytes.is_empty() && (path != "/version.txt" || bytes.starts_with(b"LLD ")), "missing LLD control record")?;
            "lld-control".into()
        } else if path.ends_with("/symbols.o") && metadata_only(bytes) && pins["symbols"] == digest {
            "rustc-symbols".into()
        } else {
            check(!path.ends_with(".rlib") && ["/usr/lib/", "/lib/", "/lib64/", "/usr/lib64/"].iter().any(|prefix| path.starts_with(*prefix))
                && pins["system"][path] == digest, "unaccounted native, shared or extra linker input")?;
            if bytes.starts_with(b"\x7fELF\x02\x01") && bytes.get(16..18) == Some(&[3, 0]) {
                check(shared.insert(path.rsplit('/').next().unwrap().to_owned()), "ambiguous shared library")?;
            }
            "system".into()
        };
        let mut value = json!({"origin":origin,"sha256":digest});
        if bytes.starts_with(b"!<arch>\n") { value["members"] = archive(bytes, producer)?; }
        check(files.insert(path.to_owned(), value).is_none(), "duplicate linker input")
    })?;
    check(expected.is_empty() && files.contains_key("/response.txt") && files.contains_key("/version.txt"), "incomplete LLD reproducer")?;
    check(needed.iter().all(|lib| shared.contains(*lib)), "unaccounted DT_NEEDED library")?;
    Ok(files)
}
