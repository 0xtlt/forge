//! The only supported producer is a dedicated static-data crate. Match
//! its *entire* compiler input, not a regex over arbitrary Rust (comments,
//! cfg, shadowed macros and generated tokens would all be ambiguous).
use super::{check, invalid, path_str, sha, string};
use crate::sha256;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io;
use std::path::Path;

fn walk(root: &Path, dir: &Path, files: &mut BTreeMap<String, String>) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let kind = entry.file_type()?;
        if kind.is_dir() {
            walk(root, &path, files)?;
        } else {
            check(kind.is_file(), "symlink or special inventory entry")?;
            let name = path_str(path.strip_prefix(root).map_err(|_| invalid("outside inventory"))?)?;
            check(name.bytes().all(|b| b.is_ascii_alphanumeric() || b"_./-".contains(&b)), "unsupported relative path")?;
            files.insert(name.to_owned(), sha(&path)?);
        }
    }
    Ok(())
}

pub(super) fn required(request: &Value) -> io::Result<Vec<Value>> {
    check(request["linker"] == "rust-lld-gnu", "Zig/cargo-zigbuild and external linkers unsupported")?;
    super::digest(&request["build_id"])?;
    let groups = request["inventories"].as_array().filter(|a| !a.is_empty()).ok_or_else(|| invalid("missing complete inventories"))?;
    let mut out = Vec::new();
    let mut names = HashSet::new();
    let mut hashes = HashSet::new();
    for group in groups {
        match string(&group["mode"])? {
            "direct-static" => (),
            "generated" => return Err(invalid("build.rs/OUT_DIR generated input mapping unavailable")),
            "include_dir" => return Err(invalid("proc-macro include_dir input mapping unavailable")),
            _ => return Err(invalid("unsupported migration producer")),
        }
        let name = string(&group["crate"])?;
        check(names.insert(name) && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'), "invalid or duplicate producer")?;
        let root = Path::new(string(&group["directory"])?);
        check(super::direct_path(root)?.is_dir(), "noncanonical inventory root")?;
        let base = root.file_name().and_then(|s| s.to_str()).ok_or_else(|| invalid("missing inventory name"))?;
        check(base.bytes().all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b)), "unsupported inventory name")?;
        let source = root.with_file_name("lib.rs");
        let mut files = BTreeMap::new();
        walk(root, root, &mut files)?;
        check(!files.is_empty() && group["files"] == json!(files), "inventory changed (addition, removal or content)")?;
        let mut expected = String::new();
        for (i, (relative, digest)) in files.iter().enumerate() {
            let path = root.join(relative);
            let len = fs::metadata(&path)?.len();
            check(len != 0 && hashes.insert(digest.clone()), "empty or shared migration bytes")?;
            let symbol = format!("{name}_MIGRATION_{i}");
            expected.push_str(&format!("#[unsafe(no_mangle)]\npub static {symbol}: [u8; {len}] = *include_bytes!(\"{base}/{relative}\");\n"));
            out.push(json!({"crate":name, "path":path, "relative":relative, "sha256":digest, "source":source,
                "section":format!(".rodata.{symbol}")}));
        }
        check(source.canonicalize()? == source && sha(&source)? == sha256::hex_of(expected.as_bytes()), "not the dedicated direct include_bytes producer")?;
    }
    Ok(out)
}
