//! Replay the same checks at publication and for the original build only. The trusted receipt
//! pin authenticates the ephemeral spawn, dep-info, map and reproducer
//! observations; no attempt is made to infer them from surviving products.
use super::{SCHEMA, TARGET, backend, check, contributions, digest, direct_path, embedded, invalid, link, no_pgo, sha, string};
use crate::sha256;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io;
use std::path::Path;

type Records = BTreeMap<String, Value>;
const SCOPE: &str = "original-build-only";

pub(super) fn tools(pins: &Value, paths: &Value, forge: &str) -> io::Result<()> {
    check(digest(&pins["forge"])? == forge && pins["system"].is_object(), "wrong verifier or missing system pins")?;
    for name in ["rustc", "driver", "lld", "plugin"] {
        let path = Path::new(string(&paths[name])?);
        check(path.is_absolute() && sha(path)? == digest(&pins[name])?, "missing or changed tool")?;
    }
    Ok(())
}

fn units<'a>(units: &'a Records, pins: &Value, sysroot: &Path) -> io::Result<&'a str> {
    let mut products = BTreeMap::<&str, &Value>::new();
    let mut binary = None;
    for (output, unit) in units {
        let kind = string(&unit["kind"])?;
        let spawn = &unit["invocation"];
        let host = kind == "proc-macro";
        check(matches!(kind, "proc-macro" | "rlib" | "bin") && unit["output"] == output.as_str()
            && string(&unit["crate"])? == string(&spawn["crate"])? && unit["rustc_sha256"] == pins["rustc"]
            && spawn["rustc_sha256"] == pins["rustc"] && spawn["host_macro"] == host && spawn["binary_depinfo"] == true,
            "invalid compiler observation")?;
        digest(&spawn["argv_blake3"])?;
        let mut text = string(&unit["depinfo"])?.to_owned();
        check(!text.lines().any(|s| s.trim_start().starts_with('#')), "unexpected dep-info directive")?;
        if let Some(at) = unit.get("bootstrap_at") {
            let at = at.as_u64().and_then(|n| usize::try_from(n).ok()).ok_or_else(|| invalid("invalid bootstrap position"))?;
            check(text.get(..at).is_some_and(|s| s.is_empty() || s.ends_with('\n')), "invalid bootstrap marker")?;
            text.insert_str(at, super::BOOTSTRAP);
        }
        check(sha256::hex_of(text.as_bytes()) == digest(&unit["depinfo_sha256"])?, "changed dep-info")?;
        let paths = super::input_paths(&text, Path::new(output), Path::new(string(&unit["cwd"])?))?;
        let inputs = unit["inputs"].as_object().ok_or_else(|| invalid("missing compiler inputs"))?;
        check(inputs.len() == paths.len() && paths.iter().all(|p| inputs.contains_key(p)), "dep-info and inputs disagree")?;
        if host {
            check(output.ends_with(".so") && spawn.get("target") == Some(&Value::Null) && inputs.keys().any(|name| {
                let path = Path::new(name);
                path.parent() == Some(sysroot) && path.file_name().and_then(|n| n.to_str()).is_some_and(|n|
                    n.starts_with("libproc_macro-") && (n.ends_with(".rlib") || n.ends_with(".rmeta")))
            }), "invalid host macro or missing sysroot dependency")?;
        } else {
            check(unit["plugin_sha256"] == pins["plugin"] && unit["strict"] == true && unit["backend"] == "forge-direct-v3"
                && spawn["plugin_sha256"] == pins["plugin"] && spawn["target"] == TARGET && unit["target"] == TARGET,
                "missing strict target producer")?;
            let (links, policy) = backend(string(&unit["witness"])?, spawn, Path::new(output), &fs::read(output)?,
                kind == "bin", &crate::hash::hex_of(text.as_bytes()))?;
            check(unit["link_inputs"] == links && unit["policy"] == policy, "changed producer evidence")?;
            if kind == "bin" {
                check(binary.replace(output.as_str()).is_none(), "multiple executables")?;
            } else {
                check(output.ends_with(".rlib"), "not a target archive")?;
            }
        }
        let emitted = unit["products"].as_object().ok_or_else(|| invalid("missing products"))?;
        check(emitted.get(output) == Some(&unit["sha256"]), "missing output digest")?;
        for (path, value) in emitted {
            check(path == output || (kind == "rlib" && Path::new(path) == Path::new(output).with_extension("rmeta")), "unexpected compiler product")?;
            check(sha(&direct_path(Path::new(path))?)? == digest(value)? && products.insert(path.as_str(), value).is_none(), "stale or duplicate product")?;
        }
    }
    let mut checked = BTreeMap::<&str, String>::new();
    for unit in units.values() {
        let inputs = unit["inputs"].as_object().filter(|m| !m.is_empty()).ok_or_else(|| invalid("missing compiler inputs"))?;
        let spawn = &unit["invocation"];
        check(inputs.contains_key(string(&spawn["source"])?), "missing compiler source")?;
        for ext in spawn["externs"].as_array().ok_or_else(|| invalid("missing extern observations"))? {
            let name = string(ext)?;
            check(inputs.contains_key(name) && matches!(Path::new(name).extension().and_then(|s| s.to_str()), Some("rlib" | "rmeta" | "so")),
                "extern missing from rustc binary dependencies")?;
        }
        for (name, value) in inputs {
            let path = Path::new(name);
            if !checked.contains_key(name.as_str()) {
                checked.insert(name, sha(&direct_path(path)?)?);
            }
            check(checked[name.as_str()] == digest(value)?, "stale compiler input")?;
            if path.parent() == Some(sysroot) {
                check(pins["system"][name.as_str()] == *value, "untrusted sysroot input")?;
            } else if matches!(path.extension().and_then(|s| s.to_str()), Some("rlib" | "rmeta" | "so")) {
                check(products.get(name.as_str()).copied() == Some(value), "missing compiler dependency producer")?;
            }
        }
    }
    binary.ok_or_else(|| invalid("missing binary producer"))
}

fn link_inputs(files: &Records, units: &Records, binary: &Value, pins: &Value, sysroot: &Path, needed: &[&str]) -> io::Result<()> {
    let mut expected = binary["link_inputs"].as_object().ok_or_else(|| invalid("missing linker inputs"))?.clone();
    let mut shared = HashSet::new();
    for (name, record) in files {
        let path = Path::new(name);
        let origin = string(&record["origin"])?;
        let hash = digest(&record["sha256"])?;
        let role = expected.remove(name);
        match origin {
            "object" | "allocator" => check(role.is_some_and(|r| r["role"] == origin), "unaccounted target object")?,
            "forge-rlib" | "sysroot" => {
                let data = fs::read(path)?;
                check(role.is_some_and(|r| r["role"] == "static" && r["blake3"] == crate::hash::hex_of(&data))
                    && sha256::hex_of(&data) == hash, "stale linked archive")?;
                let owner = if origin == "sysroot" {
                    check(path.parent() == Some(sysroot) && pins["system"][name.as_str()] == hash, "untrusted std library")?;
                    None
                } else {
                    let owner = units.get(name).ok_or_else(|| invalid("missing archive producer"))?;
                    check(owner["kind"] == "rlib" && owner["sha256"] == hash && owner["products"].as_object().is_some_and(|m|
                        m.iter().any(|(p, d)| binary["inputs"][p.as_str()] == *d)), "untracked linked archive")?;
                    Some(owner)
                };
                check(contributions::archive(&data, owner)? == record["members"], "changed archive members")?;
            }
            "system" => {
                check(role.is_none() && pins["system"][name.as_str()] == hash && sha(path)? == hash, "stale native or shared input")?;
                shared.insert(name.rsplit('/').next().unwrap());
            }
            "rustc-symbols" => check(role.is_none() && pins["symbols"] == hash && name.ends_with("/symbols.o"), "untrusted symbols object")?,
            "lld-control" => check(role.is_none() && matches!(name.as_str(), "/response.txt" | "/version.txt"), "invalid LLD record")?,
            _ => return Err(invalid("unknown link contribution")),
        }
    }
    check(expected.is_empty() && files.contains_key("/response.txt") && files.contains_key("/version.txt")
        && needed.iter().all(|lib| shared.contains(lib)), "incomplete link evidence")
}

pub(super) struct Observations<'a> {
    pub paths: &'a Value,
    pub records: &'a Records,
    pub files: &'a Records,
    pub linked: &'a Value,
    pub map: &'a str,
    pub sysroot: &'a Path,
}

pub(super) fn assemble(request: &Value, request_hash: &str, elf: &[u8], observations: Observations<'_>) -> io::Result<Value> {
    let Observations { paths, records, files, linked, map, sysroot } = observations;
    let pins = &request["pins"];
    tools(pins, paths, digest(&pins["forge"])?)?;
    check(linked["request_sha256"] == request_hash && records.values().all(|u| u["invocation"]["request_sha256"] == request_hash),
        "observations from another build")?;
    let output = units(records, pins, sysroot)?;
    let binary = &records[output];
    let hash = sha256::hex_of(elf);
    check(binary["sha256"] == hash && linked["output_sha256"] == hash && linked["lld_sha256"] == pins["lld"], "changed executable or linker")?;
    for key in ["map_sha256", "repro_sha256", "argv_blake3"] { digest(&linked[key])?; }
    let needed = crate::front::elf_needed(elf).ok_or_else(|| invalid("missing dynamic table"))?;
    link_inputs(files, records, binary, pins, sysroot, &needed)?;
    let rows = link::rows(map, files)?;
    let proof = embedded(request, records, files, &rows, elf)?;
    let externs = binary["invocation"]["externs"].as_array().ok_or_else(|| invalid("missing executable externs"))?;
    check(proof.iter().all(|item| externs.contains(&item["rlib"])), "migration rlib not a direct executable extern")?;
    Ok(json!({"schema":SCHEMA, "status":"evidence", "scope":SCOPE, "request_sha256":request_hash,"build_id":request["build_id"],
        "executable":request["executable"],"sha256":hash,"linked_output":output,"units":records,"embedded":proof,
        "sysroot_lib":sysroot,"forge_sha256":pins["forge"],"tools":paths,"linker":linked,"lld_inputs":files,
        "map_rows":map,"map_inputs":link::live_inputs(&rows),"needed":needed}))
}

// No Cargo invocation is resolved here. Requiring the scope at the command
// boundary prevents treating the pins as a match for a new build intent.
pub(super) fn pinned<'a>(args: &'a [String], forge: &str) -> io::Result<&'a str> {
    let [scope, path, request_pin, receipt_pin, exe_pin] = args else {
        return Err(invalid("expected --original-build-only REQUEST REQUEST_SHA256 RECEIPT_SHA256 EXECUTABLE_SHA256"));
    };
    check(scope.strip_prefix("--") == Some(SCOPE), "only --original-build-only is supported")?;
    no_pgo()?;
    let read = |path: &Path, pin: &str| -> io::Result<Vec<u8>> {
        let path = direct_path(path)?;
        check(path.is_file(), "missing regular file")?;
        let bytes = fs::read(path)?;
        check(sha256::hex_of(&bytes) == pin, "trusted digest mismatch")?;
        Ok(bytes)
    };
    let request: Value = serde_json::from_slice(&read(Path::new(path), request_pin)?)?;
    let bytes = read(Path::new(&format!("{path}.receipt.json")), receipt_pin)?;
    let value: Value = serde_json::from_slice(&bytes)?;
    check(value["schema"] == SCHEMA && value["status"] == "evidence" && value["scope"] == SCOPE && value["request_sha256"] == request_pin.as_str()
        && value["build_id"] == request["build_id"] && value["sha256"] == exe_pin.as_str() && value["forge_sha256"] == forge
        && request["pins"]["forge"] == forge, "unavailable or unrelated receipt")?;
    let elf = read(Path::new(string(&request["executable"])?), exe_pin)?;
    let replay = assemble(&request, request_pin, &elf, Observations {
        paths: &value["tools"],
        records: &serde_json::from_value(value["units"].clone())?,
        files: &serde_json::from_value(value["lld_inputs"].clone())?,
        linked: &value["linker"],
        map: string(&value["map_rows"])?,
        sysroot: Path::new(string(&value["sysroot_lib"])?),
    })?;
    check(replay.to_string().as_bytes() == bytes, "malformed or inconsistent receipt")?;
    Ok(exe_pin)
}

pub(crate) fn verify(args: &[String]) -> i32 {
    match std::env::current_exe().and_then(|path| sha(&path)).and_then(|forge| pinned(args, &forge)) {
        Ok(digest) => { println!("{digest}"); 0 }
        Err(e) => { eprintln!("forge: receipt verification unavailable: {e}"); 1 }
    }
}
