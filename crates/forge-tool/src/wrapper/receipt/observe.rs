//! Independent observations either side of exec. Never serialize rustc or
//! linker argument values, diagnostics, environment or raw response files.
use super::{check, invalid, path_str, sha, string, unit_dir, Invocation, TARGET};
use crate::sha256;
use serde_json::{Value, json};
use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;
use std::process::Command;

fn argv<'a>(args: impl Iterator<Item = &'a OsStr>) -> String {
    let mut h = blake3::Hasher::new();
    for arg in args { h.update(arg.as_encoded_bytes()).update(&[0]); }
    h.finalize().to_hex().to_string()
}

pub(super) fn binary_depinfo(inv: &Invocation) -> bool {
    inv.hashed.iter().rev().find_map(|&(flag, value)| {
        let key = value.split_once('=').map_or(value, |(key, _)| key);
        (flag == "-Z" && super::super::same_flag_name(key, "binary-dep-depinfo")).then_some(value)
    }) == Some("binary-dep-depinfo")
}

pub(super) fn invocation(cmd: &Command) -> io::Result<Value> {
    let args = cmd.get_args().map(|v| v.to_str().ok_or_else(|| invalid("invalid compiler argument"))).collect::<io::Result<Vec<_>>>()?;
    let inv = Invocation::parse(args.iter().copied()).ok_or_else(|| invalid("unsupported compiler arguments"))?;
    let host = inv.is_proc_macro() && inv.target.is_none();
    check(!inv.hashed.iter().any(|&(flag, value)| {
        let key = value.split('=').next().unwrap_or_default().replace('_', "-");
        matches!(flag, "-C" | "--codegen" | "-Z") && (key.starts_with("profile-")
            || matches!(key.as_str(), "llvm-args" | "sample-profile-use" | "pgo-use" | "crate-attr"))
    }), "PGO or unsupported compiler override")?;
    check(inv.uncacheable.is_none() && binary_depinfo(&inv), "missing binary dependency observation")?;
    let mut record = json!({"argv_blake3":argv(cmd.get_args()), "rustc_sha256":sha(Path::new(cmd.get_program()))?,
        "crate":inv.crate_name, "target":inv.target, "host_macro":host, "binary_depinfo":true});
    let root = inv.hashed.iter().find(|(k,_)| *k == "input").ok_or_else(|| invalid("missing source"))?.1;
    let cwd = std::env::current_dir()?;
    record["source"] = json!(super::direct_path(&cwd.join(root))?);
    if host {
        check(!inv.has_explicit_codegen_backend() && !inv.has_explicit_linker() && inv.search_dirs.is_empty()
            && !inv.hashed.iter().any(|&(k,_)| matches!(k, "--sysroot" | "-l")),
            "unsupported host macro inputs")?;
    } else {
        let plugins = inv.hashed.iter().filter_map(|&(k,v)| (k == "-Z").then(|| v.strip_prefix("codegen-backend=")).flatten()).collect::<Vec<_>>();
        check(plugins.len() == 1 && inv.target == Some(TARGET)
            && !super::super::codegen_options(inv.hashed.iter().copied()).any(|(k,_)| matches!(k.as_ref(), "lto" | "linker-plugin-lto")),
            "unsupported target invocation or LTO")?;
        record["plugin_sha256"] = json!(sha(Path::new(plugins[0]))?);
    }
    let mut externs = std::collections::BTreeSet::new();
    for item in &inv.externs {
        // Cargo's pathless proc_macro is required in the pinned sysroot
        // dependency set for every accepted host macro, even without this flag.
        if host && item.spec == "proc_macro" && item.path.is_none() { continue }
        let path = item.path.ok_or_else(|| invalid("unresolved extern"))?;
        externs.insert(super::direct_path(&cwd.join(path))?);
    }
    record["externs"] = json!(externs);
    Ok(record)
}

fn request_pin(dir: &Path) -> io::Result<&str> {
    dir.parent().and_then(Path::file_name).and_then(OsStr::to_str).ok_or_else(|| invalid("missing request identity"))
}

pub(in crate::wrapper) fn observe_spawn(cmd: &Command) {
    let Some(dir) = unit_dir().filter(|d| d.is_dir()) else { return };
    let result = invocation(cmd).and_then(|mut value| {
        value["request_sha256"] = json!(request_pin(&dir)?);
        File::create_new(dir.join("spawn"))?.write_all(value.to_string().as_bytes())
    });
    if let Err(e) = result {
        eprintln!("forge: compiler observation unavailable: {e}");
        let _ = File::create_new(dir.join("invalid"));
    }
}

// Use the existing Forge executable as a private GCC -B ld.lld adapter.
// If GCC selects anything else there is no linker witness. Do not infer the
// linker from -fuse-ld, a version string, or the existence of a tar file.
pub(super) fn configure(dir: &Path, extra: &mut [String]) -> io::Result<()> {
    let path = path_str(dir)?;
    check(!path.contains([',',' ']), "unsupported private linker path")?;
    let arg = extra.iter_mut().find(|a| a.starts_with("-Clink-arg=-B")).ok_or_else(|| invalid("no bundled LLD selection"))?;
    #[cfg(target_os = "linux")]
    std::os::unix::fs::symlink(std::env::current_exe()?, dir.join("ld.lld"))?;
    *arg = format!("-Clink-arg=-B{path}/");
    Ok(())
}

#[cfg(target_os = "linux")]
pub(crate) fn linker(program: Option<&OsStr>) -> Option<i32> {
    let program = Path::new(program?);
    if program.file_name()? != "ld.lld" { return None }
    let dir = std::path::PathBuf::from(std::env::var_os("__FORGE_RECEIPT_UNIT")?);
    if program != dir.join("ld.lld") { return None }
    let run = || -> io::Result<i32> {
        let root = std::path::PathBuf::from(std::env::var_os("__FORGE_SYSROOT").ok_or_else(|| invalid("no sysroot"))?);
        let lld = root.join("lib/rustlib").join(TARGET).join("bin/rust-lld").canonicalize()?;
        let digest = sha(&lld)?;
        let mut cmd = Command::new(&lld);
        cmd.args(["-flavor", "gnu"]).args(std::env::args_os().skip(1));
        cmd.arg(format!("--reproduce={}", dir.join("repro.tar").display())).arg(format!("-Map={}", dir.join("link.map").display()));
        let status = cmd.status()?;
        if !status.success() { return Ok(status.code().unwrap_or(1)) }
        let observe = || -> io::Result<()> {
            let args: Vec<_> = cmd.get_args().collect();
            let outputs = args.windows(2).filter(|w| w[0] == "-o").map(|w| Path::new(w[1])).collect::<Vec<_>>();
            check(outputs.len() == 1 && !args.iter().any(|a| a.as_encoded_bytes().starts_with(b"@")) && digest == sha(&lld)?, "ambiguous LLD execution")?;
            let value = json!({"request_sha256":request_pin(&dir)?,"lld_sha256":digest,"argv_blake3":argv(cmd.get_args()),"output_sha256":sha(outputs[0])?,
                "map_sha256":sha(&dir.join("link.map"))?,"repro_sha256":sha(&dir.join("repro.tar"))?});
            File::create_new(dir.join("linked"))?.write_all(value.to_string().as_bytes())
        };
        if let Err(e) = observe() {
            eprintln!("forge: linker evidence unavailable: {e}");
            let _ = File::create_new(dir.join("invalid"));
        }
        Ok(0)
    };
    Some(run().unwrap_or_else(|e| { eprintln!("forge: cannot run bundled LLD: {e}"); 1 }))
}

pub(super) fn linked(dir: &Path, output: &str, pins: &Value, map: &str) -> io::Result<Value> {
    let value: Value = serde_json::from_slice(&fs::read(dir.join("linked"))?)?;
    let lld = string(&pins["lld"])?;
    check(lld.len() == 64 && lld.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        && value["output_sha256"] == output && value["lld_sha256"] == lld
        && value["map_sha256"] == sha256::hex_of(map.as_bytes()) && value["repro_sha256"] == sha(&dir.join("repro.tar"))?
        && blake3::Hash::from_hex(string(&value["argv_blake3"])?).is_ok(), "linker identity, execution or output mismatch")?;
    Ok(value)
}
