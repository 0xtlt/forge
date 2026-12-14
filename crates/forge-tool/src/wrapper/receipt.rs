//! Opt-in, local evidence for one fresh Cargo build. FORGE_RECEIPT_REQUEST
//! names a JSON request (see tests); the result is <request>.receipt.json,
//! create-new. Only consume `evidence` from a successful invocation in a
//! trusted workspace. Pin its bytes externally; this is not a signature.
//! v3 request: unique caller-generated `build_id` (32 random bytes in lower
//! hex), absolute `executable`, `linker: rust-lld-gnu`, `pins` with
//! lowercase SHA-256 of `forge`, `rustc`, `driver`, `plugin`, `lld`, `symbols` (if
//! rustc emits symbols.o), `system` (absolute path -> SHA-256 of approved
//! std, CRT, scripts, native and shared link inputs), and `inventories`:
//! [{crate,mode:direct-static,directory,files:{relative_path:sha256}}].
//! Each directory is canonical, recursive, all files, no symlinks; adjacent
//! lib.rs must match inventory::required exactly. Each migration library must
//! be a direct --extern of the sole executable. No build.rs/generated or
//! include_dir mapping, Zig, custom linker, incremental, deferred or store
//! reuse. Native explicit TARGET, --no-store --no-llvm-fallback, default
//! bundled LLD via GCC, FORGE_LTO=0 FORGE_LAZY_LIBS=0, profile lto=false
//! (no -C lto, local CGU merge permitted). Link-time strip only. No external
//! assembly (including inline templates). LLVM host proc-macros require
//! binary dep-info, pinned sysroot inputs and fresh observed dependencies;
//! do not enable bootstrap on a stable LLVM host to obtain evidence.
//!
//! `forge verify-receipt --original-build-only REQUEST REQUEST_SHA256 RECEIPT_SHA256 EXECUTABLE_SHA256`
//! takes an absolute request path and three lowercase hex pins. Exit 0 and
//! the expected executable digest on stdout verify only the original pinned
//! build and its recorded inputs. Never use this as a cache key or proof of
//! equivalence to another Cargo configuration, features or FORGE_OPT. A
//! new build intent needs a fresh build and independent pins. Before a
//! fresh build hash the independent request; after observing a successful
//! build hash both newly created files directly. Keep these three pins in
//! trusted storage, never recover them from the candidate or its cache.
//! A hash cannot prove who observed it. Keep the build tree and tools;
//! missing files, symlinked sources, PGO and arbitrary rustc env-deps are
//! unsupported. Only the wrapper's fixed bootstrap mode is allowed.
//! Consumer: independently pin the tools/toolchain including rustc_driver,
//! trusted workspace and system file set, full inventory and raw request;
//! require a new destination, successful invocation and exact schema/status.
//! Pin the resulting receipt outside the artifact store at build time. On
//! verification compare that pin, request and current inventories (including new
//! files), compiler inputs and executable SHA-256. Require exactly one
//! embedded row per file, matching unit, member, section, nonoverlapping
//! executable range and digest. Never trust self-declared pins, stale paths,
//! partial/unavailable JSON or a changed post-link binary. This does not
//! attest runtime library resolution or arbitrary build script execution.
//! `invocation.argv_blake3` hashes each raw argument after argv[0] followed
//! by NUL, in order. Compare to the independent plugin `policy.argv_blake3`;
//! both must match a trusted spawn observation, not a hash chosen by a cache.
//! Only `local_lto` may vary. `strict-native-no-pgo` requires Forge codegen,
//! no incremental/deferred/whole-program mode and strict wrapper selection.

mod contributions;
mod inventory;
mod link;
mod observe;
mod validate;
pub(crate) use validate::verify;
use inventory::required;
pub(super) use observe::observe_spawn;
#[cfg(target_os = "linux")]
pub(crate) use observe::linker;
#[cfg(all(test, target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
mod tests;

use super::{Ctx, Invocation, parse_depinfo, refuses_llvm, reported_artifact};
use crate::{hash, sha256};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

const TARGET: &str = "x86_64-unknown-linux-gnu";
const SCHEMA: &str = "forge.local-build.v3";

pub(crate) fn clear(cmd: &mut Command) {
    cmd.env_remove("FORGE_RECEIPT_REQUEST").env_remove("__FORGE_RECEIPT_DIR").env_remove("__FORGE_RECEIPT_UNIT");
}

pub(crate) fn passthrough(cmd: &mut Command) -> io::Result<()> {
    let path = std::env::var_os("FORGE_RECEIPT_REQUEST");
    decline_passthrough(cmd, path.as_deref().map(Path::new))
}

fn decline_passthrough(cmd: &mut Command, request: Option<&Path>) -> io::Result<()> {
    clear(cmd);
    if let Some(path) = request {
        let reason = "Cargo passthrough (including zigbuild) has no Forge compiler or linker observations";
        eprintln!("forge: receipt unavailable: {reason}");
        let mut file = destination(path)?;
        file.write_all(json!({"schema":SCHEMA,"status":"unavailable","reason":reason}).to_string().as_bytes())?;
    }
    Ok(())
}

fn destination(path: &Path) -> io::Result<File> {
    check(path.is_absolute() && path.is_file(), "missing absolute receipt request")?;
    let mut options = File::options();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    options.open(format!("{}.receipt.json", path_str(path)?))
}

fn digest(value: &Value) -> io::Result<&str> {
    let s = string(value)?;
    check(s.len() == 64 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)), "invalid digest")?;
    Ok(s)
}

// Preserve the spelling rustc actually resolved. A canonical target alone
// would still hash correctly after a source symlink was redirected.
fn direct_path(path: &Path) -> io::Result<PathBuf> {
    let absolute = path.canonicalize()?;
    check(path.is_absolute() && absolute == path, "symlinked or indirect compiler path")?;
    Ok(absolute)
}

fn no_pgo() -> io::Result<()> {
    check(["FORGE_PGO_USE", "FORGE_PGO_GEN", "FORGE_PGO_ATOMIC"].iter().all(|key| std::env::var_os(key).is_none()), "PGO inputs unsupported")
}

fn invalid(reason: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason)
}

fn check(condition: bool, reason: &str) -> io::Result<()> {
    if condition { Ok(()) } else { Err(invalid(reason)) }
}

fn string(value: &Value) -> io::Result<&str> {
    value.as_str().filter(|s| !s.is_empty()).ok_or_else(|| invalid("missing string"))
}

fn path_str(path: &Path) -> io::Result<&str> {
    path.to_str().filter(|p| !p.contains(['\n', '\t', '\r'])).ok_or_else(|| invalid("unsupported path"))
}

fn sha(path: &Path) -> io::Result<String> {
    check(path.is_file(), "missing input or output")?;
    Ok(sha256::hex_of(&fs::read(path)?))
}

pub(crate) struct Build {
    dir: PathBuf,
    file: File,
    request: Value,
    request_sha256: String,
    rustc_sha256: String,
    plugin_sha256: String,
    sysroot_lib: PathBuf,
    forge_sha256: String,
    tools: Value,
}

impl Build {
    pub(crate) fn start(cmd: &mut Command, session: Option<&Path>, subcommand: Option<&str>, no_store: bool, strict: bool, rustc: &Path) -> io::Result<Option<Self>> {
        let Some(path) = std::env::var_os("FORGE_RECEIPT_REQUEST") else { return Ok(None) };
        let path = Path::new(&path);
        check(path.is_absolute(), "expected absolute request path")?;
        let bytes = fs::read(path)?;
        let request: Value = serde_json::from_slice(&bytes)?;
        let exe = Path::new(string(&request["executable"])?);
        check(exe.is_absolute(), "expected an absolute executable path")?;
        let enabled = strict && no_store && super::HOST_TARGET == TARGET && !exe.try_exists()?;
        check(exe != Path::new(&format!("{}.receipt.json", path_str(path)?)), "receipt path conflicts with executable")?;
        let mut file = destination(path)?;
        let supported = required(&request).and_then(|_| {
            check(matches!(subcommand, Some("build" | "b")), "only native forge build; cargo-zigbuild unsupported")?;
            check(enabled, "need fresh native strict --no-store build")?;
            no_pgo()?;
            check(std::env::var("FORGE_LTO").as_deref() == Ok("0") && std::env::var("FORGE_LAZY_LIBS").as_deref() == Ok("0"),
                "require FORGE_LTO=0 and FORGE_LAZY_LIBS=0")?;
            let digest = sha(&std::env::current_exe()?)?;
            check(request["pins"]["forge"] == digest, "Forge identity mismatch")?;
            Ok(digest)
        });
        let forge_sha256 = match supported {
            Ok(digest) => digest,
            Err(e) => {
                eprintln!("forge: build receipt unavailable: {e}");
                file.write_all(json!({"schema":SCHEMA,"status":"unavailable","reason":e.to_string()}).to_string().as_bytes())?;
                return Ok(None);
            }
        };
        let setting = |name: &str| cmd.get_envs().find(|(key, _)| *key == name).and_then(|(_, v)| v).map(PathBuf::from);
        let plugin = setting("__FORGE_BACKEND");
        let sysroot = setting("__FORGE_SYSROOT");
        let (Some(session), Some(plugin), Some(sysroot)) = (session, plugin, sysroot) else {
            return Err(invalid("missing private session, backend or sysroot"));
        };
        let driver = crate::front::elf_plugin_driver(&fs::read(&plugin)?).ok_or_else(|| invalid("no rustc driver identity"))?;
        let tools = json!({"rustc":rustc, "plugin":plugin, "driver":sysroot.join(format!("lib/lib{driver}.so")),
            "lld":sysroot.join("lib/rustlib").join(TARGET).join("bin/rust-lld")});
        validate::tools(&request["pins"], &tools, &forge_sha256)?;
        let request_sha256 = sha256::hex_of(&bytes);
        // Bind each independent witness to the trusted request (including its
        // one-use build ID), without giving children the request itself.
        let dir = session.with_file_name(&request_sha256);
        fs::create_dir(&dir)?;
        cmd.env("__FORGE_RECEIPT_DIR", &dir);
        Ok(Some(Self {
            dir, forge_sha256, tools, request, request_sha256, rustc_sha256: sha(rustc)?,
            plugin_sha256: sha(&plugin)?, sysroot_lib: sysroot.join("lib/rustlib").join(TARGET).join("lib").canonicalize()?,
            file,
        }))
    }

    pub(crate) fn finish(mut self, success: bool) {
        let result = check(success, "failed or retried build").and_then(|()| self.collect());
        let value = match result {
            Ok(value) => value,
            Err(e) => {
                eprintln!("forge: build receipt unavailable: {e}");
                json!({"schema": SCHEMA, "status": "unavailable", "reason": e.to_string()})
            }
        };
        if let Err(e) = self.file.write_all(value.to_string().as_bytes()).and_then(|()| self.file.sync_all()) {
            eprintln!("forge: cannot publish build receipt: {e}");
        }
    }

    fn collect(&self) -> io::Result<Value> {
        let pins = &self.request["pins"];
        check(pins["rustc"] == self.rustc_sha256 && pins["plugin"] == self.plugin_sha256
            && pins["forge"] == self.forge_sha256 && pins["system"].is_object(), "independent tool pins missing or wrong")?;
        let mut units = BTreeMap::new();
        let mut binary = None;
        for entry in fs::read_dir(&self.dir)? {
            let dir = entry?.path();
            let mut unit: Value = serde_json::from_slice(&fs::read(dir.join("unit.json"))?)?;
            let output = string(&unit["output"])?.to_owned();
            let spawn: Value = serde_json::from_slice(&fs::read(dir.join("spawn"))?)?;
            check(!dir.join("invalid").try_exists()? && unit["invocation"] == spawn, "invalid compilation record")?;
            let text = fs::read_to_string(dir.join("depinfo"))?;
            check(unit["depinfo_sha256"] == sha256::hex_of(text.as_bytes()), "changed dep-info")?;
            // Only file rules leave the session. Preserve the position of the
            // one permitted compiler marker for exact digest replay.
            let mut rules = String::new();
            for line in text.split_inclusive('\n') {
                if line == BOOTSTRAP {
                    unit["bootstrap_at"] = json!(rules.len());
                } else {
                    check(!line.trim_start().starts_with('#'), "unsupported dep-info directive")?;
                    rules.push_str(line);
                }
            }
            unit["depinfo"] = json!(rules);
            if unit["kind"] != "proc-macro" {
                unit["witness"] = json!(fs::read_to_string(dir.join("backend"))?);
            }
            if unit["kind"] == "bin" {
                check(binary.replace((dir, output.clone())).is_none(), "multiple executables")?;
            }
            check(units.insert(output, unit).is_none(), "duplicate output")?;
        }
        let (dir, output) = binary.ok_or_else(|| invalid("no fresh executable (cache hit or unsupported build; need strict --no-store, explicit native --target and direct LLD)"))?;
        let executable = Path::new(string(&self.request["executable"])?);
        let elf = fs::read(direct_path(executable)?)?;
        let digest = sha256::hex_of(&elf);
        check(units[&output]["sha256"] == digest, "final executable changed (including external strip)")?;
        let map = fs::read_to_string(dir.join("link.map"))?;
        let linked = observe::linked(&dir, &digest, pins, &map)?;
        let needed = crate::front::elf_needed(&elf).ok_or_else(|| invalid("missing ELF dynamic table"))?;
        let files = contributions::collect(File::open(dir.join("repro.tar"))?, &units[&output], &units, pins, &self.sysroot_lib, &needed)?;
        // Preserve only LLD's input rows, not symbol listings or command lines.
        let map_rows = map.lines().filter(|s| s.contains(":(")).collect::<Vec<_>>().join("\n");
        validate::assemble(&self.request, &self.request_sha256, &elf, validate::Observations {
            paths: &self.tools,
            records: &units,
            files: &files,
            linked: &linked,
            map: &map_rows,
            sysroot: &self.sysroot_lib,
        })
    }
}

fn embedded(request: &Value, units: &BTreeMap<String,Value>, files: &BTreeMap<String,Value>, rows: &[link::Row], elf: &[u8]) -> io::Result<Vec<Value>> {
        let mut ranges = Vec::new();
        let mut embedded = Vec::new();
        for input in required(request)? {
            let path = string(&input["path"])?;
            let mut owners = units.iter().filter(|(name, u)| u["kind"] == "rlib" && u["crate"] == input["crate"]
                && u["invocation"]["source"] == input["source"] && files.get(*name).is_some_and(|f| f["origin"] == "forge-rlib")
                && u["inputs"][path] == input["sha256"]);
            let (archive, owner) = owners.next().ok_or_else(|| invalid("required input not tracked by linked producer"))?;
            check(owners.next().is_none(), "ambiguous input producer")?;
            let bytes = fs::read(path)?;
            check(input["sha256"] == sha256::hex_of(&bytes), "embedded input changed")?;
            let mut proof = link::embedded(elf, rows, archive, string(&input["section"])?, &bytes)?;
            check(files[archive]["members"][string(&proof["member"])?] == proof["member_sha256"], "member changed since link")?;
            let offset = proof["offset"].as_u64().ok_or_else(|| invalid("missing file offset"))?;
            let end = offset.checked_add(bytes.len() as u64).ok_or_else(|| invalid("file offset overflow"))?;
            check(ranges.iter().all(|&(a,b)| end <= a || offset >= b), "shared migration occurrence")?;
            ranges.push((offset,end));
            proof["input"] = input;
            proof["rlib"] = json!(archive);
            proof["rlib_sha256"] = owner["sha256"].clone();
            embedded.push(proof);
        }
        Ok(embedded)
}

pub(super) fn unit_dir() -> Option<PathBuf> {
    Some(PathBuf::from(std::env::var_os("__FORGE_RECEIPT_DIR")?).join(std::process::id().to_string()))
}

pub(super) struct Capture {
    dir: PathBuf,
    output: PathBuf,
    dep: PathBuf,
    rustc: PathBuf,
    plugin: Option<PathBuf>,
    unit: Value,
    started: std::time::SystemTime,
}

impl Capture {
    pub(super) fn start(ctx: &Ctx, inv: &Invocation, compiler: &[String], args: &[String], extra: &mut Vec<String>, uses_forge: bool, linker: Option<&str>) -> Option<Self> {
        let dir = unit_dir()?;
        let host_macro = inv.is_proc_macro() && inv.target.is_none();
        if inv.target.is_none() && !host_macro { return None }
        // Leave an incomplete directory on *any* unsupported target route,
        // including a failed compiler followed by a successful retry.
        let mut start = || -> io::Result<Self> {
            fs::create_dir(&dir)?;
            no_pgo()?;
            check(compiler.len() == 1 && !args.iter().any(|a| a.starts_with('@')) && !inv.is_test
                && inv.uncacheable.is_none() && inv.emit.contains(&"link"), "unsupported rustc invocation")?;
            let rustc = PathBuf::from(&compiler[0]);
            let stem = inv.output_stem();
            let (kind, filename) = match inv.crate_types.as_slice() {
                ["proc-macro"] if host_macro => ("proc-macro", format!("lib{stem}.so")),
                ["lib" | "rlib"] => ("rlib", format!("lib{stem}.rlib")),
                ["bin"] if linker == Some("forge:linux-rust-lld") => ("bin", stem.clone()),
                _ => return Err(invalid("unsupported output or linker")),
            };
            let output = inv.out_dir.join(filename);
            let dep = inv.out_dir.join(format!("{stem}.d"));
            check(!output.try_exists()? && !dep.try_exists()? && (kind != "rlib" || !output.with_extension("rmeta").try_exists()?), "preexisting output")?;
            let mut unit = json!({"crate": inv.crate_name, "kind": kind, "output": path_str(&output)?, "rustc_sha256": sha(&rustc)?});
            let mut plugin = None;
            if host_macro {
                // Never change backend or enable bootstrap just for observation.
                // Check Cargo's arguments before the wrapper's own bundled LLD flags.
                check(!uses_forge && !inv.has_explicit_codegen_backend() && linker == Some("forge:linux-rust-lld")
                    && !super::codegen_options(inv.hashed.iter().copied()).any(|(k,_)| matches!(k.as_ref(), "link-arg" | "link-args")),
                    "unsupported host macro backend or linker")?;
                if !observe::binary_depinfo(inv) {
                    check(ctx.rustc_nightly && !super::rustc_bootstrap_disabled(), "host binary dep-info unavailable")?;
                    extra.push("-Zbinary-dep-depinfo".into());
                }
            } else {
                check(inv.target == Some(TARGET) && uses_forge && refuses_llvm(ctx, inv) && inv.target_code(ctx)
                    && !inv.has_explicit_codegen_backend() && !inv.hashed.iter().any(|(k, _)| *k == "--sysroot"), "not a strict target compilation")?;
                let backend = ctx.backend.as_deref().ok_or_else(|| invalid("missing backend"))?;
                let bytes = fs::read(backend)?;
                check(ctx.backend_id == format!("forge:blake3-{}", hash::hex_of(&bytes)), "stale plugin id")?;
                plugin = Some(PathBuf::from(backend));
                unit["plugin_sha256"] = json!(sha256::hex_of(&bytes));
                unit["strict"] = json!(true);
                unit["target"] = json!(TARGET);
                extra.push("-Zbinary-dep-depinfo".into());
                if kind == "bin" {
                    check(!super::has_explicit_linker_features(&inv.hashed), "custom linker features")?;
                    observe::configure(&dir, extra)?;
                    // Disable rustc's own earlier -B, not our explicit GCC -fuse-ld=lld.
                    extra.push("-Clinker-features=-lld".into());
                }
            }
            // The actual spawn is recorded in run_rustc, independently of this selection.
            Ok(Self { dir: dir.clone(), output, dep, rustc, plugin, unit, started: std::time::SystemTime::now() })
        };
        match start() {
            Ok(capture) => Some(capture),
            Err(e) => { eprintln!("forge: {} receipt unavailable: {e}", inv.crate_name); None }
        }
    }

    pub(super) fn finish(mut self, inv: &Invocation, stderr: &[u8]) {
        if let Err(e) = self.record(inv, stderr) {
            eprintln!("forge: {} receipt unavailable: {e}", inv.crate_name);
        }
    }

    fn record(&mut self, inv: &Invocation, stderr: &[u8]) -> io::Result<()> {
        self.unit["invocation"] = serde_json::from_slice(&fs::read(self.dir.join("spawn"))?)?;
        let reported: HashSet<_> = String::from_utf8_lossy(stderr).lines().filter_map(reported_artifact).collect();
        check(reported.contains(&self.output) && self.unit["rustc_sha256"] == sha(&self.rustc)?, "missing rustc output or compiler changed")?;
        let bytes = fs::read(&self.output)?;
        let mut products = BTreeMap::new();
        let digest = sha256::hex_of(&bytes);
        products.insert(self.output.clone(), digest.clone());
        let text = fs::read_to_string(&self.dep)?;
        if let Some(plugin) = &self.plugin {
            check(self.unit["plugin_sha256"] == sha(plugin)?, "backend changed")?;
            let witness = fs::read_to_string(self.dir.join("backend"))?;
            let (links, policy) = backend(&witness, &self.unit["invocation"], &self.output, &bytes, inv.is_link(), &hash::hex_of(text.as_bytes()))?;
            self.unit["backend"] = json!("forge-direct-v3");
            self.unit["link_inputs"] = links;
            self.unit["policy"] = policy;
            if !inv.is_link() && inv.emit.contains(&"metadata") {
                let metadata = self.output.with_extension("rmeta");
                check(reported.contains(&metadata), "missing rustc metadata")?;
                products.insert(metadata.clone(), sha(&metadata)?);
            }
        }
        let cwd = std::env::current_dir()?;
        self.unit["cwd"] = json!(path_str(&cwd)?);
        let files = input_paths(&text, &self.output, &cwd)?;
        File::create_new(self.dir.join("depinfo"))?.write_all(text.as_bytes())?;
        let mut inputs = BTreeMap::new();
        for file in files {
            let path = Path::new(&file);
            let digest = sha(path)?;
            // Pipelined Rust dependencies have separate producer hashes.
            if !matches!(path.extension().and_then(|s| s.to_str()), Some("rlib" | "rmeta" | "so")) {
                check(crate::store::settled(&fs::metadata(path)?, self.started), "compiler input not settled before rustc")?;
            }
            inputs.insert(file, digest);
        }
        check(inputs.contains_key(string(&self.unit["invocation"]["source"])?), "incomplete compiler dep-info")?;
        self.unit["inputs"] = json!(inputs);
        self.unit["depinfo_sha256"] = json!(sha256::hex_of(text.as_bytes()));
        self.unit["sha256"] = json!(digest);
        self.unit["products"] = json!(products);
        File::create_new(self.dir.join("unit.json"))?.write_all(self.unit.to_string().as_bytes())
    }
}

const BOOTSTRAP: &str = "# env-dep:RUSTC_BOOTSTRAP=1\n";

// Don't accept a stale or orphaned empty rule as evidence of inclusion.
// Require the same paths on the rule for this exact output. Ambiguous make
// escaping is unsupported, not a reason to guess at a filename.
fn dependencies<'a>(text: &'a str, output: &Path) -> io::Result<Vec<&'a str>> {
    let prefix = format!("{}: ", path_str(output)?);
    let mut rules = text.lines().filter_map(|line| line.strip_prefix(&prefix));
    let rule = rules.next().ok_or_else(|| invalid("missing output dependency rule"))?;
    check(rules.next().is_none() && !rule.contains(['\\', '\t', '#']) && text.ends_with('\n'), "ambiguous dep-info")?;
    let names: Vec<_> = rule.split_ascii_whitespace().collect();
    // Do not decode, retain or report arbitrary env! / option_env! values.
    // Stable rustc itself tracks the wrapper's fixed bootstrap mode.
    let mut env = text.split_inclusive('\n').filter(|line| line.trim_start().starts_with('#'));
    check(matches!(env.next(), None | Some(BOOTSTRAP)) && env.next().is_none(),
        "unsupported compiler environment dependency")?;
    let (files, _) = parse_depinfo(text);
    let set: HashSet<_> = names.iter().copied().collect();
    let phony: HashSet<&str> = files.iter().map(|file| file.as_ref()).collect();
    check(!set.is_empty() && set == phony && set.len() == names.len() && phony.len() == files.len(), "inconsistent dep-info rules")?;
    Ok(names)
}

fn input_paths(text: &str, output: &Path, cwd: &Path) -> io::Result<HashSet<String>> {
    dependencies(text, output)?.into_iter().map(|file| {
        let path = direct_path(&cwd.join(file))?;
        Ok(path_str(&path)?.to_owned())
    }).collect()
}

fn backend(witness: &str, spawn: &Value, output: &Path, bytes: &[u8], binary: bool, depinfo: &str) -> io::Result<(Value, Value)> {
    let mut lines = witness.lines();
    let name = string(&spawn["crate"])?;
    check(witness.ends_with('\n') && lines.next() == Some(format!("forge-direct-v3\t{name}").as_str()), "wrong backend witness")?;
    let request = format!("request\t{}", digest(&spawn["request_sha256"])?);
    check(lines.next() == Some(request.as_str()), "backend observed another build")?;
    let deps = format!("depinfo\t{depinfo}");
    check(lines.next() == Some(deps.as_str()), "backend dep-info mismatch")?;
    let argv = lines.next().and_then(|s| s.strip_prefix("argv\t")).ok_or_else(|| invalid("missing backend argv"))?;
    check(argv == string(&spawn["argv_blake3"])?, "wrapper/backend argv mismatch")?;
    let local = match lines.next() {
        Some("strict-native-no-pgo\tlocal") => true,
        Some("strict-native-no-pgo\tnone") => false,
        _ => return Err(invalid("missing effective native policy")),
    };
    check(lines.next() == Some("no-external-assembler"), "unverified external assembly inputs")?;
    let policy = json!({"fallback":false,"incremental":false,"deferred":false,"whole_program":false,"local_lto":local,"pgo":false,"external_assembler":false,
        "argv_blake3":argv, "witness_sha256":sha256::hex_of(witness.as_bytes())});
    let last = format!("output\t{}\t{}", hash::hex_of(bytes), path_str(output)?);
    check(lines.next_back() == Some(last.as_str()), "backend output mismatch")?;
    let mut links = BTreeMap::new();
    let mut object = false;
    for line in lines {
        let mut fields = line.split('\t');
        let (Some(kind), Some(digest), Some(path), None) = (fields.next(), fields.next(), fields.next(), fields.next()) else { return Err(invalid("bad backend witness")) };
        check((matches!(kind,"object" | "allocator") || (binary && kind == "static" && path.ends_with(".rlib")))
            && Path::new(path).is_absolute() && blake3::Hash::from_hex(digest).is_ok()
            && links.insert(path.to_owned(), json!({"role":kind,"blake3":digest})).is_none(), "ambiguous backend link input")?;
        object |= kind == "object";
    }
    check(object, "missing producer objects")?;
    Ok((json!(links), policy))
}
