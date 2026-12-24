//! `forge dist` (multi-target release archives + `SHA256SUMS`) and `forge cross` (target-aliased cargo).

use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use serde_json::{Value, json};

use crate::front::{self, Toolchain};
use crate::private_tmp::{self, PrivateDir};
use crate::sha256;
use crate::store::human;
use crate::wrapper::{self, FORGE_TARGETS, HOST_TARGET};

const HELP: &str = "\
forge dist: build a package for several targets and pack the release archives

usage:
  forge dist [--targets <LIST>] [--bin <NAME>]... [--package <PKG>] [--out-dir <DIR>]
             [--profile <PROF>] [--version <VER>] [--format auto|tar.gz|zip|none]
             [--no-strip] [--checksums] [--dry-run] [--json] [-- <cargo args>]
  forge cross <TARGET> [build|check|test|run|...] [cargo args]

options:
  --targets <LIST>     targets, separated by commas: triples or the names below (also --target;
                       default: `targets` of [package.metadata.forge.dist], else the host)
  --bin <NAME>         pack this binary only (default: every binary of the package)
  -p, --package <PKG>  the workspace member to pack
  --manifest-path <PATH>  the package's Cargo.toml
  -o, --out-dir <DIR>  where the archives go (default: dist)
  --profile <PROF>     the profile to build (default: release)
  --version <VER>      the version in the archive names (default: the package's)
  --format <FMT>       auto: .zip for Windows, the bare .wasm for WebAssembly, else .tar.gz;
                       none: the bare binaries
  --no-strip           keep the symbols and debug info of the binaries
  --checksums          also write <artifact>.sha256 next to each artifact
                       (SHA256SUMS is always written; a .sha256 that is there
                       follows its artifact when it is replaced)
  -n, --dry-run        print the plan and compile nothing
  --json               print the plan or the result as JSON on stdout
  -- <cargo args>      for every `forge build`: --features, --locked, --llvm, ...
                       (not --target: --targets names what is built)

A value is never an option: `--out-dir --dry-run` is refused. `--flag=<value>`
passes a value that starts with `-`.

targets:
  macos-arm64, macos-x64, linux-x64 / linux-x64-musl (musl), linux-arm64 / linux-arm64-musl (musl),
  linux-x64-gnu, linux-arm64-gnu,
  windows / windows-x64 / windows-msvc (msvc), windows-gnu,
  wasm / wasm32 (wasm32-unknown-unknown), wasi / wasip1 (wasm32-wasip1),
  wasip2 (wasm32-wasip2, a component),
  macos / linux / linux-musl / linux-gnu (the host's architecture), host,
  all-desktop (macos-arm64, macos-x64, linux-x64, linux-arm64, windows-x64)

[package.metadata.forge.dist] (or [workspace.metadata.forge.dist]) in Cargo.toml:
  targets = [\"all-desktop\", \"wasi\"]   format = \"auto\"   out-dir = \"dist\"
  include = [\"CHANGELOG.md\"]          strip = true
  (include: files inside the package, each under its own name in the archives)
";

/// Default archive mtime when `SOURCE_DATE_EPOCH` is unset (2006-07-24, cargo's `.crate` date).
const DEFAULT_MTIME: u64 = 1_153_704_088;

const MACOS_ARM64: &str = "aarch64-apple-darwin";
const MACOS_X64: &str = "x86_64-apple-darwin";
const LINUX_ARM64_MUSL: &str = "aarch64-unknown-linux-musl";
const LINUX_X64_MUSL: &str = "x86_64-unknown-linux-musl";
const LINUX_ARM64_GNU: &str = "aarch64-unknown-linux-gnu";
const LINUX_X64_GNU: &str = "x86_64-unknown-linux-gnu";
const WASM: &str = "wasm32-unknown-unknown";
const WASI: &str = "wasm32-wasip1";
const WASIP2: &str = "wasm32-wasip2";

const ALIASES: &[(&str, &[&str])] = &[
    ("macos-arm64", &[MACOS_ARM64]),
    ("macos-x64", &[MACOS_X64]),
    ("linux-arm64", &[LINUX_ARM64_MUSL]),
    ("linux-arm64-musl", &[LINUX_ARM64_MUSL]),
    ("linux-x64", &[LINUX_X64_MUSL]),
    ("linux-x64-musl", &[LINUX_X64_MUSL]),
    ("linux-arm64-gnu", &[LINUX_ARM64_GNU]),
    ("linux-x64-gnu", &[LINUX_X64_GNU]),
    ("windows", &[wrapper::WINDOWS_MSVC]),
    ("windows-x64", &[wrapper::WINDOWS_MSVC]),
    ("windows-msvc", &[wrapper::WINDOWS_MSVC]),
    ("windows-gnu", &[wrapper::WINDOWS_GNU]),
    ("wasm", &[WASM]),
    ("wasm32", &[WASM]),
    ("wasi", &[WASI]),
    ("wasip1", &[WASI]),
    ("wasip2", &[WASIP2]),
    ("all-desktop", &[MACOS_ARM64, MACOS_X64, LINUX_X64_MUSL, LINUX_ARM64_MUSL, wrapper::WINDOWS_MSVC]),
];

const HOST_ARCH_ALIASES: &[(&str, &str)] = &[
    ("macos", "apple-darwin"),
    ("linux", "unknown-linux-musl"),
    ("linux-musl", "unknown-linux-musl"),
    ("linux-gnu", "unknown-linux-gnu"),
];

struct Resolver<'a> {
    host: &'a dyn Fn() -> String,
    known: &'a dyn Fn(&str) -> bool,
}

fn resolve_spec(spec: &str, resolver: &Resolver) -> Result<Vec<String>, String> {
    let name = spec.trim();
    let lower = name.to_ascii_lowercase();
    if let Some((_, triples)) = ALIASES.iter().find(|(alias, _)| *alias == lower) {
        return Ok(triples.iter().map(|t| t.to_string()).collect());
    }
    if lower == "host" {
        return Ok(vec![(resolver.host)()]);
    }
    if let Some((_, os)) = HOST_ARCH_ALIASES.iter().find(|(alias, _)| *alias == lower) {
        let host = (resolver.host)();
        let arch = host.split('-').next().filter(|a| !a.is_empty()).unwrap_or("x86_64");
        return Ok(vec![format!("{arch}-{os}")]);
    }
    if !name.is_empty() && (resolver.known)(name) {
        return Ok(vec![name.to_string()]);
    }
    let names: Vec<&str> = ALIASES.iter().map(|a| a.0).chain(HOST_ARCH_ALIASES.iter().map(|a| a.0)).chain(["host"]).collect();
    Err(format!("unknown target `{name}`: expected a Rust target triple or one of {}", names.join(", ")))
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Target {
    triple: String,
    label: String,
    requested: String,
}

/// Artifact filename label: the triple, or the stem of a `.json` target spec path.
fn target_label(triple: &str) -> String {
    if !triple.ends_with(".json") {
        return triple.to_string();
    }
    Path::new(triple).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
}

/// Effective target triple for archive format and binary suffix (reads `llvm-target` or `arch`/`os` from `.json` specs).
fn target_kind(triple: &str, label: &str) -> String {
    if !triple.ends_with(".json") {
        return triple.to_string();
    }
    fs::read_to_string(triple)
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .and_then(|spec| {
            spec.get("llvm-target").and_then(Value::as_str).map(str::to_string).or_else(|| {
                Some(format!("{}-unknown-{}", spec.get("arch")?.as_str()?, spec.get("os")?.as_str()?))
            })
        })
        .unwrap_or_else(|| label.to_string())
}

fn resolve_targets(specs: &[String], resolver: &Resolver) -> Result<Vec<Target>, String> {
    let mut targets: Vec<Target> = Vec::new();
    for spec in specs {
        // Keep comma-containing target spec paths intact rather than splitting them as a list.
        let whole = spec.trim();
        let one = whole.contains(',') && (whole.contains('/') || whole.ends_with(".json")) && resolve_spec(whole, resolver).is_ok();
        let names: Vec<&str> = if one { vec![whole] } else { spec.split(',').map(str::trim).filter(|s| !s.is_empty()).collect() };
        for name in names {
            for triple in resolve_spec(name, resolver)? {
                if !targets.iter().any(|t| t.triple == triple) {
                    targets.push(Target { label: target_label(&triple), triple, requested: name.to_string() });
                }
            }
        }
    }
    if targets.is_empty() {
        return Err("no target: --targets needs a list like macos-arm64,linux-x64".into());
    }
    Ok(targets)
}

fn is_windows(triple: &str) -> bool {
    triple.contains("-windows")
}

fn is_wasm(triple: &str) -> bool {
    triple.starts_with("wasm32") || triple.starts_with("wasm64")
}

fn exe_suffix(triple: &str) -> &'static str {
    if is_windows(triple) {
        ".exe"
    } else if is_wasm(triple) {
        ".wasm"
    } else if triple.ends_with("-uefi") {
        ".efi"
    } else {
        ""
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Format {
    Auto,
    TarGz,
    Zip,
    Raw,
}

impl Format {
    fn parse(name: &str) -> Result<Format, String> {
        match name {
            "auto" => Ok(Format::Auto),
            "tar.gz" | "tgz" => Ok(Format::TarGz),
            "zip" => Ok(Format::Zip),
            "none" | "raw" => Ok(Format::Raw),
            _ => Err(format!("unknown format `{name}`: expected auto, tar.gz, zip or none")),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Format::Auto => "auto",
            Format::TarGz => "tar.gz",
            Format::Zip => "zip",
            Format::Raw => "none",
        }
    }

    fn for_target(self, triple: &str) -> Format {
        match self {
            Format::Auto if is_windows(triple) => Format::Zip,
            Format::Auto if is_wasm(triple) => Format::Raw,
            Format::Auto => Format::TarGz,
            format => format,
        }
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Opts {
    toolchain: Option<String>,
    targets: Vec<String>,
    bins: Vec<String>,
    package: Option<String>,
    manifest_path: Option<PathBuf>,
    out_dir: Option<PathBuf>,
    profile: Option<String>,
    version: Option<String>,
    format: Option<Format>,
    no_strip: bool,
    checksums: bool,
    dry_run: bool,
    json: bool,
    help: bool,
    extra: Vec<String>,
}

fn parse_opts(args: &[String]) -> Result<Opts, String> {
    let mut opts = Opts::default();
    let mut args = args;
    if let Some(tc) = args.first().and_then(|a| a.strip_prefix('+')) {
        opts.toolchain = Some(tc.to_string());
        args = &args[1..];
    }
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        i += 1;
        if arg == "--" {
            opts.extra = args[i..].to_vec();
            break;
        }
        let (flag, inline) = arg.split_once('=').filter(|(f, _)| f.starts_with("--")).map_or((arg, None), |(f, v)| (f, Some(v)));
        let mut val = || -> Result<String, String> {
            let v = if let Some(v) = inline {
                v.to_string()
            } else {
                // Refuse an option token as a value (`--flag=<value>` passes values starting with `-`).
                match args.get(i) {
                    Some(next) if !next.starts_with('-') => {
                        i += 1;
                        next.clone()
                    }
                    Some(next) => return Err(format!("missing value for {flag}: `{next}` is an option")),
                    None => return Err(format!("missing value for {flag}")),
                }
            };
            if v.is_empty() { Err(format!("empty value for {flag}")) } else { Ok(v) }
        };
        match flag {
            "--targets" | "--target" => opts.targets.push(val()?),
            "--bin" => opts.bins.push(val()?),
            "--package" | "-p" => opts.package = Some(val()?),
            "--manifest-path" => opts.manifest_path = Some(val()?.into()),
            "--out-dir" | "-o" => opts.out_dir = Some(val()?.into()),
            "--profile" => opts.profile = Some(val()?),
            "--version" => opts.version = Some(val()?),
            "--format" => opts.format = Some(Format::parse(&val()?)?),
            _ => {
                if inline.is_some() {
                    return Err(format!("{flag} takes no value"));
                }
                match flag {
                    "--release" | "-r" => opts.profile = Some("release".into()),
                    "--no-strip" => opts.no_strip = true,
                    "--checksums" => opts.checksums = true,
                    "--dry-run" | "-n" => opts.dry_run = true,
                    "--json" => opts.json = true,
                    "--help" | "-h" => opts.help = true,
                    _ => return Err(format!("unknown option `{arg}` (cargo's own options go after `--`)")),
                }
            }
        }
    }
    Ok(opts)
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Config {
    targets: Vec<String>,
    format: Option<Format>,
    out_dir: Option<String>,
    include: Vec<String>,
    strip: Option<bool>,
}

fn parse_config(metadata: &Value) -> Result<Option<Config>, String> {
    let Some(table) = metadata.pointer("/forge/dist") else { return Ok(None) };
    let table = table.as_object().ok_or("metadata.forge.dist is not a table")?;
    // Only `targets` splits a single string on commas; `include` paths may contain commas.
    let strings = |key: &str, value: &Value, comma_list: bool| -> Result<Vec<String>, String> {
        let wrong = || format!("metadata.forge.dist: `{key}` is not a list of strings");
        match value {
            Value::String(list) if comma_list => Ok(list.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()),
            Value::String(one) => Ok(if one.is_empty() { Vec::new() } else { vec![one.clone()] }),
            Value::Array(items) => items.iter().map(|item| item.as_str().map(str::to_string).ok_or_else(wrong)).collect(),
            _ => Err(wrong()),
        }
    };
    let mut config = Config::default();
    for (key, value) in table {
        match key.as_str() {
            "targets" => config.targets = strings(key, value, true)?,
            "include" => config.include = strings(key, value, false)?,
            "format" => config.format = Some(Format::parse(value.as_str().ok_or("metadata.forge.dist: `format` is not a string")?)?),
            "out-dir" => config.out_dir = Some(value.as_str().ok_or("metadata.forge.dist: `out-dir` is not a string")?.to_string()),
            "strip" => config.strip = Some(value.as_bool().ok_or("metadata.forge.dist: `strip` is not true or false")?),
            _ => return Err(format!("metadata.forge.dist: unknown key `{key}` (expected targets, format, out-dir, include or strip)")),
        }
    }
    Ok(Some(config))
}

#[derive(Debug, Default)]
struct Project {
    name: String,
    version: String,
    manifest: PathBuf,
    build_package: Option<String>,
    dir: PathBuf,
    workspace_root: PathBuf,
    bins: Vec<String>,
    gated_bins: BTreeSet<String>,
    cdylibs: Vec<String>,
    named_docs: Vec<Doc>,
    config: Config,
}

fn same_file(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    }
}

fn strs<'a>(value: &'a Value, key: &str) -> impl Iterator<Item = &'a str> {
    value.get(key).and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str)
}

fn bins_of(package: &Value) -> Vec<String> {
    package
        .get("targets")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|t| strs(t, "kind").any(|k| k == "bin"))
        .filter_map(|t| t.get("name")?.as_str().map(str::to_string))
        .collect()
}

fn select_package<'a>(metadata: &'a Value, manifest: Option<&Path>, package: Option<&str>) -> Result<&'a Value, String> {
    fn pkg_name(p: &Value) -> &str {
        p.get("name").and_then(Value::as_str).unwrap_or("")
    }
    let packages = metadata.get("packages").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]);
    if let Some(wanted) = package {
        return packages.iter().find(|p| pkg_name(p) == wanted).ok_or_else(|| {
            let names: Vec<&str> = packages.iter().map(pkg_name).collect();
            format!("no package `{wanted}` in this workspace (members: {})", names.join(", "))
        });
    }
    if let Some(m) = manifest
        && let Some(pkg) = packages.iter().find(|p| p.get("manifest_path").and_then(Value::as_str).is_some_and(|mp| same_file(Path::new(mp), m)))
    {
        return Ok(pkg);
    }
    let default: Vec<&str> = strs(metadata, "workspace_default_members").collect();
    let with_bins: Vec<&Value> = packages
        .iter()
        .filter(|p| (default.is_empty() || p.get("id").and_then(Value::as_str).is_some_and(|id| default.contains(&id))) && !bins_of(p).is_empty())
        .collect();
    match with_bins.as_slice() {
        [pkg] => Ok(*pkg),
        [] => Err("no package with a binary target here".into()),
        several => {
            let names: Vec<&str> = several.iter().map(|&p| pkg_name(p)).collect();
            Err(format!("several packages have binaries ({}): name one with --package", names.join(", ")))
        }
    }
}

impl Project {
    fn read(metadata: &Value, package: &Value) -> Result<Project, String> {
        let text = |key: &str| package.get(key).and_then(Value::as_str).map(str::to_string).ok_or_else(|| format!("cargo metadata: a package without `{key}`"));
        let manifest = PathBuf::from(text("manifest_path")?);
        let dir = manifest.parent().unwrap_or(Path::new("")).to_path_buf();
        let targets = package.get("targets").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]);
        let cdylibs = targets.iter().filter(|t| strs(t, "kind").any(|k| k == "cdylib")).filter_map(|t| t.get("name")?.as_str()).map(|n| n.replace('-', "_")).collect();
        let gated_bins: BTreeSet<String> = targets
            .iter()
            .filter(|t| strs(t, "kind").any(|k| k == "bin") && t.get("required-features").and_then(Value::as_array).is_some_and(|rf| !rf.is_empty()))
            .filter_map(|t| t.get("name")?.as_str().map(str::to_string))
            .collect();
        let config = match parse_config(package.get("metadata").unwrap_or(&Value::Null))? {
            Some(c) => c,
            None => parse_config(metadata.get("metadata").unwrap_or(&Value::Null))?.unwrap_or_default(),
        };
        let workspace_root = metadata.get("workspace_root").and_then(Value::as_str).map_or_else(|| dir.clone(), PathBuf::from);
        let mut named_docs = Vec::new();
        for key in ["readme", "license_file"] {
            if let Some(path) = package.get(key).and_then(Value::as_str) {
                add_doc(&mut named_docs, named_doc(&dir, &workspace_root, key, path)?, &format!("the manifest's `{key}`"), true)?;
            }
        }
        let id = text("id")?;
        let only_default = strs(metadata, "workspace_default_members").eq([id.as_str()]);
        let build_package = (dir == workspace_root && !only_default).then_some(id);
        Ok(Project {
            name: text("name")?, version: text("version")?, workspace_root, build_package,
            bins: bins_of(package), gated_bins, cdylibs, named_docs, manifest, dir, config,
        })
    }
}

/// Inserts `doc` case-insensitively; replaces an existing entry only when `replace` is true.
fn add_doc(docs: &mut Vec<Doc>, doc: Doc, what: &str, replace: bool) -> Result<(), String> {
    match docs.iter().position(|d| d.name.eq_ignore_ascii_case(&doc.name)) {
        Some(at) if same_file(&docs[at].path, &doc.path) => Ok(()),
        Some(at) if replace => {
            docs[at] = doc;
            Ok(())
        }
        Some(at) => Err(format!("{what}: the archives already have a file named `{}`", docs[at].name)),
        None => {
            docs.push(doc);
            Ok(())
        }
    }
}

fn find_docs(dir: &Path, workspace_root: &Path) -> Vec<Doc> {
    const GROUPS: &[&[&str]] = &[&["readme"], &["license", "licence", "copying"]];
    let files = |dir: &Path, prefixes: &[&str]| -> Vec<PathBuf> {
        let mut found: Vec<PathBuf> = fs::read_dir(dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| {
                let name = e.file_name().to_string_lossy().to_ascii_lowercase();
                prefixes.iter().any(|p| name.starts_with(p)) && e.path().is_file()
            })
            .map(|e| e.path())
            .collect();
        found.sort();
        found
    };
    let mut docs = Vec::new();
    for group in GROUPS {
        let mut found = files(dir, group);
        if found.is_empty() && !same_file(dir, workspace_root) {
            found = files(workspace_root, group);
        }
        docs.extend(found.into_iter().map(|path| Doc { name: file_name(&path), path }));
    }
    docs
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Doc {
    name: String,
    path: PathBuf,
}

/// Validates a single archive entry filename across Unix, macOS, and Windows (incl. reserved device names).
fn entry_name(name: &str) -> Result<(), String> {
    const DEVICES: [&str; 28] = [
        "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6",
        "LPT7", "LPT8", "LPT9", "COM¹", "COM²", "COM³", "LPT¹", "LPT²", "LPT³",
    ];
    let stem = name.split('.').next().unwrap_or_default().trim_end_matches([' ', '.']);
    let wrong = name.is_empty()
        || matches!(name, "." | "..")
        || name.contains(['/', '\\'])
        || name.chars().any(char::is_control)
        || name.contains(['<', '>', ':', '"', '|', '?', '*'])
        || name.ends_with(['.', ' '])
        || DEVICES.iter().any(|d| d.eq_ignore_ascii_case(stem));
    if wrong { Err(format!("`{}` cannot be the name of a file in an archive", name.escape_debug())) } else { Ok(()) }
}

/// Validates a component used inside an artifact filename so it cannot escape the output directory.
fn name_component(what: &str, value: &str) -> Result<(), String> {
    let wrong = value.is_empty() || value.contains("..") || value.contains(['/', '\\']) || value.chars().any(|c| c.is_whitespace() || c.is_control());
    if wrong { Err(format!("`{}` cannot be the {what} in a file name", value.escape_debug())) } else { Ok(()) }
}

/// Resolves a relative doc path and verifies it canonicalizes to a regular file inside `root`.
fn checked_doc(dir: &Path, root: &Path, rel: &str, allow_up: bool, scope: &str, label: &str) -> Result<Doc, String> {
    let refused = |why: String| format!("{label}: {why}");
    let drive = rel.as_bytes().get(1) == Some(&b':') && rel.as_bytes()[0].is_ascii_alphabetic();
    if rel.is_empty() || drive || rel.starts_with(['/', '\\']) || Path::new(rel).is_absolute() {
        return Err(refused("not a path from the package's directory".into()));
    }
    if !allow_up && rel.split(['/', '\\']).any(|part| part == "..") {
        return Err(refused(format!("`..` leaves the {scope}'s directory")));
    }
    let path = dir.join(rel);
    let real = path.canonicalize().ok().filter(|p| p.is_file()).ok_or_else(|| refused(format!("no such file in {}", dir.display())))?;
    if !real.starts_with(root) {
        return Err(refused(format!("a symbolic link leads out of the {scope}, to {}", real.display())));
    }
    let name = file_name(&path);
    entry_name(&name).map_err(|why| refused(why))?;
    Ok(Doc { name, path: real })
}

/// Resolves a manifest `readme`/`license_file` (may use `../` for workspace inheritance, confined to `workspace_root`).
fn named_doc(dir: &Path, workspace_root: &Path, key: &str, path: &str) -> Result<Doc, String> {
    let root = workspace_root.canonicalize().unwrap_or_else(|_| workspace_root.to_path_buf());
    checked_doc(dir, &root, path, true, "workspace", &format!("the manifest's `{key}` = `{path}`"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Bin,
    Cdylib,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Product {
    name: String,
    kind: Kind,
    optional: bool,
}

#[derive(Debug)]
struct TargetPlan {
    triple: String,
    label: String,
    requested: String,
    format: Format,
    native: bool,
    std_missing: bool,
    build: Vec<String>,
    products: Vec<Product>,
    outputs: Vec<String>,
}

#[derive(Debug)]
struct Plan {
    name: String,
    version: String,
    profile: String,
    manifest: PathBuf,
    out_dir: PathBuf,
    bins: Vec<String>,
    docs: Vec<Doc>,
    strip: bool,
    sidecars: bool,
    mtime: u64,
    targets: Vec<TargetPlan>,
}

fn products(project: &Project, bins: &[String], target: &Target) -> Result<Vec<Product>, String> {
    let of = |names: &[String], kind: Kind, allow_optional: bool| -> Vec<Product> {
        let mut out: Vec<Product> = Vec::new();
        for name in names {
            if !out.iter().any(|p| p.name == *name) {
                out.push(Product { name: name.clone(), kind, optional: allow_optional && kind == Kind::Bin && project.gated_bins.contains(name) });
            }
        }
        out
    };
    if let Some(missing) = bins.iter().find(|b| !project.bins.contains(b)) {
        return Err(format!("package `{}` has no binary `{missing}` (binaries: {})", project.name, project.bins.join(", ")));
    }
    if !bins.is_empty() {
        return Ok(of(bins, Kind::Bin, false));
    }
    if !project.bins.is_empty() {
        return Ok(of(&project.bins, Kind::Bin, true));
    }
    if is_wasm(&target_kind(&target.triple, &target.label)) && !project.cdylibs.is_empty() {
        return Ok(of(&project.cdylibs, Kind::Cdylib, false));
    }
    Err(format!("package `{}` has no binary target to pack for {} (--package names another member of the workspace)", project.name, target.triple))
}

/// Validates `--` cargo args: rejects conflicting `--target` and drops redundant duplicates of the plan's targets.
fn forwarded(extra: &[String], targets: &[Target], resolver: &Resolver) -> Result<Vec<String>, String> {
    let (mut kept, mut args) = (Vec::new(), extra.iter());
    while let Some(arg) = args.next() {
        let value = if arg == "--target" {
            Some(args.next().filter(|v| !v.starts_with('-')).ok_or("missing value for --target after `--`")?.as_str())
        } else {
            arg.strip_prefix("--target=")
        };
        let Some(value) = value else {
            kept.push(arg.clone());
            continue;
        };
        let named = resolve_targets(&[value.to_string()], resolver).map_err(|why| format!("--target after `--`: {why}"))?;
        let same = named.len() == targets.len() && named.iter().all(|n| targets.iter().any(|t| t.triple == n.triple));
        if !same {
            let planned: Vec<&str> = targets.iter().map(|t| t.triple.as_str()).collect();
            return Err(format!("`--target {value}` after `--` conflicts with the targets to build ({}): name the targets with --targets", planned.join(", ")));
        }
    }
    Ok(kept)
}

fn file_name(path: &Path) -> String {
    path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

impl Plan {
    fn new(opts: &Opts, project: &Project, cwd: &Path, resolver: &Resolver, has_std: &dyn Fn(&str) -> bool) -> Result<Plan, String> {
        let config = &project.config;
        let host_spec;
        let specs: &[String] = if !opts.targets.is_empty() {
            &opts.targets
        } else if !config.targets.is_empty() {
            &config.targets
        } else {
            host_spec = [(resolver.host)()];
            &host_spec
        };
        let targets = resolve_targets(specs, resolver)?;
        let extra = forwarded(&opts.extra, &targets, resolver)?;
        let version = opts.version.clone().unwrap_or_else(|| project.version.clone());
        name_component("version", &version)?;
        name_component("package", &project.name)?;
        let profile = opts.profile.clone().unwrap_or_else(|| "release".into());
        let format = opts.format.or(config.format).unwrap_or(Format::Auto);
        let out_dir = match (&opts.out_dir, &config.out_dir) {
            (Some(dir), _) => cwd.join(dir),
            (None, Some(dir)) => project.dir.join(dir),
            (None, None) => cwd.join("dist"),
        };
        let mut docs = find_docs(&project.dir, &project.workspace_root);
        for doc in project.named_docs.clone() {
            add_doc(&mut docs, doc, "the manifest's readme or license file", true)?;
        }
        if !config.include.is_empty() {
            let root = project.dir.canonicalize().map_err(|e| format!("{}: {e}", project.dir.display()))?;
            for include in &config.include {
                let label = format!("metadata.forge.dist: include `{include}`");
                let doc = checked_doc(&project.dir, &root, include, false, "package", &label)?;
                add_doc(&mut docs, doc, &label, false)?;
            }
        }
        let mut plan = Plan {
            name: project.name.clone(), version, profile, manifest: project.manifest.clone(), out_dir,
            bins: Vec::new(), docs, strip: !opts.no_strip && config.strip.unwrap_or(true), sidecars: opts.checksums,
            mtime: std::env::var("SOURCE_DATE_EPOCH").ok().and_then(|v| v.parse().ok()).unwrap_or(DEFAULT_MTIME),
            targets: Vec::new(),
        };
        let mut written: BTreeMap<String, String> = BTreeMap::new();
        for target in targets {
            let kind = target_kind(&target.triple, &target.label);
            let packed = products(project, &opts.bins, &target)?;
            let Target { triple, label, requested } = target;
            name_component("target", &label)?;
            for Product { name, .. } in &packed {
                name_component("binary", name)?;
                if !plan.bins.contains(name) {
                    plan.bins.push(name.clone());
                }
            }
            let format = format.for_target(&kind);
            let stem = |name: &str| format!("{name}-{}-{label}", plan.version);
            let outputs: Vec<String> = match format {
                Format::Raw => packed.iter().map(|p| stem(&p.name) + exe_suffix(&kind)).collect(),
                format => vec![format!("{}.{}", stem(&plan.name), format.name())],
            };
            for output in &outputs {
                entry_name(output)?;
                if let Some(other) = written.insert(output.to_lowercase(), triple.clone()) {
                    return Err(format!("{other} and {triple} would both write `{output}`"));
                }
            }
            if format != Format::Raw {
                for product in &packed {
                    let file = format!("{}{}", product.name, exe_suffix(&kind));
                    if let Some(doc) = plan.docs.iter().find(|d| d.name.eq_ignore_ascii_case(&file)) {
                        return Err(format!("{}: `{}` is the name of a binary of the archive for {triple}: it cannot be packed next to it", doc.path.display(), doc.name));
                    }
                }
            }
            let mut build: Vec<String> = opts.toolchain.iter().map(|t| format!("+{t}")).chain([String::from("build")]).collect();
            if plan.profile == "release" {
                build.push("--release".into());
            } else {
                build.extend(["--profile".into(), plan.profile.clone()]);
            }
            build.extend(["--target".into(), triple.clone(), "--manifest-path".into(), plan.manifest.display().to_string()]);
            if let Some(id) = &project.build_package {
                build.extend(["--package".into(), id.clone()]);
            }
            build.extend(opts.bins.iter().flat_map(|b| ["--bin".to_string(), b.clone()]).chain([String::from("--message-format=json-render-diagnostics")]).chain(extra.iter().cloned()));
            plan.targets.push(TargetPlan {
                native: wrapper::supported_target(&triple), std_missing: !has_std(&triple),
                triple, label, requested, format, build, products: packed, outputs,
            });
        }
        Ok(plan)
    }

    fn checksums(&self) -> PathBuf {
        self.out_dir.join("SHA256SUMS")
    }

    fn json(&self) -> Value {
        let targets: Vec<Value> = self.targets.iter().map(|t| {
            let artifacts: Vec<Value> = t.outputs.iter().map(|n| json!({ "name": n, "path": self.out_dir.join(n).display().to_string() })).collect();
            let command: Vec<String> = std::iter::once("forge".to_string()).chain(t.build.iter().cloned()).collect();
            json!({ "target": t.triple, "requested": t.requested, "format": t.format.name(), "native": t.native, "build": command, "artifacts": artifacts })
        }).collect();
        json!({
            "dry_run": true, "package": self.name, "version": self.version, "profile": self.profile,
            "manifest_path": self.manifest.display().to_string(), "out_dir": self.out_dir.display().to_string(),
            "bins": self.bins, "docs": self.docs.iter().map(|d| d.name.as_str()).collect::<Vec<_>>(),
            "strip": self.strip, "checksums": self.checksums().display().to_string(), "targets": targets,
        })
    }

    fn text(&self) -> String {
        let docs: Vec<&str> = self.docs.iter().map(|d| d.name.as_str()).collect();
        let mut s = format!(
            "forge dist: plan for {} {} (profile {}); nothing is compiled\n  out dir:   {}\n  binaries:  {}\n  docs:      {}\n  strip:     {}\n  checksums: {}{}\n  targets:   {}\n",
            self.name, self.version, self.profile, self.out_dir.display(), self.bins.join(", "),
            if docs.is_empty() { "none".into() } else { docs.join(", ") },
            if self.strip { "yes" } else { "no" },
            self.checksums().display(), if self.sidecars { ", and one .sha256 per artifact" } else { "" }, self.targets.len(),
        );
        for (i, t) in self.targets.iter().enumerate() {
            let asked = if t.requested == t.triple { String::new() } else { format!(" ({})", t.requested) };
            s += &format!("\n  {}. {}{asked}: {}\n     build:   forge {}\n", i + 1, t.triple, if t.native { "Forge backend" } else { "LLVM" }, t.build.join(" "));
            for name in &t.outputs {
                s += &format!("     package: {} ({})\n", self.out_dir.join(name).display(), t.format.name());
            }
            if wrapper::is_experimental_windows(&t.triple) && !t.native {
                s += &format!("     note:    {}\n", wrapper::WINDOWS_OPT_IN);
            }
            if t.std_missing {
                s += &format!("     note:    the toolchain has no standard library for it: rustup target add {}\n", t.triple);
            }
        }
        s
    }
}

struct Entry {
    path: String,
    data: Vec<u8>,
    mode: u32,
    dir: bool,
}

const CRC_TABLE: [u32; 256] = {
    let (mut table, mut i) = ([0u32; 256], 0);
    while i < 256 {
        let (mut c, mut k) = (i as u32, 0);
        while k < 8 {
            c = if c & 1 != 0 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 };
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

fn crc32(data: &[u8]) -> u32 {
    !data.iter().fold(!0u32, |c, b| CRC_TABLE[((c ^ *b as u32) & 0xff) as usize] ^ (c >> 8))
}

fn deflate(data: &[u8]) -> Vec<u8> {
    miniz_oxide::deflate::compress_to_vec(data, 9)
}

fn split_tar_path(path: &str) -> Option<(&str, &str)> {
    if path.len() <= 100 {
        return Some(("", path));
    }
    path.match_indices('/').map(|(i, _)| (&path[..i], &path[i + 1..])).find(|(p, n)| p.len() <= 155 && !n.is_empty() && n.len() <= 100)
}

fn cut(text: &str, max: usize) -> &str {
    let mut end = text.len().min(max);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

fn pax_record(key: &str, value: &str) -> Vec<u8> {
    let body = format!(" {key}={value}\n");
    let mut len = body.len();
    loop {
        let total = body.len() + len.to_string().len();
        if total == len {
            return format!("{len}{body}").into_bytes();
        }
        len = total;
    }
}

/// Largest timestamp a ustar 11-octal-digit field holds (2242-03-16 12:56:31 UTC).
const USTAR_MAX_TIME: u64 = (1 << 33) - 1;

/// Reproducible ustar archive (no owner, fixed mtime), emitting PAX headers for long paths or timestamps > `USTAR_MAX_TIME`.
fn tar(entries: &[Entry], mtime: u64) -> Result<Vec<u8>, String> {
    fn octal(field: &mut [u8], value: u64) -> Option<()> {
        let width = field.len() - 1;
        let digits = format!("{value:0width$o}");
        (digits.len() == width).then(|| field[..width].copy_from_slice(digits.as_bytes()))
    }
    fn member(out: &mut Vec<u8>, (prefix, name): (&str, &str), kind: u8, mode: u32, data: &[u8], mtime: u64) -> Option<()> {
        let mut header = [0u8; 512];
        header[..name.len()].copy_from_slice(name.as_bytes());
        for (range, value) in [(100..108, mode as u64), (108..116, 0), (116..124, 0), (124..136, data.len() as u64), (136..148, mtime)] {
            octal(&mut header[range], value)?;
        }
        header[156] = kind;
        header[257..265].copy_from_slice(b"ustar\x0000");
        header[345..345 + prefix.len()].copy_from_slice(prefix.as_bytes());
        header[148..156].fill(b' ');
        let sum: u32 = header.iter().map(|b| *b as u32).sum();
        header[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());
        out.extend_from_slice(&header);
        out.extend_from_slice(data);
        out.resize(out.len().next_multiple_of(512), 0);
        Some(())
    }
    let header_time = mtime.min(USTAR_MAX_TIME);
    let time_record = (header_time != mtime).then(|| pax_record("mtime", &mtime.to_string()));
    let mut out = Vec::new();
    for entry in entries {
        let path = if entry.dir { format!("{}/", entry.path) } else { entry.path.clone() };
        let too_large = || format!("{path}: too large for a tar archive");
        let split = split_tar_path(&path);
        let mut records = Vec::new();
        if split.is_none() {
            records.extend_from_slice(&pax_record("path", &path));
        }
        if let Some(record) = &time_record {
            records.extend_from_slice(record);
        }
        if !records.is_empty() {
            let base = entry.path.rsplit('/').next().unwrap_or_default();
            let name = format!("PaxHeaders/{}", cut(base, 100 - "PaxHeaders/".len()));
            member(&mut out, ("", &name), b'x', 0o644, &records, header_time).ok_or_else(&too_large)?;
        }
        member(&mut out, split.unwrap_or_else(|| ("", cut(&path, 100))), if entry.dir { b'5' } else { b'0' }, entry.mode, &entry.data, header_time).ok_or_else(&too_large)?;
    }
    out.resize(out.len() + 1024, 0);
    Ok(out)
}

fn gzip(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 2, 255];
    out.extend(deflate(data));
    out.extend(crc32(data).to_le_bytes());
    out.extend((data.len() as u32).to_le_bytes());
    out
}

fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let (era, doe) = (z.div_euclid(146_097), z.rem_euclid(146_097));
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + (month <= 2) as i64, month, day)
}

/// DOS timestamp bounds (UTC): 1980-01-01 00:00:00 through 2107-12-31 23:59:58.
const ZIP_FIRST: u64 = 315_532_800;
const ZIP_LAST: u64 = 4_354_819_198;

fn dos_time(epoch: u64) -> (u16, u16) {
    let epoch = epoch.clamp(ZIP_FIRST, ZIP_LAST);
    let (year, month, day) = civil_from_days((epoch / 86_400) as i64);
    let secs = epoch % 86_400;
    let time = (secs / 3600) << 11 | (secs % 3600 / 60) << 5 | (secs % 60 / 2);
    (time as u16, (((year - 1980) as u32) << 9 | month << 5 | day) as u16)
}

const NO_ZIP64: &str = "it would need ZIP64, which forge dist does not write: use --format tar.gz";

fn zip32(n: u64, what: &str) -> Result<u32, String> {
    u32::try_from(n).ok().filter(|n| *n != u32::MAX).ok_or_else(|| format!("{what}: 4 GiB or more is too large for a zip archive ({NO_ZIP64})"))
}

fn zip_count(n: usize) -> Result<u16, String> {
    u16::try_from(n).ok().filter(|n| *n != u16::MAX).ok_or_else(|| format!("{n} files are too many for a zip archive, which has at most 65534 ({NO_ZIP64})"))
}

fn zip(entries: &[Entry], mtime: u64) -> Result<Vec<u8>, String> {
    fn u16le(out: &mut Vec<u8>, vals: &[u16]) {
        vals.iter().for_each(|v| out.extend(v.to_le_bytes()));
    }
    fn u32le(out: &mut Vec<u8>, vals: &[u32]) {
        vals.iter().for_each(|v| out.extend(v.to_le_bytes()));
    }
    let small = |n: usize, what: &str| zip32(n as u64, what);
    let count = zip_count(entries.len())?;
    let (time, date) = dos_time(mtime);
    let (mut out, mut dir) = (Vec::new(), Vec::new());
    for entry in entries {
        let name = if entry.dir { format!("{}/", entry.path) } else { entry.path.clone() };
        let packed = deflate(&entry.data);
        let (method, body) = if packed.len() < entry.data.len() { (8, &packed) } else { (0, &entry.data) };
        let offset = small(out.len(), &name)?;
        let sizes = [crc32(&entry.data), small(body.len(), &name)?, small(entry.data.len(), &name)?];
        let name_len = u16::try_from(name.len()).map_err(|_| format!("{name}: this name is too long for a zip archive"))?;
        let common = [20, 0x0800, method, time, date];
        u32le(&mut out, &[0x0403_4b50]);
        u16le(&mut out, &common);
        u32le(&mut out, &sizes);
        u16le(&mut out, &[name_len, 0]);
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(body);
        let kind = if entry.dir { 0o040_000 } else { 0o100_000 };
        u32le(&mut dir, &[0x0201_4b50]);
        u16le(&mut dir, &[3 << 8 | 20]);
        u16le(&mut dir, &common);
        u32le(&mut dir, &sizes);
        u16le(&mut dir, &[name_len, 0, 0, 0, 0]);
        u32le(&mut dir, &[(kind | entry.mode) << 16 | (entry.dir as u32) << 4, offset]);
        dir.extend_from_slice(name.as_bytes());
    }
    let (start, size) = (small(out.len(), "the archive")?, small(dir.len(), "the archive")?);
    out.extend_from_slice(&dir);
    u32le(&mut out, &[0x0605_4b50]);
    u16le(&mut out, &[0, 0, count, count]);
    u32le(&mut out, &[size, start]);
    u16le(&mut out, &[0]);
    Ok(out)
}

fn parse_sum_line(line: &str) -> Option<(&str, &str)> {
    let (hash, name) = line.split_once("  ").or_else(|| line.split_once(" *"))?;
    (hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()) && !name.is_empty()).then_some((hash, name))
}

/// Atomically writes `data` via an `O_EXCL` random temporary file and rename (never follows planted symlinks).
fn write_atomic(path: &Path, data: &[u8], executable: bool) -> Result<(), String> {
    let err = |e: io::Error| format!("{}: {e}", path.display());
    let mut taken = None;
    for _ in 0..64 {
        let tmp = path.with_file_name(format!(".forge-dist-{:032x}.tmp", private_tmp::random_u128()));
        let mut file = match fs::File::options().write(true).create_new(true).open(&tmp) {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                taken = Some(e);
                continue;
            }
            Err(e) => return Err(err(e)),
        };
        let written = file.write_all(data);
        #[cfg(unix)]
        let written = written.and_then(|()| {
            use std::os::unix::fs::PermissionsExt;
            if executable { file.set_permissions(fs::Permissions::from_mode(0o755)) } else { Ok(()) }
        });
        #[cfg(not(unix))]
        let _ = executable;
        drop(file);
        return written.and_then(|()| fs::rename(&tmp, path)).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            err(e)
        });
    }
    Err(err(taken.unwrap_or_else(|| io::Error::other("no fresh temporary file"))))
}

/// Exclusive per-output-directory lock (`.SHA256SUMS.lock`) serializing artifact and checksum updates.
#[derive(Debug)]
struct OutLock {
    file: fs::File,
    #[cfg(unix)]
    path: PathBuf,
}

impl OutLock {
    fn acquire(out_dir: &Path) -> Result<OutLock, String> {
        let path = out_dir.join(".SHA256SUMS.lock");
        let err = |e: io::Error| format!("{}: {e}", path.display());
        loop {
            if fs::symlink_metadata(&path).is_ok_and(|m| !m.is_file()) {
                return Err(format!("{}: not a file: remove it", path.display()));
            }
            let mut options = fs::File::options();
            options.read(true).write(true).create(true).truncate(false);
            #[cfg(unix)]
            std::os::unix::fs::OpenOptionsExt::custom_flags(&mut options, libc::O_NOFOLLOW);
            let file = options.open(&path).map_err(err)?;
            file.lock().map_err(err)?;
            if !Self::still_named(&file, &path) {
                continue;
            }
            return Ok(OutLock {
                file,
                #[cfg(unix)]
                path,
            });
        }
    }

    #[cfg(unix)]
    fn still_named(file: &fs::File, path: &Path) -> bool {
        use std::os::unix::fs::MetadataExt;
        matches!((file.metadata(), fs::symlink_metadata(path)), (Ok(ours), Ok(there)) if ours.dev() == there.dev() && ours.ino() == there.ino())
    }

    #[cfg(not(unix))]
    fn still_named(_: &fs::File, _: &Path) -> bool {
        true
    }
}

impl Drop for OutLock {
    fn drop(&mut self) {
        #[cfg(unix)]
        let _ = fs::remove_file(&self.path);
        let _ = self.file.unlock();
    }
}

fn write_checksums(out_dir: &Path, artifacts: &[(String, String)]) -> Result<PathBuf, String> {
    let path = out_dir.join("SHA256SUMS");
    let old = fs::read_to_string(&path).unwrap_or_default();
    let mut sums: BTreeMap<String, String> = old
        .lines()
        .filter_map(parse_sum_line)
        .filter(|(_, name)| !name.contains(['/', '\\']) && out_dir.join(name).is_file())
        .map(|(hash, name)| (name.to_string(), hash.to_string()))
        .collect();
    sums.extend(artifacts.iter().cloned());
    let text: String = sums.iter().map(|(name, hash)| format!("{hash}  {name}\n")).collect();
    write_atomic(&path, text.as_bytes(), false).map(|()| path)
}

/// Extracts planned products from cargo JSON messages, matching manifest, kind, and name unambiguously.
fn built_products(messages: &str, manifest: &Path, products: &[Product], suffix: &str) -> Result<Vec<(usize, PathBuf)>, String> {
    let mut found: Vec<Vec<PathBuf>> = vec![Vec::new(); products.len()];
    for line in messages.lines().filter(|l| l.contains("\"compiler-artifact\"")) {
        let Ok(msg) = serde_json::from_str::<Value>(line) else { continue };
        let ours = msg.get("manifest_path").and_then(Value::as_str).is_some_and(|m| same_file(Path::new(m), manifest));
        let Some(target) = msg.get("target").filter(|_| ours) else { continue };
        let Some(name) = target.get("name").and_then(Value::as_str) else { continue };
        let kind = |wanted: &str| strs(target, "kind").any(|k| k == wanted);
        for (product, paths) in products.iter().zip(&mut found) {
            let path = match product.kind {
                Kind::Bin if kind("bin") && name == product.name => {
                    let file = format!("{name}{suffix}");
                    msg.get("executable").and_then(Value::as_str).or_else(|| strs(&msg, "filenames").find(|f| file_name(Path::new(f)) == file))
                }
                Kind::Cdylib if kind("cdylib") && name.replace('-', "_") == product.name => strs(&msg, "filenames").find(|f| f.ends_with(".wasm")),
                _ => None,
            };
            if let Some(path) = path.map(PathBuf::from).filter(|p| !paths.contains(p)) {
                paths.push(path);
            }
        }
    }
    let mut built = Vec::new();
    for (i, (product, mut paths)) in products.iter().zip(found).enumerate() {
        let what = if product.kind == Kind::Bin { "binary" } else { "library" };
        match paths.len() {
            1 => built.extend(paths.pop().map(|path| (i, path))),
            0 if product.optional => {}
            0 => return Err(format!("the build left no {what} `{}` of the package", product.name)),
            _ => {
                let paths: Vec<String> = paths.iter().map(|p| p.display().to_string()).collect();
                return Err(format!("the build left the {what} `{}` more than once ({})", product.name, paths.join(", ")));
            }
        }
    }
    if !products.is_empty() && built.is_empty() {
        return Err("the build left no binary or library of the package".into());
    }
    Ok(built)
}

struct Stripper {
    bundled: Option<PathBuf>,
    host: String,
    tmp: PrivateDir,
}

impl Stripper {
    fn new(tc: &Toolchain) -> Result<Stripper, String> {
        let bundled = tc.sysroot().join("lib/rustlib").join(tc.host()).join("bin").join(format!("llvm-strip{}", std::env::consts::EXE_SUFFIX));
        let tmp = PrivateDir::new("dist").map_err(|e| format!("temporary directory: {e}"))?;
        Ok(Stripper { bundled: bundled.is_file().then_some(bundled), host: tc.host().to_string(), tmp })
    }

    fn strip(&self, binary: &Path, triple: &str) -> Option<Result<Vec<u8>, String>> {
        if triple.ends_with("-windows-msvc") {
            return None;
        }
        let mut tools: Vec<PathBuf> = self.bundled.iter().cloned().chain(["llvm-strip".into()]).collect();
        if triple == self.host || (triple.ends_with("-apple-darwin") && self.host.ends_with("-apple-darwin")) {
            tools.push("strip".into());
        }
        let out = self.tmp.path().join("stripped");
        let mut why = "llvm-strip not found (rustup component add llvm-tools)".to_string();
        for tool in tools {
            let _ = fs::remove_file(&out);
            match Command::new(&tool).arg("-o").arg(&out).arg(binary).stdin(Stdio::null()).output() {
                Ok(run) if run.status.success() => return Some(fs::read(&out).map_err(|e| format!("{}: {e}", tool.display()))),
                Ok(run) => why = format!("{}: {}", tool.display(), String::from_utf8_lossy(&run.stderr).trim()),
                Err(_) => {}
            }
        }
        Some(Err(why))
    }
}

#[derive(Debug, Clone)]
struct Artifact {
    name: String,
    path: PathBuf,
    size: u64,
    sha256: String,
}

fn write_artifact(out_dir: &Path, name: &str, data: &[u8], executable: bool) -> Result<Artifact, String> {
    let path = out_dir.join(name);
    write_atomic(&path, data, executable)?;
    Ok(Artifact { name: name.to_string(), path, size: data.len() as u64, sha256: sha256::hex_of(data) })
}

struct Packed {
    name: String,
    data: Vec<u8>,
    executable: bool,
}

/// Publishes target artifacts, `.sha256` sidecars (if requested or already present), and `SHA256SUMS` under `OutLock`.
fn publish(out_dir: &Path, packed: &[Packed], sidecars: bool) -> Result<Vec<Artifact>, String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    let _lock = OutLock::acquire(out_dir)?;
    let existing: BTreeSet<String> = fs::read_to_string(out_dir.join("SHA256SUMS"))
        .unwrap_or_default()
        .lines()
        .filter_map(parse_sum_line)
        .map(|(_, name)| name.to_lowercase())
        .collect();
    let planned: BTreeSet<String> = packed.iter().map(|f| f.name.to_lowercase()).collect();
    let collides = |name: &str| {
        let lower = name.to_lowercase();
        planned.contains(&lower) || existing.contains(&lower)
    };
    if sidecars {
        for file in packed {
            let sidecar = format!("{}.sha256", file.name);
            if collides(&sidecar) {
                return Err(format!("checksum sidecar `{sidecar}` collides with an artifact in {}", out_dir.display()));
            }
        }
    }
    let (mut artifacts, mut failure) = (Vec::new(), None);
    for file in packed {
        let written = write_artifact(out_dir, &file.name, &file.data, file.executable).and_then(|artifact| {
            artifacts.push(artifact.clone());
            let sidecar_name = format!("{}.sha256", artifact.name);
            let sidecar = out_dir.join(&sidecar_name);
            if sidecars || (!collides(&sidecar_name) && fs::symlink_metadata(&sidecar).is_ok()) {
                write_atomic(&sidecar, format!("{}  {}\n", artifact.sha256, artifact.name).as_bytes(), false)?;
            }
            Ok(())
        });
        if let Err(why) = written {
            failure = Some(why);
            break;
        }
    }
    if !artifacts.is_empty() {
        let sums: Vec<(String, String)> = artifacts.iter().map(|a| (a.name.clone(), a.sha256.clone())).collect();
        if let Err(why) = write_checksums(out_dir, &sums) {
            failure.get_or_insert(why);
        }
    }
    failure.map_or(Ok(artifacts), Err)
}

fn archive_entries(root: &str, mut files: Vec<(String, Vec<u8>)>, docs: Vec<(String, Vec<u8>)>) -> Result<Vec<Entry>, String> {
    files.sort_by(|a, b| a.0.cmp(&b.0));
    let mut entries = vec![Entry { path: root.to_string(), data: Vec::new(), mode: 0o755, dir: true }];
    let mut names = BTreeSet::new();
    for ((name, data), mode) in files.into_iter().map(|f| (f, 0o755)).chain(docs.into_iter().map(|d| (d, 0o644))) {
        entry_name(&name)?;
        if !names.insert(name.to_lowercase()) {
            return Err(format!("the archive would have two files named `{name}`"));
        }
        entries.push(Entry { path: format!("{root}/{name}"), data, mode, dir: false });
    }
    Ok(entries)
}

fn dist_target(plan: &Plan, target: &TargetPlan, forge: &Path, stripper: &Stripper) -> Result<Vec<Packed>, String> {
    let mut child = Command::new(forge)
        .args(&target.build)
        .stdin(Stdio::inherit())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| format!("cannot run {}: {e}", forge.display()))?;
    let mut messages = String::new();
    let read = child.stdout.take().map(|mut out| out.read_to_string(&mut messages));
    let status = child.wait().map_err(|e| format!("cannot run {}: {e}", forge.display()))?;
    if !status.success() || read.is_some_and(|r| r.is_err()) {
        let code = status.code().map_or_else(|| "a signal".to_string(), |c| format!("exit code {c}"));
        let hint = if target.std_missing { format!("; the toolchain has no standard library for it: rustup target add {}", target.triple) } else { String::new() };
        return Err(format!("build failed ({code}){hint}"));
    }
    let built = built_products(&messages, &plan.manifest, &target.products, exe_suffix(&target_kind(&target.triple, &target.label)))?;
    let mut files = Vec::new();
    for (i, path) in &built {
        let read = || fs::read(path).map_err(|e| format!("{}: {e}", path.display()));
        let data = match plan.strip.then(|| stripper.strip(path, &target.label)).flatten() {
            Some(Ok(stripped)) => stripped,
            Some(Err(why)) => {
                eprintln!("forge dist: {} is not stripped: {why}", file_name(path));
                read()?
            }
            None => read()?,
        };
        files.push((*i, file_name(path), data));
    }
    if target.format == Format::Raw {
        return Ok(files.into_iter().map(|(i, _, data)| Packed { name: target.outputs[i].clone(), data, executable: true }).collect());
    }
    let name = &target.outputs[0];
    let root = name.strip_suffix(&format!(".{}", target.format.name())).unwrap_or(name);
    let docs: Vec<(String, Vec<u8>)> = plan
        .docs
        .iter()
        .map(|d| -> Result<_, String> { Ok((d.name.clone(), fs::read(&d.path).map_err(|e| format!("{}: {e}", d.path.display()))?)) })
        .collect::<Result<_, _>>()?;
    let entries = archive_entries(root, files.into_iter().map(|(_, n, d)| (n, d)).collect(), docs)?;
    let data = match target.format {
        Format::Zip => zip(&entries, plan.mtime)?,
        _ => gzip(&tar(&entries, plan.mtime)?),
    };
    Ok(vec![Packed { name: name.clone(), data, executable: false }])
}

struct Outcome {
    secs: f64,
    result: Result<Vec<Artifact>, String>,
}

fn summary_table(plan: &Plan, outcomes: &[Outcome]) -> String {
    let mut rows = vec![["target", "artifact", "size", "sha256", "time", "status"].map(str::to_string)];
    for (target, outcome) in plan.targets.iter().zip(outcomes) {
        let time = format!("{:.1}s", outcome.secs);
        match &outcome.result {
            Ok(arts) => rows.extend(arts.iter().enumerate().map(|(i, a)| {
                let first = |t: &str| if i == 0 { t.to_string() } else { String::new() };
                [first(&target.triple), a.name.clone(), human(a.size), a.sha256[..12].to_string(), first(&time), "ok".into()]
            })),
            Err(why) => rows.push([target.triple.clone(), "-".into(), "-".into(), "-".into(), time, format!("FAILED: {why}")]),
        }
    }
    let widths: Vec<usize> = (0..5).map(|c| rows.iter().map(|r| r[c].chars().count()).max().unwrap_or(0)).collect();
    let mut out = String::new();
    for row in &rows {
        let mut line = String::from(" ");
        for (col, cell) in row.iter().enumerate() {
            match col {
                2 | 4 => line += &format!(" {cell:>w$} ", w = widths[col]),
                5 => line += &format!(" {cell}"),
                _ => line += &format!(" {cell:<w$} ", w = widths[col]),
            }
        }
        out += line.trim_end();
        out.push('\n');
    }
    out
}

fn result_json(plan: &Plan, outcomes: &[Outcome], checksums: Option<&Path>) -> Value {
    let targets: Vec<Value> = plan.targets.iter().zip(outcomes).map(|(target, outcome)| {
        let artifacts: Vec<Value> = outcome.result.iter().flatten()
            .map(|a| json!({ "name": a.name, "path": a.path.display().to_string(), "size": a.size, "sha256": a.sha256 })).collect();
        json!({
            "target": target.triple, "requested": target.requested, "format": target.format.name(),
            "status": if outcome.result.is_ok() { "ok" } else { "failed" }, "error": outcome.result.as_ref().err(),
            "build_secs": (outcome.secs * 1000.0).round() / 1000.0, "artifacts": artifacts,
        })
    }).collect();
    json!({
        "dry_run": false, "ok": outcomes.iter().all(|o| o.result.is_ok()), "package": plan.name, "version": plan.version,
        "profile": plan.profile, "out_dir": plan.out_dir.display().to_string(),
        "checksums": checksums.map(|p| p.display().to_string()), "targets": targets,
    })
}

struct Host {
    toolchain: Option<String>,
    found: OnceCell<Result<Toolchain, String>>,
    targets: OnceCell<Option<String>>,
}

impl Host {
    fn new(toolchain: Option<String>) -> Host {
        Host { toolchain, found: OnceCell::new(), targets: OnceCell::new() }
    }

    fn toolchain(&self) -> Result<&Toolchain, String> {
        self.found.get_or_init(|| front::find_toolchain(self.toolchain.as_deref())).as_ref().map_err(String::clone)
    }

    fn triple(&self) -> String {
        self.toolchain().ok().map(|tc| tc.host().to_string()).filter(|h| !h.is_empty()).unwrap_or_else(|| HOST_TARGET.to_string())
    }

    fn known(&self, triple: &str) -> bool {
        if FORGE_TARGETS.contains(&triple) || wrapper::is_experimental_windows(triple) {
            return true;
        }
        if triple.ends_with(".json") {
            return Path::new(triple).is_file();
        }
        let list = self.targets.get_or_init(|| {
            let out = Command::new(&self.toolchain().ok()?.rustc).args(["--print", "target-list"]).output().ok().filter(|o| o.status.success())?;
            String::from_utf8(out.stdout).ok()
        });
        match list {
            Some(list) => list.lines().any(|l| l == triple),
            None => triple.contains('-') && triple.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.')),
        }
    }

    fn has_std(&self, triple: &str) -> bool {
        if triple.ends_with(".json") || std::env::var("FORGE_BUILD_STD").is_ok_and(|v| !v.is_empty() && v != "0") {
            return true;
        }
        let Ok(tc) = self.toolchain() else { return true };
        let rustlib = tc.sysroot().join("lib/rustlib");
        !rustlib.is_dir() || rustlib.join(triple).join("lib").is_dir()
    }
}

struct Fail(i32, String);

fn cargo_metadata(tc: &Toolchain, manifest: Option<&Path>) -> Result<Value, Fail> {
    let mut cmd = Command::new(tc.cargo());
    cmd.env("RUSTC", &tc.rustc).args(["metadata", "--format-version=1", "--no-deps"]);
    if let Some(m) = manifest {
        cmd.arg("--manifest-path").arg(m);
    }
    let out = cmd.output().map_err(|e| Fail(1, format!("cannot run cargo metadata: {e}")))?;
    if !out.status.success() {
        return Err(Fail(2, String::from_utf8_lossy(&out.stderr).trim().to_string()));
    }
    serde_json::from_slice(&out.stdout).map_err(|e| Fail(1, format!("cargo metadata: {e}")))
}

fn run(args: &[String]) -> Result<i32, Fail> {
    let opts = parse_opts(args).map_err(|m| Fail(2, m))?;
    if opts.help {
        print!("{HELP}");
        return Ok(0);
    }
    let host = Host::new(opts.toolchain.clone());
    let tc = host.toolchain().map_err(|m| Fail(1, m))?;
    let cwd = std::env::current_dir().map_err(|e| Fail(1, format!("current directory: {e}")))?;
    let metadata = cargo_metadata(tc, opts.manifest_path.as_deref())?;
    let manifest = opts.manifest_path.as_ref().map(|m| cwd.join(m)).or_else(|| cwd.ancestors().map(|d| d.join("Cargo.toml")).find(|m| m.is_file()));
    let package = select_package(&metadata, manifest.as_deref(), opts.package.as_deref()).map_err(|m| Fail(2, m))?;
    let project = Project::read(&metadata, package).map_err(|m| Fail(2, m))?;
    let resolver = Resolver { host: &|| host.triple(), known: &|triple| host.known(triple) };
    let plan = Plan::new(&opts, &project, &cwd, &resolver, &|triple| host.has_std(triple)).map_err(|m| Fail(2, m))?;
    if opts.dry_run {
        if opts.json {
            println!("{:#}", plan.json());
        } else {
            print!("{}", plan.text());
        }
        return Ok(0);
    }

    let forge = std::env::current_exe().unwrap_or_else(|_| "forge".into());
    let stripper = Stripper::new(tc).map_err(|m| Fail(1, m))?;
    let mut outcomes = Vec::new();
    for (i, target) in plan.targets.iter().enumerate() {
        eprintln!("forge dist: [{}/{}] {}: forge {}", i + 1, plan.targets.len(), target.triple, target.build.join(" "));
        let start = Instant::now();
        let result = dist_target(&plan, target, &forge, &stripper).and_then(|packed| publish(&plan.out_dir, &packed, plan.sidecars));
        if let Err(why) = &result {
            eprintln!("forge dist: {}: {why}", target.triple);
        }
        outcomes.push(Outcome { secs: start.elapsed().as_secs_f64(), result });
    }
    drop(stripper);

    let checksums = outcomes.iter().any(|o| o.result.as_ref().is_ok_and(|a| !a.is_empty())).then(|| plan.checksums());
    let ok = outcomes.iter().all(|o| o.result.is_ok());
    if opts.json {
        println!("{:#}", result_json(&plan, &outcomes, checksums.as_deref()));
    } else {
        println!("forge dist: {} {} (profile {}) -> {}", plan.name, plan.version, plan.profile, plan.out_dir.display());
        print!("{}", summary_table(&plan, &outcomes));
        if let Some(path) = &checksums {
            println!("  checksums: {}", path.display());
        }
    }
    Ok(if ok { 0 } else { 1 })
}

fn report(command: &str, result: Result<i32, Fail>) -> i32 {
    result.unwrap_or_else(|Fail(code, msg)| {
        eprintln!("forge {command}: {msg}");
        if code == 2 {
            eprintln!("(forge {command} --help for the options and the names of the targets)");
        }
        code
    })
}

/// `forge dist`. Returns the exit code.
pub fn dist_cmd(args: &[String]) -> i32 {
    report("dist", run(args))
}

/// Translates `forge cross` into `forge <subcommand> --target <TRIPLE>...`, or `None` when no target is given (falls through to `dist`).
fn cross_args(args: &[String], resolver: &Resolver) -> Result<Option<Vec<String>>, String> {
    let (toolchain, args) = match args.split_first() {
        Some((first, rest)) if first.starts_with('+') => (Some(first.clone()), rest),
        _ => (None, args),
    };
    let (cargo, program) = args.split_at(args.iter().position(|a| a == "--").unwrap_or(args.len()));
    let (mut specs, mut kept, mut rest) = (Vec::new(), Vec::new(), cargo.iter());
    let named = cargo.iter().any(|a| a == "--target" || a.starts_with("--target="));
    let is_target = |arg: &String| resolve_targets(std::slice::from_ref(arg), resolver).is_ok();
    if let Some(first) = cargo.first().filter(|a| !a.starts_with('-') && !(named && !is_target(*a))) {
        specs.push(first.clone());
        rest.next();
    }
    while let Some(arg) = rest.next() {
        if arg == "--target" {
            specs.push(rest.next().filter(|v| !v.starts_with('-')).ok_or("missing value for --target")?.clone());
        } else if let Some(value) = arg.strip_prefix("--target=") {
            specs.push(value.to_string());
        } else {
            kept.push(arg.clone());
        }
    }
    if specs.is_empty() {
        return Ok(None);
    }
    let targets = resolve_targets(&specs, resolver)?;
    let mut out: Vec<String> = toolchain.into_iter().collect();
    out.push(if kept.first().is_some_and(|a| !a.starts_with('-')) { kept.remove(0) } else { "build".into() });
    out.extend(targets.into_iter().flat_map(|t| ["--target".to_string(), t.triple]).chain(kept).chain(program.iter().cloned()));
    Ok(Some(out))
}

/// `forge cross`. Returns the exit code.
pub fn cross_cmd(args: &[String]) -> i32 {
    let host = Host::new(args.first().and_then(|a| a.strip_prefix('+')).map(str::to_string));
    let resolver = Resolver { host: &|| host.triple(), known: &|triple| host.known(triple) };
    match cross_args(args, &resolver) {
        Ok(Some(cargo)) => front::cargo(&cargo),
        Ok(None) => report("cross", run(args)),
        Err(why) => report("cross", Err(Fail(2, format!("{why}\nusage: forge cross <TARGET> [build|check|test|run|...] [cargo args]")))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ARM_MAC: &str = "aarch64-apple-darwin";

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(name: &str) -> Self {
            let dir = crate::store::test_dir(name);
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
        fn write(&self, rel: &str, data: impl AsRef<[u8]>) -> PathBuf {
            let p = self.0.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(&p, data).unwrap();
            p
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
    }

    fn known(t: &str) -> bool { FORGE_TARGETS.contains(&t) || wrapper::is_experimental_windows(t) || t == "riscv64gc-unknown-linux-gnu" }
    fn strings(items: &[&str]) -> Vec<String> { items.iter().map(|s| s.to_string()).collect() }
    fn on(host: &'static str, specs: &[&str]) -> Result<Vec<String>, String> {
        resolve_targets(&strings(specs), &Resolver { host: &move || host.to_string(), known: &known }).map(|ts| ts.into_iter().map(|t| t.triple).collect())
    }
    fn demo_project(dir: &Path) -> Project {
        Project { name: "demo".into(), version: "0.3.1".into(), manifest: dir.join("Cargo.toml"), dir: dir.into(), workspace_root: dir.into(), bins: strings(&["demo", "demo-admin"]), ..Default::default() }
    }
    fn plan(opts: &[&str], project: &Project) -> Result<Plan, String> {
        Plan::new(&parse_opts(&strings(opts)).unwrap(), project, Path::new("/work"), &Resolver { host: &|| ARM_MAC.to_string(), known: &known }, &|t| t != WASI)
    }
    fn dir_names(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        names.sort();
        names
    }
    fn system(dir: &Path, tool: &str, args: &[&str]) -> Option<String> {
        let out = Command::new(tool).args(args).current_dir(dir).output().ok()?;
        assert!(out.status.success(), "{tool} {args:?}: {}", String::from_utf8_lossy(&out.stderr));
        Some(String::from_utf8_lossy(&out.stdout).into_owned())
    }

    #[test]
    fn target_aliases_triples_and_help() {
        assert!(ALIASES.iter().all(|&(a, ts)| on(ARM_MAC, &[a]).unwrap() == strings(ts) && on(ARM_MAC, &[a.to_uppercase().as_str()]).unwrap() == strings(ts)));
        assert_eq!(on(ARM_MAC, &["all-desktop"]).unwrap(), [MACOS_ARM64, MACOS_X64, LINUX_X64_MUSL, LINUX_ARM64_MUSL, wrapper::WINDOWS_MSVC]);
        assert_eq!(on(ARM_MAC, &["windows", "windows-gnu", "wasi", "wasip2"]).unwrap(), [wrapper::WINDOWS_MSVC, wrapper::WINDOWS_GNU, WASI, WASIP2]);
        let in_help = |n: &str| HELP.split(|c: char| !(c.is_ascii_alphanumeric() || c == '-')).any(|w| w == n);
        assert!(ALIASES.iter().map(|a| a.0).chain(HOST_ARCH_ALIASES.iter().map(|a| a.0)).chain(["host"]).all(in_help));
        assert!([
            (ARM_MAC, "host", ARM_MAC), (ARM_MAC, "linux", LINUX_ARM64_MUSL), (ARM_MAC, "linux-gnu", LINUX_ARM64_GNU),
            (ARM_MAC, "macos", ARM_MAC), ("x86_64-unknown-linux-gnu", "linux-musl", LINUX_X64_MUSL),
            ("x86_64-pc-windows-msvc", "macos", MACOS_X64), ("i686-unknown-linux-gnu", "linux", "i686-unknown-linux-musl"),
        ].into_iter().all(|(h, s, w)| on(h, &[s]).unwrap() == [w]));
        assert!(FORGE_TARGETS.iter().chain(&[wrapper::WINDOWS_GNU, wrapper::WINDOWS_MSVC, "riscv64gc-unknown-linux-gnu"]).all(|&t| on(ARM_MAC, &[t]).unwrap() == [t]));
        assert!(["linux-x86", "all", "AARCH64-APPLE-DARWIN"].iter().all(|&b| { let e = on(ARM_MAC, &[b]).unwrap_err(); e.contains(&format!("unknown target `{b}`")) && e.contains("all-desktop") }));
        assert!(on(ARM_MAC, &["macos-arm64,nope"]).is_err() && on(ARM_MAC, &[" , "]).unwrap_err().contains("no target") && wrapper::supported_target(WASIP2));
        assert_eq!(on(ARM_MAC, &["wasi, linux-x64", "all-desktop,x86_64-unknown-linux-musl", "macos-arm64"]).unwrap(),
            [WASI, LINUX_X64_MUSL, MACOS_ARM64, MACOS_X64, LINUX_ARM64_MUSL, wrapper::WINDOWS_MSVC]);
        assert_eq!(resolve_targets(&strings(&["macos-arm64", MACOS_ARM64, "wasm"]), &Resolver { host: &|| ARM_MAC.to_string(), known: &known }).unwrap(), [
            Target { triple: MACOS_ARM64.into(), label: MACOS_ARM64.into(), requested: "macos-arm64".into() },
            Target { triple: WASM.into(), label: WASM.into(), requested: "wasm".into() },
        ]);
    }

    #[test]
    fn target_specs_and_name_safety() {
        assert_eq!([target_label(LINUX_X64_MUSL), target_label("specs/board.json"), target_label("/abs/../specs/wasm32-board.json")], [LINUX_X64_MUSL, "board", "wasm32-board"]);
        let dir = TempDir::new("dist-spec");
        let spec = |rel: &str, body: &str| dir.write(rel, body).display().to_string();
        let (board, other, dots) = (spec("a/board.json", "{}"), spec("b/board.json", "{}"), spec("a/...json", "{}"));
        let (win, wasm, quiet, comma) = (
            spec("win.json", r#"{"llvm-target":"x86_64-pc-windows-msvc"}"#), spec("wasm.json", r#"{"arch":"wasm32","os":"unknown"}"#),
            spec("wasm32-quiet.json", "{}"), spec("board,rev2.json", "{}"),
        );
        let r = Resolver { host: &|| ARM_MAC.to_string(), known: &|t| known(t) || Path::new(t).is_file() };
        let project = Project { name: "demo".into(), version: "1.0.0".into(), bins: strings(&["demo"]), ..Default::default() };
        let sp = |t: &str| Plan::new(&parse_opts(&strings(&["--targets", t])).unwrap(), &project, Path::new("/work"), &r, &|_| true);
        let p = sp(&format!("{board},{win},{wasm},{quiet}")).unwrap();
        assert_eq!(p.targets[0].build[2..4], ["--target", board.as_str()]);
        assert_eq!(p.targets.iter().map(|t| (t.format, t.outputs[0].as_str())).collect::<Vec<_>>(), [
            (Format::TarGz, "demo-1.0.0-board.tar.gz"), (Format::Zip, "demo-1.0.0-win.zip"),
            (Format::Raw, "demo-1.0.0-wasm.wasm"), (Format::Raw, "demo-1.0.0-wasm32-quiet.wasm"),
        ]);
        assert!(p.targets.iter().flat_map(|t| &t.outputs).all(|o| p.out_dir.join(o).parent() == Some(Path::new("/work/dist"))));
        assert!(sp(&format!("{board},{other}")).unwrap_err().contains("would both write") && sp(&dots).unwrap_err().contains("cannot be the target"));
        let ts = resolve_targets(&strings(&[comma.as_str()]), &r).unwrap();
        assert_eq!((ts.len(), ts[0].label.as_str(), ts[0].triple.as_str()), (1, "board,rev2", comma.as_str()));

        assert!(["", "..", "1..2", "../1.0", "1/2", "1\\2", "1 2", "1\n2", "..\\x"].iter().all(|&b| name_component("version", b).is_err()));
        assert!(["1.0.0", "1.0.0-rc.1+build.5", "v2"].iter().all(|&ok| name_component("version", ok).is_ok()));
        assert!(["", ".", "..", "a/b", "a\\b", "a\0b", "a\nb", "CON", "con.txt", "AUX.tar.gz", "COM1.log", "lpt9", "COM¹", "trailing.", "trailing ", "a:b", "a<b", "a>b", "a\"b", "a|b", "a?b", "a*b"].iter().all(|&b| entry_name(b).is_err()));
        assert!(["README.md", "demo.exe", "LICENSE-MIT", "..hidden", "a b", "COM0", "LPT10", "console", "COM1foo", "foo.CON"].iter().all(|&ok| entry_name(ok).is_ok()));
        assert!(["..", "../../etc", "1.0/../..", "a\\b"].iter().all(|&b| plan(&[format!("--version={b}").as_str()], &project).unwrap_err().contains("version")));
        assert!(plan(&[], &Project { name: "demo".into(), version: "1.0/../../x".into(), bins: strings(&["demo"]), ..Default::default() }).unwrap_err().contains("version"));
        assert!(plan(&[], &Project { name: "../demo".into(), version: "1.0.0".into(), bins: strings(&["demo"]), ..Default::default() }).unwrap_err().contains("package"));
    }

    #[test]
    fn formats_options_and_metadata() {
        assert!([
            (MACOS_ARM64, Format::TarGz, ""), (wrapper::WINDOWS_MSVC, Format::Zip, ".exe"), (wrapper::WINDOWS_GNU, Format::Zip, ".exe"),
            (WASM, Format::Raw, ".wasm"), (WASI, Format::Raw, ".wasm"), (WASIP2, Format::Raw, ".wasm"), ("x86_64-unknown-uefi", Format::TarGz, ".efi"),
        ].into_iter().all(|(t, f, s)| (Format::Auto.for_target(t), exe_suffix(t)) == (f, s)));
        assert_eq!((Format::TarGz.for_target(WASI), Format::Zip.for_target(MACOS_ARM64), Format::parse("tgz")), (Format::TarGz, Format::Zip, Ok(Format::TarGz)));
        assert!(["auto", "tar.gz", "zip", "none"].iter().all(|&n| Format::parse(n).unwrap().name() == n) && Format::parse("7z").unwrap_err().contains("unknown format `7z`"));

        let opts = parse_opts(&strings(&[
            "+nightly", "--targets", "macos-arm64,linux-x64", "--target=wasi", "--bin", "a", "--bin=b", "-p", "app", "--out-dir", "out",
            "--profile", "dist", "--version", "1.2.3", "--format", "zip", "--no-strip", "--checksums", "--dry-run", "--json",
            "--manifest-path", "app/Cargo.toml", "--", "--features", "x", "--llvm",
        ])).unwrap();
        assert_eq!(opts, Opts {
            toolchain: Some("nightly".into()), targets: strings(&["macos-arm64,linux-x64", "wasi"]), bins: strings(&["a", "b"]),
            package: Some("app".into()), manifest_path: Some("app/Cargo.toml".into()), out_dir: Some("out".into()), profile: Some("dist".into()),
            version: Some("1.2.3".into()), format: Some(Format::Zip), no_strip: true, checksums: true, dry_run: true, json: true, help: false, extra: strings(&["--features", "x", "--llvm"]),
        });
        assert!(parse_opts(&[]).unwrap() == Opts::default() && parse_opts(&strings(&["-n", "-o", "d"])).unwrap().dry_run && parse_opts(&strings(&["--help"])).unwrap().help);
        assert_eq!(parse_opts(&strings(&["--out-dir=-out", "--version=-1"])).unwrap(), Opts { out_dir: Some("-out".into()), version: Some("-1".into()), ..Default::default() });
        assert!([
            (&["--features", "x"][..], "unknown option"), (&["--targets"][..], "missing value for --targets"),
            (&["--out-dir", "--dry-run"][..], "missing value for --out-dir: `--dry-run` is an option"), (&["-p", "--"][..], "missing value for -p"),
            (&["--out-dir="][..], "empty value"), (&["--version", ""][..], "empty value"), (&["--json=yes"][..], "takes no value"), (&["--format", "rar"][..], "unknown format"),
        ].into_iter().all(|(a, n)| parse_opts(&strings(a)).unwrap_err().contains(n)));

        let cfg = parse_config(&json!({ "forge": { "dist": { "targets": ["all-desktop", "wasi"], "format": "tar.gz", "out-dir": "release", "include": ["CHANGELOG.md"], "strip": false }}})).unwrap().unwrap();
        assert_eq!(cfg, Config { targets: strings(&["all-desktop", "wasi"]), format: Some(Format::TarGz), out_dir: Some("release".into()), include: strings(&["CHANGELOG.md"]), strip: Some(false) });
        assert_eq!(parse_config(&json!({ "forge": { "dist": { "targets": "macos-arm64, linux-x64" } } })).unwrap().unwrap().targets, ["macos-arm64", "linux-x64"]);
        assert!([json!("NOTES,extra.md"), json!(["NOTES,extra.md"])].into_iter().all(|inc| parse_config(&json!({ "forge": { "dist": { "include": inc } } })).unwrap().unwrap().include == ["NOTES,extra.md"]));
        assert_eq!((parse_config(&json!({ "forge": { "dist": {} } })).unwrap(), parse_config(&Value::Null).unwrap(), parse_config(&json!({ "forge": {} })).unwrap()), (Some(Config::default()), None, None));
        assert!([
            (json!({ "target": ["wasi"] }), "unknown key `target`"), (json!({ "targets": [1] }), "not a list of strings"),
            (json!({ "format": "rar" }), "unknown format"), (json!({ "strip": "yes" }), "not true or false"), (json!("all"), "not a table"),
        ].into_iter().all(|(b, n)| parse_config(&json!({ "forge": { "dist": b } })).unwrap_err().contains(n)));
    }

    #[test]
    fn selection_planning_forwarding_and_cdylib() {
        let pkg = |n: &str, m: &str, ks: &[&str]| json!({ "name": n, "version": "1.0.0", "id": format!("path+file:///ws/{n}#1.0.0"), "manifest_path": m, "targets": ks.iter().map(|k| json!({ "name": n, "kind": [k], "crate_types": [k] })).collect::<Vec<_>>() });
        let pick = |m: &Value, mp: Option<&str>, p: Option<&str>| select_package(m, mp.map(Path::new), p).map(|v| v["name"].as_str().unwrap().to_string());
        let ws = json!({ "packages": [pkg("lib", "/ws/lib/Cargo.toml", &["lib"]), pkg("cli", "/ws/cli/Cargo.toml", &["bin"])] });
        assert_eq!([pick(&ws, Some("/ws/Cargo.toml"), None).unwrap(), pick(&ws, Some("/ws/lib/Cargo.toml"), None).unwrap(), pick(&ws, Some("/ws/lib/Cargo.toml"), Some("cli")).unwrap()], ["cli", "lib", "cli"]);
        let mut two = json!({ "packages": [pkg("a", "/ws/a/Cargo.toml", &["bin"]), pkg("b", "/ws/b/Cargo.toml", &["bin"])] });
        assert!(pick(&ws, None, Some("nope")).unwrap_err().contains("no package `nope`") && pick(&two, None, None).unwrap_err().contains("several packages have binaries"));
        two["workspace_default_members"] = json!(["path+file:///ws/b#1.0.0"]);
        assert!(pick(&two, None, None).unwrap() == "b" && pick(&json!({ "packages": [pkg("lib", "/ws/lib/Cargo.toml", &["lib"])] }), None, None).unwrap_err().contains("no package with a binary"));

        let dir = TempDir::new("dist-plan");
        for f in ["README.md", "LICENSE-MIT", "LICENSE-APACHE", "notes.txt", "CHANGELOG.md"] { dir.write(f, f); }
        let mut project = demo_project(&dir.0);
        let manifest = dir.0.join("Cargo.toml").display().to_string();
        let def = plan(&[], &project).unwrap();
        assert_eq!((def.targets[0].triple.as_str(), def.targets[0].outputs[0].as_str(), def.out_dir.as_path(), def.strip, def.sidecars), (ARM_MAC, "demo-0.3.1-aarch64-apple-darwin.tar.gz", Path::new("/work/dist"), true, false));
        assert_eq!(def.docs.iter().map(|d| d.name.as_str()).collect::<Vec<_>>(), ["README.md", "LICENSE-APACHE", "LICENSE-MIT"]);

        project.config = Config { targets: strings(&["all-desktop", "wasi"]), out_dir: Some("release".into()), include: strings(&["CHANGELOG.md"]), strip: Some(false), format: None };
        let cfg = plan(&[], &project).unwrap();
        assert_eq!(cfg.targets.iter().map(|t| t.triple.as_str()).collect::<Vec<_>>(), [MACOS_ARM64, MACOS_X64, LINUX_X64_MUSL, LINUX_ARM64_MUSL, wrapper::WINDOWS_MSVC, WASI]);
        assert!(cfg.targets[4].outputs == ["demo-0.3.1-x86_64-pc-windows-msvc.zip"] && cfg.targets[5].outputs == ["demo-0.3.1-wasm32-wasip1.wasm", "demo-admin-0.3.1-wasm32-wasip1.wasm"]);
        assert!(cfg.targets[5].std_missing && !cfg.targets[0].std_missing && !cfg.strip && cfg.out_dir == dir.0.join("release") && cfg.docs.last().unwrap().name == "CHANGELOG.md");
        let text = cfg.text();
        assert!(text.contains("plan for demo 0.3.1 (profile release); nothing is compiled") && text.contains("1. aarch64-apple-darwin (all-desktop): Forge backend") && text.contains("rustup target add wasm32-wasip1"));

        let asked = plan(&["+nightly", "--targets", "linux-x64,windows-gnu", "--bin", "demo", "--out-dir", "out", "--profile", "dist", "--version", "9.9", "--format", "none", "--checksums", "--", "--locked"], &project).unwrap();
        assert_eq!(asked.targets[0].build, ["+nightly", "build", "--profile", "dist", "--target", LINUX_X64_MUSL, "--manifest-path", manifest.as_str(), "--bin", "demo", "--message-format=json-render-diagnostics", "--locked"]);
        let j = asked.json();
        assert_eq!((&j["dry_run"], &j["version"], &j["targets"][0]["build"][0], &j["targets"][1]["artifacts"][0]["name"], &j["checksums"]),
            (&json!(true), &json!("9.9"), &json!("forge"), &json!("demo-9.9-x86_64-pc-windows-gnu.exe"), &json!(asked.out_dir.join("SHA256SUMS").display().to_string())));
        assert!(plan(&["--bin", "nope"], &project).unwrap_err().contains("has no binary `nope`"));

        let simple = Project { name: "demo".into(), version: "1.0.0".into(), bins: strings(&["demo"]), ..Default::default() };
        assert!([
            (&["--targets", "linux-x64", "--", "--target", "wasi"][..], "conflicts"), (&["--targets", "linux-x64,wasi", "--", "--target=wasi"][..], "conflicts"),
            (&["--", "--target", "wasi"][..], "conflicts"), (&["--", "--target", "plan9"][..], "unknown target `plan9`"),
            (&["--", "--target"][..], "missing value"), (&["--", "--target", "--locked"][..], "missing value"),
        ].into_iter().all(|(a, n)| plan(a, &simple).unwrap_err().contains(n)));
        let build = &plan(&["--targets", "linux-x64", "--", "--locked", "--target=x86_64-unknown-linux-musl", "--target-dir", "t"], &simple).unwrap().targets[0].build;
        assert!(build.iter().filter(|a| a.starts_with("--target") && !a.starts_with("--target-dir")).count() == 1 && build[build.len() - 3..] == ["--locked", "--target-dir", "t"]);
        assert!(plan(&["--targets", "linux-x64,wasi", "--", "--target", "wasi,linux-x64"], &simple).unwrap().targets.iter().all(|t| t.build.iter().filter(|a| *a == "--target").count() == 1));

        let lib = Project { name: "engine".into(), version: "1.0.0".into(), cdylibs: strings(&["engine_core"]), ..Default::default() };
        let wasm = plan(&["--targets", "wasm"], &lib).unwrap();
        assert_eq!((wasm.targets[0].outputs[0].as_str(), wasm.targets[0].products[0].kind), ("engine_core-1.0.0-wasm32-unknown-unknown.wasm", Kind::Cdylib));
        let both = Project { name: "engine".into(), version: "1.0.0".into(), bins: strings(&["engine"]), cdylibs: strings(&["engine"]), ..Default::default() };
        assert!(plan(&["--targets", "wasm"], &both).unwrap().targets[0].products[0].kind == Kind::Bin && plan(&["--targets", "wasm,linux-x64"], &lib).unwrap_err().contains("has no binary target"));
    }

    #[test]
    fn docs_includes_and_archive_entries_security() {
        let dir = TempDir::new("dist-docs");
        let pkg = dir.0.join("pkg");
        for (f, c) in [("secret.txt", "out"), ("README.md", "ws\n"), ("pkg/README.md", "r"), ("pkg/CHANGELOG.md", "c"), ("pkg/docs/GUIDE.md", "g"), ("pkg/docs/README.md", "d"), ("pkg/docs/deep/demo", "b"), ("pkg/docs/Demo-Admin", "a"), ("pkg/LICENSES/MIT.txt", "m")] { dir.write(f, c); }
        #[cfg(unix)]
        dir.write("pkg/docs/back\\slash", "x");
        assert_eq!(named_doc(&pkg, &dir.0, "readme", "../README.md").unwrap(), Doc { name: "README.md".into(), path: dir.0.join("README.md").canonicalize().unwrap() });

        let mut project = demo_project(&pkg);
        project.named_docs = vec![named_doc(&pkg, &pkg, "readme", "docs/README.md").unwrap()];
        let replaced = plan(&[], &project).unwrap();
        assert_eq!((replaced.docs.iter().filter(|d| d.name == "README.md").count(), &replaced.docs[0].path), (1, &pkg.join("docs/README.md").canonicalize().unwrap()));
        project.named_docs = vec![named_doc(&pkg, &pkg, "readme", "docs/GUIDE.md").unwrap(), named_doc(&pkg, &pkg, "license_file", "LICENSES/MIT.txt").unwrap()];
        assert_eq!(plan(&[], &project).unwrap().docs.iter().map(|d| d.name.as_str()).collect::<Vec<_>>(), ["README.md", "GUIDE.md", "MIT.txt"]);
        project.named_docs.clear();

        let mut with = |include: &[&str], opts: &[&str]| { project.config.include = strings(include); plan(opts, &project) };
        assert_eq!(with(&["CHANGELOG.md", "docs/GUIDE.md", "./README.md", "CHANGELOG.md"], &[]).unwrap().docs.iter().map(|d| d.name.as_str()).collect::<Vec<_>>(), ["README.md", "CHANGELOG.md", "GUIDE.md"]);
        let secret = dir.0.join("secret.txt").display().to_string();
        assert!([secret.as_str(), "/etc/passwd", "\\\\server\\share\\x", "\\x", "C:\\x", "c:/x", ""].iter().all(|&a| named_doc(&pkg, &pkg, "readme", a).unwrap_err().contains("not a path") && with(&[a], &[]).unwrap_err().contains("not a path")));
        assert!(["../secret.txt", "docs/../../secret.txt", "docs\\..\\..\\secret.txt", ".."].iter().all(|&u| named_doc(&pkg, &pkg, "readme", u).is_err() && with(&[u], &[]).unwrap_err().contains("`..` leaves")));
        assert!(with(&["docs/../CHANGELOG.md"], &[]).unwrap_err().contains("`..` leaves") && with(&["missing.md"], &[]).is_err() && with(&["docs"], &[]).is_err());
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            assert!(with(&["docs/back\\slash"], &[]).unwrap_err().contains("cannot be the name of a file in an archive"));
            symlink(dir.0.join("secret.txt"), pkg.join("NOTICE")).unwrap();
            symlink(&dir.0, pkg.join("up")).unwrap();
            symlink("docs/GUIDE.md", pkg.join("MANUAL.md")).unwrap();
            symlink("nowhere", pkg.join("dangling")).unwrap();
            assert!(["NOTICE", "up/secret.txt"].iter().all(|&e| named_doc(&pkg, &pkg, "license_file", e).unwrap_err().contains("leads out of the workspace") && with(&[e], &[]).unwrap_err().contains("leads out of the package")));
            let want = Doc { name: "MANUAL.md".into(), path: pkg.canonicalize().unwrap().join("docs/GUIDE.md") };
            assert!(with(&["dangling"], &[]).unwrap_err().contains("no such file") && named_doc(&pkg, &pkg, "readme", "MANUAL.md").unwrap() == want && with(&["MANUAL.md"], &[]).unwrap().docs[1] == want);
        }
        assert!(with(&["docs/README.md"], &[]).unwrap_err().contains("already have a file named `README.md`"));
        assert!(with(&["docs/deep/demo"], &[]).unwrap_err().contains("`demo` is the name of a binary") && with(&["docs/Demo-Admin"], &["--targets", "linux-x64"]).unwrap_err().contains("`Demo-Admin` is the name of a binary"));
        assert!(with(&["docs/deep/demo"], &["--targets", "windows-x64"]).is_ok() && with(&["docs/deep/demo"], &["--format", "none"]).is_ok());
        dir.write("pkg/docs/demo.EXE", "");
        assert!(with(&["docs/demo.EXE"], &["--targets", "linux-x64,windows-x64"]).unwrap_err().contains("archive for x86_64-pc-windows-msvc"));

        let f = |n: &str| (n.to_string(), n.as_bytes().to_vec());
        let entries = archive_entries("demo-1.0", vec![f("zeta"), f("alpha.exe")], vec![f("README.md")]).unwrap();
        assert_eq!(entries.iter().map(|e| (e.path.as_str(), e.mode, e.dir)).collect::<Vec<_>>(),
            [("demo-1.0", 0o755, true), ("demo-1.0/alpha.exe", 0o755, false), ("demo-1.0/zeta", 0o755, false), ("demo-1.0/README.md", 0o644, false)]);
        assert!([(vec![f("demo")], vec![f("DEMO")]), (vec![f("a"), f("A")], vec![]), (vec![], vec![f("x"), f("x")])].into_iter().all(|(a, b)| archive_entries("r", a, b).is_err()));
        assert!(["a/b", "a\\b", "..", ""].iter().all(|&b| archive_entries("r", vec![f(b)], vec![]).is_err() && archive_entries("r", vec![], vec![f(b)]).is_err()));
    }

    fn read_tar(tar: &[u8]) -> Vec<(String, u8, u64, u64, Vec<u8>)> {
        let text = |f: &[u8]| String::from_utf8(f.iter().copied().take_while(|b| *b != 0).collect()).unwrap();
        let num = |f: &[u8]| u64::from_str_radix(text(f).trim(), 8).unwrap();
        let (mut at, mut found, mut pax_path, mut pax_time) = (0, Vec::new(), None, None);
        while tar[at..at + 512].iter().any(|b| *b != 0) {
            let h = &tar[at..at + 512];
            let sum: u64 = h.iter().enumerate().map(|(i, b)| if (148..156).contains(&i) { 32 } else { *b as u64 }).sum();
            assert_eq!((&h[257..265], num(&h[148..156]), num(&h[108..116]), num(&h[116..124])), (&b"ustar\x0000"[..], sum, 0, 0));
            let (name, prefix, size) = (text(&h[..100]), text(&h[345..500]), num(&h[124..136]) as usize);
            let data = tar[at + 512..at + 512 + size].to_vec();
            at += 512 + size.next_multiple_of(512);
            if h[156] == b'x' {
                assert!(name.starts_with("PaxHeaders/") && name.len() <= 100);
                let mut rest = String::from_utf8(data).unwrap();
                while !rest.is_empty() {
                    let len: usize = rest.split_once(' ').unwrap().0.parse().unwrap();
                    match rest[..len].split_once(' ').unwrap().1.strip_suffix('\n').unwrap().split_once('=').unwrap() {
                        ("path", v) => pax_path = Some(v.to_string()),
                        ("mtime", v) => pax_time = Some(v.parse().unwrap()),
                        (k, _) => panic!("unexpected PAX record {k}"),
                    }
                    rest = rest[len..].to_string();
                }
                continue;
            }
            let short = if prefix.is_empty() { name } else { format!("{prefix}/{name}") };
            let path = pax_path.take().inspect(|l: &String| assert!(l.starts_with(&short))).unwrap_or(short);
            found.push((path, h[156], num(&h[100..108]), pax_time.take().unwrap_or_else(|| num(&h[136..148])), data));
        }
        assert!(pax_path.is_none() && pax_time.is_none() && tar[at..].len() >= 1024 && tar[at..].iter().all(|b| *b == 0));
        found
    }

    fn read_zip(zip: &[u8]) -> Vec<(String, u32, Vec<u8>)> {
        let u16at = |at: usize| u16::from_le_bytes([zip[at], zip[at + 1]]) as usize;
        let u32at = |at: usize| u32::from_le_bytes(zip[at..at + 4].try_into().unwrap()) as usize;
        let end = zip.len() - 22;
        let (count, size, mut at) = (u16at(end + 10), u32at(end + 12), u32at(end + 16));
        assert_eq!((u32at(end), at + size), (0x0605_4b50, end));
        (0..count).map(|_| {
            let (method, crc, packed, len, nlen, attrs, local) = (u16at(at + 10), u32at(at + 16), u32at(at + 20), u32at(at + 24), u16at(at + 28), u32at(at + 38), u32at(at + 42));
            let name = String::from_utf8(zip[at + 46..at + 46 + nlen].to_vec()).unwrap();
            assert_eq!((u32at(at), u32at(local), &zip[local + 4..local + 26], &zip[local + 30..local + 30 + nlen]), (0x0201_4b50, 0x0403_4b50, &zip[at + 6..at + 28], name.as_bytes()));
            let body = &zip[local + 30 + nlen..local + 30 + nlen + packed];
            let data = if method == 8 { miniz_oxide::inflate::decompress_to_vec(body).unwrap() } else { body.to_vec() };
            assert_eq!((data.len(), crc32(&data) as usize), (len, crc));
            at += 46 + nlen;
            (name, (attrs >> 16) as u32, data)
        }).collect()
    }

    #[test]
    fn tar_gzip_and_zip_archives() {
        assert_eq!((crc32(b""), crc32(b"123456789"), civil_from_days(0), civil_from_days(19_782)), (0, 0xcbf4_3926, (1970, 1, 1), (2024, 2, 29)));
        let (t, d) = dos_time(DEFAULT_MTIME);
        assert_eq!(((d >> 9, d >> 5 & 15, d & 31), (t >> 11, t >> 5 & 63, (t & 31) * 2), dos_time(0), dos_time(4_359_916_800).1, dos_time(ZIP_LAST), dos_time(u64::MAX)),
            ((26, 7, 24), (1, 21, 28), (0, 1 << 5 | 1), 127 << 9 | 12 << 5 | 31, (23 << 11 | 59 << 5 | 29, 127 << 9 | 12 << 5 | 31), dos_time(ZIP_LAST)));

        let bin: Vec<u8> = (0..70_000u32).flat_map(|i| ((i % 251) * (i % 13)).to_le_bytes()).collect();
        let entry = |p: &str, data: Vec<u8>, mode: u32, dir: bool| Entry { path: p.into(), data, mode, dir };
        let entries = [entry("demo-1.0.0-x", vec![], 0o755, true), entry("demo-1.0.0-x/demo", bin, 0o755, false), entry("demo-1.0.0-x/README.md", b"# demo\n".to_vec(), 0o644, false), entry("demo-1.0.0-x/EMPTY", vec![], 0o644, false)];
        let gz = gzip(&tar(&entries, DEFAULT_MTIME).unwrap());
        let raw = miniz_oxide::inflate::decompress_to_vec(&gz[10..gz.len() - 8]).unwrap();
        assert!(gz.len() < entries[1].data.len() / 2 && gz == gzip(&tar(&entries, DEFAULT_MTIME).unwrap()) && gz.starts_with(&[0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 2, 255]));
        assert_eq!((&gz[gz.len() - 8..gz.len() - 4], &gz[gz.len() - 4..]), (&crc32(&raw).to_le_bytes()[..], &(raw.len() as u32).to_le_bytes()[..]));
        let tread = read_tar(&raw);
        assert!(tread[0] == (String::from("demo-1.0.0-x/"), b'5', 0o755, DEFAULT_MTIME, Vec::new()) && tread[1] == (String::from("demo-1.0.0-x/demo"), b'0', 0o755, DEFAULT_MTIME, entries[1].data.clone()));
        assert_eq!((tread[2].4.as_slice(), tread[3].4.as_slice()), (&b"# demo\n"[..], &b""[..]));
        let dir = TempDir::new("dist-archives");
        dir.write("a.tar.gz", &gz);
        if system(&dir.0, "tar", &["-xpzf", "a.tar.gz"]).is_some() {
            assert_eq!(fs::read(dir.0.join("demo-1.0.0-x/demo")).unwrap(), entries[1].data);
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = |n: &str| fs::metadata(dir.0.join("demo-1.0.0-x").join(n)).unwrap().permissions().mode() & 0o777;
                assert_eq!((mode("demo"), mode("README.md")), (0o755, 0o644));
            }
        }

        let plain = |p: &str| !tar(&[entry(p, vec![], 0o644, false)], 1).unwrap().chunks(512).any(|b| b[156] == b'x');
        let (n100, n101, d155, d156) = ("n".repeat(100), "n".repeat(101), "d".repeat(155), "d".repeat(156));
        assert!(plain(&n100) && plain(&format!("{d155}/{n100}")) && !plain(&n101) && !plain(&format!("{d156}/name")));
        assert_eq!((pax_record("path", "a"), pax_record("path", &"p".repeat(91)), cut("héllo", 2)), (b"9 path=a\n".to_vec(), format!("101 path={}\n", "p".repeat(91)).into_bytes(), "h"));
        let (long_name, deep, accents, long_dir) = (format!("demo-1.0.0-x/{}.md", "N".repeat(150)), format!("{}/{}/README", "a".repeat(120), "b".repeat(120)), format!("demo/{}", "é".repeat(60)), "D".repeat(130));
        let pax_tar = tar(&[entry(&long_name, b"long".to_vec(), 0o644, false), entry(&deep, b"deep".to_vec(), 0o644, false), entry(&accents, b"accents".to_vec(), 0o644, false), entry(&long_dir, vec![], 0o755, true)], DEFAULT_MTIME).unwrap();
        let long_dir_slash = format!("{long_dir}/");
        assert_eq!(read_tar(&pax_tar).iter().map(|e| e.0.as_str()).collect::<Vec<_>>(), [long_name.as_str(), deep.as_str(), accents.as_str(), long_dir_slash.as_str()]);
        dir.write("pax.tar.gz", gzip(&pax_tar));
        if system(&dir.0, "tar", &["-xzf", "pax.tar.gz"]).is_some() {
            assert!(fs::read(dir.0.join(&long_name)).unwrap() == b"long" && fs::read(dir.0.join(&deep)).unwrap() == b"deep" && dir.0.join(&long_dir).is_dir());
        }
        assert_eq!(tar(&entries, USTAR_MAX_TIME).unwrap().len(), tar(&entries, 1).unwrap().len());
        for late in [1u64 << 33, u64::MAX] {
            let late_tar = tar(&entries, late).unwrap();
            assert!(read_tar(&late_tar).iter().all(|e| e.3 == late) && late_tar.chunks(512).filter(|b| &b[257..265] == b"ustar\x0000").all(|b| u64::from_str_radix(std::str::from_utf8(&b[136..147]).unwrap(), 8).unwrap() == USTAR_MAX_TIME));
        }

        let zarch = zip(&entries, DEFAULT_MTIME).unwrap();
        let zread = read_zip(&zarch);
        assert!(zarch.len() < entries[1].data.len() / 2 && zarch == zip(&entries, DEFAULT_MTIME).unwrap());
        assert!(zread[0] == (String::from("demo-1.0.0-x/"), 0o040_755, Vec::new()) && zread[1] == (String::from("demo-1.0.0-x/demo"), 0o100_755, entries[1].data.clone()) && zread[2] == (String::from("demo-1.0.0-x/README.md"), 0o100_644, b"# demo\n".to_vec()));
        dir.write("z/a.zip", &zarch);
        if system(&dir.0.join("z"), "unzip", &["-q", "a.zip"]).is_some() {
            assert_eq!(fs::read(dir.0.join("z/demo-1.0.0-x/demo")).unwrap(), entries[1].data);
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                assert_eq!(fs::metadata(dir.0.join("z/demo-1.0.0-x/demo")).unwrap().permissions().mode() & 0o777, 0o755);
            }
        }
        assert!(zip32(0xFFFF_FFFE, "x") == Ok(0xFFFF_FFFE) && zip32(0xFFFF_FFFF, "big").unwrap_err().contains("ZIP64") && zip_count(0xFFFF).unwrap_err().contains("ZIP64"));
        let mut many: Vec<Entry> = (0..0xFFFE).map(|i| entry(&format!("f{i}"), vec![], 0o644, false)).collect();
        assert_eq!(read_zip(&zip(&many, DEFAULT_MTIME).unwrap()).len(), 0xFFFE);
        many.push(entry("one-more", vec![], 0o644, false));
        assert!(zip(&many, DEFAULT_MTIME).unwrap_err().contains("65535 files") && read_tar(&tar(&many, DEFAULT_MTIME).unwrap()).len() == 0xFFFF);
    }

    #[test]
    fn publish_checksums_sidecars_and_locking() {
        let dir = TempDir::new("dist-publish");
        let (sc_dir, l_dir) = (dir.0.join("sc"), dir.0.join("lock"));
        fs::create_dir_all(&l_dir).unwrap();
        let pack = |n: &str, d: &[u8]| [Packed { name: n.into(), data: d.to_vec(), executable: false }];
        let sc = || fs::read_to_string(sc_dir.join("a.tar.gz.sha256")).ok();
        publish(&sc_dir, &pack("b.tar.gz", b"second"), false).unwrap();
        publish(&sc_dir, &pack("a.tar.gz", b"one"), false).unwrap();
        assert_eq!((sc(), fs::read_to_string(sc_dir.join("SHA256SUMS")).unwrap()), (None, format!("{}  a.tar.gz\n{}  b.tar.gz\n", sha256::hex_of(b"one"), sha256::hex_of(b"second"))));
        fs::remove_file(sc_dir.join("b.tar.gz")).unwrap();
        publish(&sc_dir, &pack("a.tar.gz", b"two"), true).unwrap();
        assert_eq!(sc(), Some(format!("{}  a.tar.gz\n", sha256::hex_of(b"two"))));
        publish(&sc_dir, &pack("a.tar.gz", b"three"), false).unwrap();
        assert_eq!((sc(), fs::read_to_string(sc_dir.join("SHA256SUMS")).unwrap()), (Some(format!("{}  a.tar.gz\n", sha256::hex_of(b"three"))), format!("{}  a.tar.gz\n", sha256::hex_of(b"three"))));
        publish(&sc_dir, &pack("b.zip", b"b"), false).unwrap();
        assert_eq!(dir_names(&sc_dir).into_iter().filter(|n| cfg!(unix) || n != ".SHA256SUMS.lock").collect::<Vec<_>>(), ["SHA256SUMS", "a.tar.gz", "a.tar.gz.sha256", "b.zip"]);
        assert!(publish(&sc_dir, &[Packed { name: "x".into(), data: b"1".to_vec(), executable: false }, Packed { name: "x.sha256".into(), data: b"2".to_vec(), executable: false }], true).unwrap_err().contains("collides"));
        let hex64 = "ab".repeat(32);
        assert!(parse_sum_line(&format!("{hex64} *x.zip")) == Some((hex64.as_str(), "x.zip")) && parse_sum_line("abc  x.zip").is_none() && parse_sum_line(&format!("{}  ", "zz".repeat(32))).is_none());

        #[cfg(unix)]
        {
            use std::os::unix::fs::{PermissionsExt, symlink};
            let out = dir.0.join("atomic");
            fs::create_dir_all(&out).unwrap();
            let victim = dir.write("victim", "untouched");
            for planted in [".a.zip.partial", "a.zip", "SHA256SUMS", "a.zip.sha256"] { symlink(&victim, out.join(planted)).unwrap(); }
            let arts = publish(&out, &[Packed { name: "a.zip".into(), data: b"archive".to_vec(), executable: false }, Packed { name: "tool".into(), data: b"binary".to_vec(), executable: true }], true).unwrap();
            assert!(fs::read_to_string(&victim).unwrap() == "untouched" && arts[0].sha256 == sha256::hex_of(b"archive"));
            assert!(["a.zip", "SHA256SUMS", "a.zip.sha256"].iter().all(|&f| fs::symlink_metadata(out.join(f)).unwrap().is_file()));
            assert_eq!((fs::metadata(out.join("tool")).unwrap().permissions().mode() & 0o777, fs::metadata(out.join("a.zip")).unwrap().permissions().mode() & 0o111), (0o755, 0));
            fs::create_dir(out.join("b.zip")).unwrap();
            assert!(publish(&out, &[Packed { name: "c.zip".into(), data: b"c".to_vec(), executable: false }, Packed { name: "b.zip".into(), data: b"b".to_vec(), executable: false }], false).unwrap_err().contains("b.zip"));
            assert!(fs::read_to_string(out.join("SHA256SUMS")).unwrap().contains(&format!("{}  c.zip\n", sha256::hex_of(b"c"))));
        }

        use std::sync::atomic::{AtomicBool, Ordering};
        let (lock, entered) = (OutLock::acquire(&l_dir).unwrap(), AtomicBool::new(false));
        std::thread::scope(|s| {
            let w = s.spawn(|| { let _l = OutLock::acquire(&l_dir).unwrap(); entered.store(true, Ordering::SeqCst); });
            std::thread::sleep(std::time::Duration::from_millis(120));
            assert!(!entered.load(Ordering::SeqCst));
            drop(lock);
            w.join().unwrap();
        });
        assert!(entered.load(Ordering::SeqCst));
        std::thread::scope(|s| {
            for run in 0..8 {
                let d = &l_dir;
                s.spawn(move || { for i in 0..6 { let n = format!("r{run}-{i}.zip"); publish(d, &[Packed { name: n.clone(), data: n.into_bytes(), executable: false }], false).unwrap(); } });
            }
        });
        let text = fs::read_to_string(l_dir.join("SHA256SUMS")).unwrap();
        assert!(text.lines().count() == 48 && text.lines().all(|l| parse_sum_line(l).is_some_and(|(h, n)| h == sha256::hex_of(n.as_bytes()))));
        #[cfg(unix)]
        {
            assert_eq!(dir_names(&l_dir).len(), 49);
            std::os::unix::fs::symlink(l_dir.join("elsewhere"), l_dir.join(".SHA256SUMS.lock")).unwrap();
            assert!(OutLock::acquire(&l_dir).unwrap_err().contains(".SHA256SUMS.lock: not a file") && !l_dir.join("elsewhere").exists());
        }
    }

    #[test]
    fn cargo_messages_summary_and_cross() {
        let dir = TempDir::new("dist-messages");
        let (manifest, dep) = (dir.write("Cargo.toml", ""), dir.write("dep/Cargo.toml", ""));
        let art = |m: &Path, ks: &[&str], n: &str, fs: &[&str], exe: Option<&str>| json!({ "reason": "compiler-artifact", "manifest_path": m, "target": { "kind": ks, "crate_types": ks, "name": n }, "filenames": fs, "executable": exe }).to_string();
        let (bin, lib) = (|n: &str| Product { name: n.into(), kind: Kind::Bin, optional: false }, |n: &str| Product { name: n.into(), kind: Kind::Cdylib, optional: false });
        let msgs = [
            art(&dep, &["bin"], "alpha", &["/t/dep/alpha"], Some("/t/dep/alpha")), art(&manifest, &["lib"], "demo", &["/t/libdemo.rlib"], None),
            art(&manifest, &["cdylib"], "demo-core", &["/t/demo_core.wasm"], None), art(&manifest, &["bin"], "zeta", &["/t/zeta"], Some("/t/zeta")),
            art(&manifest, &["bin"], "alpha", &["/t/alpha", "/t/alpha.dSYM"], Some("/t/alpha")), String::from("not json \"compiler-artifact\""),
        ].join("\n");
        let built = |ps: &[Product]| built_products(&msgs, &manifest, ps, "").map(|b| b.into_iter().map(|(_, p)| p).collect::<Vec<_>>());
        assert!(built(&[bin("zeta"), bin("alpha")]).unwrap() == [PathBuf::from("/t/zeta"), PathBuf::from("/t/alpha")] && built(&[lib("demo_core")]).unwrap() == [PathBuf::from("/t/demo_core.wasm")]);
        assert_eq!(built_products(&msgs, &manifest, &[Product { name: "gamma".into(), kind: Kind::Bin, optional: true }, bin("alpha")], "").unwrap(), [(1usize, PathBuf::from("/t/alpha"))]);
        assert!(built(&[bin("alpha"), bin("beta")]).unwrap_err().contains("no binary `beta`"));
        assert!(built_products(&format!("{msgs}\n{}", art(&manifest, &["bin"], "alpha", &["/t/other/alpha"], Some("/t/other/alpha"))), &manifest, &[bin("alpha")], "").unwrap_err().contains("more than once"));
        assert_eq!(built_products(&format!("{msgs}\n{}", art(&manifest, &["bin"], "alpha", &["/t/alpha"], Some("/t/alpha"))), &manifest, &[bin("alpha")], "").unwrap(), [(0usize, PathBuf::from("/t/alpha"))]);

        let wasm_msgs = [art(&manifest, &["cdylib", "rlib"], "engine", &["/t/deps/engine.wasm", "/t/libengine.rlib"], None), art(&manifest, &["bin"], "engine", &["/t/engine.wasm"], Some("/t/engine.wasm"))].join("\n");
        assert!(built_products(&wasm_msgs, &manifest, &[bin("engine")], ".wasm").unwrap() == [(0usize, PathBuf::from("/t/engine.wasm"))] && built_products(&wasm_msgs, &manifest, &[lib("engine")], ".wasm").unwrap() == [(0usize, PathBuf::from("/t/deps/engine.wasm"))]);
        let unnamed = art(&manifest, &["bin"], "engine", &["/t/engine.wasm", "/t/engine.d"], None);
        assert!(built_products(&unnamed, &manifest, &[bin("engine")], ".wasm").unwrap() == [(0usize, PathBuf::from("/t/engine.wasm"))] && built_products(&unnamed, &manifest, &[lib("engine")], ".wasm").unwrap_err().contains("no library `engine`"));

        let p = plan(&["--targets", "macos-arm64,windows-x64"], &Project { name: "demo".into(), version: "1.0.0".into(), bins: strings(&["demo"]), ..Default::default() }).unwrap();
        let outcomes = [
            Outcome { secs: 1.26, result: Ok(vec![Artifact { name: "demo-1.0.0-aarch64-apple-darwin.tar.gz".into(), path: "/work/dist/x".into(), size: 312_400, sha256: "9f86d081884c7d65".repeat(4) }]) },
            Outcome { secs: 12.0, result: Err("build failed (exit code 101)".into()) },
        ];
        assert_eq!(summary_table(&p, &outcomes), [
            "  target                  artifact                                    size  sha256         time  status",
            "  aarch64-apple-darwin    demo-1.0.0-aarch64-apple-darwin.tar.gz  312.4 kB  9f86d081884c   1.3s  ok",
            "  x86_64-pc-windows-msvc  -                                              -  -             12.0s  FAILED: build failed (exit code 101)", "",
        ].join("\n"));
        let j = result_json(&p, &outcomes, Some(Path::new("/work/dist/SHA256SUMS")));
        assert_eq!((&j["ok"], &j["checksums"], &j["targets"][0]["status"], &j["targets"][0]["build_secs"], &j["targets"][1]["status"]), (&json!(false), &json!("/work/dist/SHA256SUMS"), &json!("ok"), &json!(1.26), &json!("failed")));

        let r = Resolver { host: &|| ARM_MAC.to_string(), known: &known };
        let cross = |args: &[&str]| cross_args(&strings(args), &r).map(|c| c.map(|a| a.join(" ")));
        for (args, want) in [
            (&["linux-musl"][..], Some("build --target aarch64-unknown-linux-musl")), (&["--target=windows-x64"][..], Some("build --target x86_64-pc-windows-msvc")),
            (&["linux-x64", "test", "--release", "--", "--nocapture"][..], Some("test --target x86_64-unknown-linux-musl --release -- --nocapture")),
            (&["--target", "wasi", "check", "-p", "app"][..], Some("check --target wasm32-wasip1 -p app")), (&["+nightly", "macos-x64", "run"][..], Some("+nightly run --target x86_64-apple-darwin")),
            (&["wasi", "run", "--", "--target", "x"][..], Some("run --target wasm32-wasip1 -- --target x")), (&["HOST", "--target=wasi", "test"][..], Some("test --target aarch64-apple-darwin --target wasm32-wasip1")),
            (&["macos-arm64,linux-x64", "--target", "wasi"][..], Some("build --target aarch64-apple-darwin --target x86_64-unknown-linux-musl --target wasm32-wasip1")),
            (&["test", "--target", "macos-arm64,linux-x64"][..], Some("test --target aarch64-apple-darwin --target x86_64-unknown-linux-musl")),
            (&["macos-arm64,check", "--target", "wasi"][..], Some("macos-arm64,check --target wasm32-wasip1")),
            (&[][..], None), (&["--targets", "all-desktop", "--dry-run"][..], None), (&["--dry-run", "--", "--target", "x"][..], None),
        ] {
            assert_eq!(cross(args).unwrap().as_deref(), want, "{args:?}");
        }
        assert!([(&["build"][..], "unknown target `build`"), (&["--target", "plan9"][..], "unknown target `plan9`"), (&["--target"][..], "missing value"), (&["--target", "--release"][..], "missing value")].into_iter().all(|(a, n)| cross(a).unwrap_err().contains(n)));
    }
}
