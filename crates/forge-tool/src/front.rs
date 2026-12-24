//! `forge <cargo command>`: Cargo front-end with the Forge backend and shared build store.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{self, Read, Write};
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime};

use serde_json::Value;
use crate::hash::{self, Hasher};
use crate::power::{self, Budget, Host, JobSettings, Jobs, Machine, Mode};
use crate::scheduler;
use crate::store::{self, GcOpts, Store, human, parse_size};
use crate::wrapper::{ConfigScope, FORGE_TARGETS, HOST_TARGET};

#[cfg(not(any(windows, target_os = "linux")))]
pub(crate) const PLUGIN: &str = "librustc_codegen_forge.dylib";
#[cfg(target_os = "linux")]
pub(crate) const PLUGIN: &str = "librustc_codegen_forge.so";
#[cfg(windows)]
pub(crate) const PLUGIN: &str = "rustc_codegen_forge.dll";

/// Whether Forge can compile host proc-macros on this host.
const HOST_MACRO_HOST: bool = cfg!(any(
    all(target_os = "macos", any(target_arch = "aarch64", target_arch = "x86_64")),
    all(target_os = "linux", target_env = "gnu", any(target_arch = "aarch64", target_arch = "x86_64")),
));

pub(crate) fn plugin_file_name(os: &str) -> &'static str {
    match os {
        "windows" => "rustc_codegen_forge.dll",
        "macos" | "ios" => "librustc_codegen_forge.dylib",
        _ => "librustc_codegen_forge.so",
    }
}

/// How `forge` treats a Cargo subcommand.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// Target codegen: Forge backend + store.
    Codegen,
    /// Test/bench harnesses: Forge backend + store, always unwinding.
    Tests,
    /// No target codegen (`check`, `clippy`, `doc`, `fix`, `package`, `publish`).
    Check,
    /// Passed through to Cargo untouched.
    Plain,
}

pub fn kind_of(subcommand: &str) -> Kind {
    match subcommand {
        "build" | "b" | "run" | "r" | "rustc" | "install" => Kind::Codegen,
        "test" | "t" | "bench" => Kind::Tests,
        "check" | "c" | "clippy" | "doc" | "d" | "rustdoc" | "fix" | "package" | "publish" => Kind::Check,
        _ => Kind::Plain,
    }
}

pub(crate) fn is_frontend_check(subcommand: Option<&str>) -> bool {
    matches!(subcommand, Some("check" | "c" | "clippy" | "doc" | "d" | "rustdoc" | "fix"))
}

/// Global options affecting Cargo configuration discovery.
#[derive(Debug, Default, PartialEq, Eq, Clone)]
pub struct ConfigArgs {
    pub(crate) overrides: Vec<String>,
    pub(crate) directory: Option<PathBuf>,
    unstable: Vec<String>,
}

/// Cargo command line split into `forge` flags and arguments forwarded to Cargo.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct CargoArgs {
    pub toolchain: Option<String>,
    pub subcommand: Option<String>,
    pub cargo: Vec<String>,
    pub llvm: bool,
    pub unwind: bool,
    pub no_store: bool,
    pub host_macros: Option<bool>,
    pub no_llvm_fallback: bool,
    pub explain_misses: bool,
    pub quiet: bool,
    pub offline: bool,
    pub profile: String,
    pub targets: Vec<String>,
    pub power: Option<String>,
    pub jobs: Option<String>,
    pub subcommand_at: usize,
    pub config_args: ConfigArgs,
    pub project: Option<PathBuf>,
    pub timings_log: Option<PathBuf>,
}

fn flag_value(args: &[String], a: &str, flag: &str, i: &mut usize) -> Option<String> {
    if let Some(v) = a.strip_prefix(flag).and_then(|r| r.strip_prefix('=')) {
        return Some(v.to_string());
    }
    if flag.len() == 2 && let Some(v) = a.strip_prefix(flag).filter(|v| !v.is_empty()) {
        return Some(v.to_string());
    }
    if a == flag {
        let v = args.get(*i).cloned();
        *i += v.is_some() as usize;
        return v;
    }
    None
}

fn expand_short_options(args: &[String]) -> Vec<String> {
    crate::util::expand_short_options(args, &['v', 'q', 'r'], &['j', 'Z', 'C', 'm'])
}

pub fn parse_cargo_args(args: &[String]) -> CargoArgs {
    let mut out = CargoArgs { profile: "dev".into(), ..CargoArgs::default() };
    let mut args = args;
    let mut install_path = None;
    if let Some(t) = args.first().and_then(|a| a.strip_prefix('+')).filter(|t| !t.is_empty()) {
        out.toolchain = Some(t.to_string());
        args = &args[1..];
    }
    let expanded = expand_short_options(args);
    let args = expanded.as_slice();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        i += 1;
        if a == "--" {
            out.cargo.push(a.to_string());
            out.cargo.extend(args[i..].iter().cloned());
            break;
        }
        let value_of = |flag: &str, i: &mut usize| flag_value(args, a, flag, i);
        match a {
            "--llvm" => out.llvm = true,
            "--unwind" => out.unwind = true,
            "--no-store" => out.no_store = true,
            "--host-macros" => out.host_macros = Some(true),
            "--no-host-macros" => out.host_macros = Some(false),
            "--no-llvm-fallback" => out.no_llvm_fallback = true,
            "--explain-misses" => out.explain_misses = true,
            "--power" => {
                out.power = Some(args.get(i).cloned().unwrap_or_default());
                i += 1;
            }
            _ if a.starts_with("--power=") => out.power = a.strip_prefix("--power=").map(str::to_string),
            _ => {
                let before = i;
                if let Some(v) = value_of("--config", &mut i) {
                    out.config_args.overrides.push(v);
                } else if let Some(v) = value_of("-C", &mut i) {
                    out.config_args.directory = Some(v.into());
                } else if let Some(v) = value_of("-Z", &mut i) {
                    out.config_args.unstable.push(v);
                } else if out.subcommand.is_none() {
                    if matches!(a, "--color" | "--explain") {
                        i += 1;
                    } else if !a.starts_with('-') {
                        out.subcommand = Some(a.to_string());
                        out.subcommand_at = out.cargo.len();
                    }
                } else if a == "--release" || a == "-r" {
                    out.profile = "release".into();
                } else if let Some(p) = value_of("--profile", &mut i) {
                    out.profile = p;
                } else if let Some(t) = value_of("--target", &mut i) {
                    out.targets.push(t);
                } else if let Some(j) = value_of("--jobs", &mut i).or_else(|| value_of("-j", &mut i)) {
                    out.jobs = Some(j);
                } else if let Some(m) = value_of("--manifest-path", &mut i).or_else(|| value_of("-m", &mut i)) {
                    out.project = Path::new(&m).parent().map(Path::to_path_buf);
                } else if let Some(p) = value_of("--path", &mut i) {
                    install_path = Some(PathBuf::from(p));
                }
                if a == "-q" || a == "--quiet" { out.quiet = true; }
                if a == "--offline" || a == "--frozen" { out.offline = true; }
                out.cargo.push(a.to_string());
                out.cargo.extend(args[before..i.min(args.len())].iter().cloned());
            }
        }
    }
    match out.subcommand.as_deref() {
        Some("install") => {
            if out.profile == "dev" { out.profile = "release".into(); }
            if out.cargo.iter().any(|a| a == "--debug") { out.profile = "dev".into(); }
            out.project = install_path;
        }
        Some("bench") if out.profile == "dev" => out.profile = "bench".into(),
        _ => {}
    }
    out
}

#[derive(Default)]
struct Profile<'a> {
    panic: Option<&'a str>,
    lto: Option<&'a str>,
    rustflags: Option<Vec<String>>,
    release: bool,
    optimized: Option<bool>,
    eager_crates: Vec<String>,
    eager_all: bool,
}

fn profile_opt_level_nonzero(table: &toml_edit::Item) -> bool {
    let Some(opt) = table.get("opt-level") else { return false };
    opt.as_integer().map_or_else(|| opt.as_str().is_some_and(|s| s != "0"), |n| n != 0)
}

fn profile_package_name(spec: &str) -> &str {
    if let Some((before_hash, fragment)) = spec.split_once('#') {
        let frag = fragment.split(['@', ':']).next().unwrap_or("");
        if !frag.is_empty() && !frag.as_bytes()[0].is_ascii_digit() {
            return frag;
        }
        let stem = before_hash.rsplit('/').next().unwrap_or(before_hash);
        return stem.split(['@', ':', '?']).next().unwrap_or(stem);
    }
    let pkg = spec.rsplit('/').next().unwrap_or(spec);
    pkg.split(['@', ':']).next().unwrap_or(pkg)
}

fn is_deferred_target(t: &str) -> bool {
    t.contains("-apple-")
        || (t.starts_with("x86_64-") && t.contains("-windows-"))
        || ((t.starts_with("x86_64-") || t.starts_with("aarch64-"))
            && (t.ends_with("-linux-gnu") || t.ends_with("-linux-musl")))
}

fn profile_settings<'a>(manifest: Option<&'a toml_edit::Document<impl AsRef<str>>>, name: &'a str) -> Profile<'a> {
    let profiles = manifest.and_then(|doc| doc.get("profile"));
    let mut settings = Profile::default();
    let mut next = Some(name);
    let mut seen_profiles = HashSet::new();
    let mut seen_star = false;
    let mut seen_pkgs: HashSet<&str> = HashSet::new();
    while let Some(name) = next {
        let profile = profiles.and_then(|p| p.get(name));
        next = profile.and_then(|p| p.get("inherits")).and_then(|v| v.as_str()).or(match name {
            "bench" => Some("release"),
            "test" => Some("dev"),
            _ => None,
        });
        if next.is_some() && !seen_profiles.insert(name) {
            break;
        }
        settings.release = name == "release";
        let Some(profile) = profile else { continue };
        settings.panic = settings.panic.or_else(|| profile.get("panic").and_then(|v| v.as_str()));
        settings.lto = settings.lto.or_else(|| {
            let lto = profile.get("lto")?;
            lto.as_str().or_else(|| lto.as_bool().map(|b| if b { "true" } else { "false" }))
        });
        settings.rustflags = settings.rustflags.or_else(|| profile.get("rustflags").and_then(toml_rustflags));
        settings.optimized = settings.optimized.or_else(|| profile.get("opt-level").map(|_| profile_opt_level_nonzero(profile)));
        if let Some(pkgs) = profile.get("package").and_then(|p| p.as_table()) {
            for (spec, item) in pkgs.iter() {
                if item.get("opt-level").is_none() { continue; }
                let nonzero = profile_opt_level_nonzero(item);
                if spec == "*" {
                    if !seen_star {
                        seen_star = true;
                        settings.eager_all = nonzero;
                    }
                } else {
                    let pkg = profile_package_name(spec);
                    if !pkg.is_empty() && seen_pkgs.insert(pkg) && nonzero {
                        settings.eager_crates.push(pkg.to_owned());
                    }
                }
            }
        }
    }
    settings.eager_crates.sort();
    settings.eager_crates.dedup();
    settings
}

fn invocation_dir_from(directory: Option<&Path>) -> PathBuf {
    let mut dir = std::env::current_dir().unwrap_or_default();
    if let Some(d) = directory {
        dir.push(d);
    }
    fs::canonicalize(&dir).unwrap_or(dir)
}

pub(crate) fn invocation_dir(parsed: &CargoArgs) -> PathBuf {
    invocation_dir_from(parsed.config_args.directory.as_deref())
}

fn cargo_home_for<P: AsRef<Path>>(cwd: &Path, env: impl Fn(&str) -> Option<P>) -> PathBuf {
    env("CARGO_HOME").map(|p| cwd.join(p)).unwrap_or_else(|| home().join(".cargo"))
}

/// Cargo config directories applying to `cwd`, nearest first (`.cargo` ancestors + `cargo_home`).
fn cargo_config_dirs(cwd: &Path, cargo_home: &Path) -> Vec<PathBuf> {
    cwd.ancestors().map(|d| d.join(".cargo")).chain(std::iter::once(cargo_home.to_path_buf())).collect()
}

/// Reads Cargo config files applicable to `cwd` in lowest-to-highest precedence order (`config` > `config.toml`).
fn read_cargo_config_texts(cwd: &Path, cargo_home: &Path) -> Vec<(PathBuf, String)> {
    cargo_config_dirs(cwd, cargo_home)
        .into_iter()
        .rev()
        .filter_map(|dir| {
            let path = config_file(&dir);
            fs::read_to_string(&path).ok().map(|text| (path, text))
        })
        .collect()
}

fn read_config_toml(dir: &Path) -> Result<Option<(PathBuf, toml_edit::Document<String>)>, (PathBuf, String)> {
    let path = config_file(dir);
    let text = match fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err((path, e.to_string())),
    };
    match toml_edit::Document::parse(text) {
        Ok(doc) => Ok(Some((path, doc))),
        Err(e) => Err((path, e.to_string())),
    }
}

fn cargo_config_mentions_from(cwd: &Path, needles: &[&str]) -> bool {
    let cargo_home = cargo_home_for(cwd, |k| std::env::var_os(k));
    read_cargo_config_texts(cwd, &cargo_home).iter().any(|(_, t)| needles.iter().any(|n| t.contains(n)))
}

fn flags_select_panic_unwind<'a>(tokens: impl IntoIterator<Item = &'a str>) -> bool {
    let mut explicit_panic = None;
    let mut iter = tokens.into_iter();
    while let Some(arg) = iter.next() {
        let codegen = match arg {
            "-C" | "--codegen" => iter.next(),
            _ => arg.strip_prefix("-C").or_else(|| arg.strip_prefix("--codegen=")),
        };
        if let Some(value) = codegen.and_then(|o| o.strip_prefix("panic=")) {
            explicit_panic = Some(value);
        }
    }
    explicit_panic.is_some_and(|v| !crate::wrapper::is_panic_abort(v))
}

fn toml_rustflags(item: &toml_edit::Item) -> Option<Vec<String>> {
    if let Some(s) = item.as_str() {
        return Some(s.split_whitespace().map(str::to_owned).collect());
    }
    item.as_array().map(|arr| arr.iter().filter_map(|e| e.as_str().map(str::to_owned)).collect())
}

/// Reads Cargo config documents for `cwd` and `--config` overrides, lowest-to-highest precedence.
fn cargo_config_docs(cwd: &Path, overrides: &[String], cargo_home: &Path) -> Vec<toml_edit::Document<String>> {
    let mut docs: Vec<_> = read_cargo_config_texts(cwd, cargo_home)
        .into_iter()
        .filter_map(|(_, text)| toml_edit::Document::parse(text).ok())
        .collect();
    for spec in overrides {
        let path = cwd.join(spec);
        let text = if !spec.contains('=') && path.is_file() { fs::read_to_string(path).ok() } else { Some(spec.clone()) };
        if let Some(doc) = text.and_then(|t| toml_edit::Document::parse(t).ok()) {
            docs.push(doc);
        }
    }
    docs
}

/// Visits per-target and `[build]` rustflags sources in Cargo precedence order (when `CARGO_ENCODED_RUSTFLAGS` / `RUSTFLAGS` are unset).
fn visit_target_and_build_rustflags(
    targets: &[&str],
    docs: &[toml_edit::Document<String>],
    env: &impl Fn(&str) -> Option<String>,
    matches_target: impl Fn(&str, &str) -> bool,
    mut inspect: impl FnMut(&[&str]),
) {
    let build_env = env("CARGO_BUILD_RUSTFLAGS");
    let build_cfg = docs.iter().rev().find_map(|d| d.get("build")?.get("rustflags").and_then(toml_rustflags));
    for &target in targets {
        let var = format!("CARGO_TARGET_{}_RUSTFLAGS", target.to_uppercase().replace(['-', '.'], "_"));
        if let Some(val) = env(&var) {
            let toks: Vec<&str> = val.split_whitespace().collect();
            inspect(&toks);
            continue;
        }
        let mut tflags = Vec::new();
        for doc in docs {
            let Some(table) = doc.get("target").and_then(|t| t.as_table_like()) else { continue };
            for (k, item) in table.iter() {
                if matches_target(k, target) && let Some(f) = item.get("rustflags").and_then(toml_rustflags) {
                    tflags.extend(f);
                }
            }
        }
        if !tflags.is_empty() {
            let toks: Vec<&str> = tflags.iter().map(String::as_str).collect();
            inspect(&toks);
        } else if let Some(val) = &build_env {
            let toks: Vec<&str> = val.split_whitespace().collect();
            inspect(&toks);
        } else if let Some(flags) = &build_cfg {
            let toks: Vec<&str> = flags.iter().map(String::as_str).collect();
            inspect(&toks);
        }
    }
}

/// Whether any `wasm32-*` target explicitly receives `-C panic=unwind` via rustflags.
fn wasm_panic_unwind_with(cwd: &Path, overrides: &[String], targets: &[String], env: impl Fn(&str) -> Option<String>) -> bool {
    let wasm: Vec<&str> = targets.iter().map(String::as_str).filter(|t| crate::wrapper::is_wasm32(t)).collect();
    if wasm.is_empty() { return false; }
    if let Some(val) = env("CARGO_ENCODED_RUSTFLAGS") { return flags_select_panic_unwind(val.split('\x1f')); }
    if let Some(val) = env("RUSTFLAGS") { return flags_select_panic_unwind(val.split_whitespace()); }
    let docs = cargo_config_docs(cwd, overrides, &cargo_home_for(cwd, &env));
    let mut unwind = false;
    visit_target_and_build_rustflags(
        &wasm,
        &docs,
        &env,
        |key, target| key == target || (key.starts_with("cfg(") && (key.contains("wasm") || key == "cfg(all())")),
        |toks| if flags_select_panic_unwind(toks.iter().copied()) { unwind = true; },
    );
    unwind
}

fn wasm_panic_unwind(cwd: &Path, overrides: &[String], targets: &[String]) -> bool {
    wasm_panic_unwind_with(cwd, overrides, targets, |name| std::env::var(name).ok())
}

fn mentions_wasm_exception_handling(flags: &str) -> bool {
    flags.contains("+exception-handling") || flags.contains("bleeding-edge")
}

fn wasm_exception_handling_possible(cwd: &Path, cargo: &[String]) -> bool {
    std::env::vars_os().any(|(name, value)| {
        name.to_str().is_some_and(|n| n.ends_with("RUSTFLAGS")) && value.to_str().is_some_and(mentions_wasm_exception_handling)
    }) || cargo.iter().any(|arg| mentions_wasm_exception_handling(arg))
        || cargo_config_mentions_from(cwd, &["+exception-handling", "bleeding-edge"])
}

pub fn cargo_config_mentions(needles: &[&str]) -> bool {
    cargo_config_mentions_from(&std::env::current_dir().unwrap_or_default(), needles)
}

#[derive(Debug, PartialEq, Eq)]
struct ReplacedWrapper {
    source: &'static str,
    value: String,
}

fn read_rustc_wrapper(
    dirs: impl IntoIterator<Item = PathBuf>,
    env_wrapper: Option<&OsStr>,
    env_build_wrapper: Option<&OsStr>,
) -> Result<Option<ReplacedWrapper>, ()> {
    for (source, val) in [("RUSTC_WRAPPER", env_wrapper), ("CARGO_BUILD_RUSTC_WRAPPER", env_build_wrapper)] {
        if let Some(v) = val {
            let s = v.to_string_lossy();
            return Ok((!s.is_empty()).then(|| ReplacedWrapper { source, value: s.into_owned() }));
        }
    }
    for dir in dirs {
        let Some((_, doc)) = read_config_toml(&dir).map_err(|_| ())? else { continue };
        if let Some(wrapper) = doc.get("build").and_then(|b| b.get("rustc-wrapper")) {
            let s = wrapper.as_str().ok_or(())?;
            return Ok((!s.is_empty()).then(|| ReplacedWrapper { source: "build.rustc-wrapper", value: s.to_owned() }));
        }
        if doc.contains_key("include") { return Err(()); }
    }
    Ok(None)
}

fn configured_rustc_wrapper(args: &CargoArgs, tc: &Toolchain) -> Option<ReplacedWrapper> {
    if let Some(val) = std::env::var_os("RUSTC_WRAPPER") {
        let s = val.to_string_lossy();
        return (!s.is_empty()).then(|| ReplacedWrapper { source: "RUSTC_WRAPPER", value: s.into_owned() });
    }
    let place = ConfigPlace::of(args).ok()?;
    let query = || match query_config(tc, &args.config_args, &place, "build.rustc-wrapper") {
        Ok(Some(Value::String(s))) if !s.is_empty() => Some(ReplacedWrapper { source: "build.rustc-wrapper", value: s }),
        _ => None,
    };
    if !args.config_args.overrides.is_empty() { return query(); }
    read_rustc_wrapper(place.dirs(), None, std::env::var_os("CARGO_BUILD_RUSTC_WRAPPER").as_deref()).unwrap_or_else(|()| query())
}

fn wrapper_override_note(replaced: &ReplacedWrapper, no_store: bool, store_root: &Path, native_cache_root: Option<&Path>) -> String {
    if no_store {
        format!("replacing {}={} for this build", replaced.source, replaced.value)
    } else if let Some(native) = native_cache_root {
        format!("replacing {}={} for this build (first build populates {} and {})", replaced.source, replaced.value, store_root.display(), native.display())
    } else {
        format!("replacing {}={} for this build (first build populates {})", replaced.source, replaced.value, store_root.display())
    }
}

fn config_jobs(args: &CargoArgs, tc: &Toolchain) -> Option<String> {
    let unknown = || Some("?".to_string());
    let Ok(place) = ConfigPlace::of(args) else { return unknown() };
    let query = || match query_config(tc, &args.config_args, &place, "build.jobs") {
        Ok(Some(Value::Number(n))) => Some(n.to_string()),
        Ok(Some(Value::String(jobs))) => Some(jobs),
        Ok(None) => None,
        _ => unknown(),
    };
    if !args.config_args.overrides.is_empty() { return query(); }
    if let Some(jobs) = std::env::var("CARGO_BUILD_JOBS").ok().filter(|v| !v.trim().is_empty()) {
        return Some(jobs);
    }
    for dir in place.dirs() {
        let Ok(opt) = read_config_toml(&dir) else { return query() };
        let Some((_, doc)) = opt else { continue };
        if let Some(jobs) = doc.get("build").and_then(|b| b.get("jobs")) {
            return jobs.as_integer().map(|n| n.to_string()).or_else(|| jobs.as_str().map(str::to_string)).or_else(query);
        }
        if doc.contains_key("include") { return query(); }
    }
    None
}

fn power_plan(parsed: &CargoArgs, tc: &Toolchain) -> Result<(Budget, Jobs), String> {
    let var = |name: &str| std::env::var(name).ok();
    let mode = Mode::choose(parsed.power.as_deref(), var("FORGE_POWER").as_deref())?;
    let budget = Budget::of_for(mode, is_frontend_check(parsed.subcommand.as_deref()), &Host).with_threads(var("FORGE_THREADS").as_deref())?;
    let forge = var("FORGE_JOBS").filter(|v| !v.trim().is_empty());
    let cargo = if parsed.jobs.is_some() || forge.is_some() { None } else { config_jobs(parsed, tc) };
    let settings = JobSettings {
        flag: parsed.jobs.as_deref(),
        forge: forge.as_deref(),
        cargo: cargo.as_deref(),
        jobserver: power::inherited_jobserver(|name| var(name).filter(|v| !v.is_empty())),
    };
    Ok((budget, Jobs::choose(&settings, &budget, Host.cores())?))
}

/// Builds `CARGO_ENCODED_RUSTDOCFLAGS` with Forge's backend unless rustdoc flags come from Cargo config.
fn doctest_flags(encoded: Option<&str>, plain: Option<&str>, in_config: bool, plugin: &str) -> Option<(String, bool)> {
    let mut flags: Vec<&str> = match (encoded, plain) {
        (Some(e), _) => e.split('\x1f').collect(),
        (None, Some(p)) => p.split_whitespace().collect(),
        (None, None) if in_config => return None,
        (None, None) => Vec::new(),
    };
    if flags.iter().any(|f| doctest_backend_flag(f).is_some()) {
        return Some((flags.join("\x1f"), false));
    }
    let backend = format!("-Zcodegen-backend={plugin}");
    flags.push(&backend);
    Some((flags.join("\x1f"), true))
}

fn doctest_backend(flags: &str) -> Option<&str> {
    flags.split('\x1f').rev().find_map(doctest_backend_flag)
}

fn doctest_backend_flag(flag: &str) -> Option<&str> {
    let option = flag.strip_prefix("-Z").unwrap_or(flag);
    let (name, backend) = option.split_once('=').unwrap_or((option, ""));
    crate::wrapper::same_flag_name(name, "codegen-backend").then_some(backend)
}

/// Drops Forge's backend flag from rustdoc args when wasm32 unwinds without EH or targets wasm1 MVP.
pub(super) fn gate_doctest_backend(args: &mut Vec<OsString>, backend_flag: &OsStr, host: &str) {
    let (mut target, mut explicit_panic, mut codegen_options) = (host, None, Vec::new());
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        let Some(arg) = arg.to_str() else { continue };
        let explicit_target = match arg {
            "--target" => iter.next().and_then(|v| v.to_str()),
            _ => arg.strip_prefix("--target="),
        };
        if let Some(value) = explicit_target {
            target = value;
            continue;
        }
        let codegen = match arg {
            "-C" | "--codegen" => iter.next().and_then(|v| v.to_str()),
            _ => arg.strip_prefix("-C").or_else(|| arg.strip_prefix("--codegen=")),
        };
        if let Some(option) = codegen {
            codegen_options.push(("-C", option));
            if let Some(value) = option.strip_prefix("panic=") {
                explicit_panic = Some(value);
            }
        }
    }
    let wasm = crate::wrapper::is_wasm32(target);
    let wasm_eh = wasm && crate::wrapper::wasm_exception_handling(codegen_options.iter().copied());
    let wasm1 = wasm && crate::wrapper::wasm1_feature(codegen_options.into_iter()).is_some();
    if (wasm1 || !crate::wrapper::allows_forge_unwind(target, explicit_panic, wasm_eh))
        && let Some(index) = args.iter().rposition(|arg| arg == backend_flag)
    {
        args.remove(index);
    }
}

pub(crate) fn read_manifest(dir: &Path) -> Option<toml_edit::Document<String>> {
    toml_edit::Document::parse(fs::read_to_string(dir.join("Cargo.toml")).ok()?).ok()
}

fn workspace_manifest<'a>(start: &Path, project: Option<&'a toml_edit::Document<String>>) -> Option<Cow<'a, toml_edit::Document<String>>> {
    let mut nearest = project.map(Cow::Borrowed);
    if project.is_some_and(|doc| doc.contains_key("workspace")) {
        return nearest;
    }
    for dir in start.ancestors().skip(1) {
        if let Some(doc) = read_manifest(dir) {
            if doc.contains_key("workspace") { return Some(Cow::Owned(doc)); }
            nearest.get_or_insert(Cow::Owned(doc));
        }
    }
    nearest
}

pub(crate) fn workspace_root(start: &Path) -> Option<PathBuf> {
    let mut nearest = None;
    for dir in start.ancestors() {
        if let Some(doc) = read_manifest(dir) {
            if doc.contains_key("workspace") {
                nearest = Some(dir);
                break;
            }
            nearest.get_or_insert(dir);
        }
    }
    nearest?.canonicalize().ok()
}

/// Canonical workspace root via `cargo locate-project --workspace`.
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub(crate) fn cargo_workspace_root(dir: &Path) -> Result<PathBuf, String> {
    let installed = || {
        if std::env::var_os("RUSTUP_TOOLCHAIN").is_some_and(|n| !n.is_empty()) { return None; }
        let (_, name) = project_toolchain(dir)?;
        toolchain_dirs(&rustup_home(), &name).iter().find_map(|d| Toolchain::in_dir(d, Source::Project))
    };
    let cargo = std::env::var_os("FORGE_CARGO").map(PathBuf::from);
    let rustc = std::env::var_os("FORGE_RUSTC").map(PathBuf::from).or_else(|| Some(cargo.as_ref()?.with_file_name("rustc")));
    let named = cargo.iter().chain(&rustc).any(|t| !resolve_tool(t.as_os_str()).is_some_and(|t| is_rustup_proxy(&t)));
    let tc = find_toolchain_in(None, dir).or_else(|e| {
        if named { return Err(e); }
        installed().ok_or_else(|| format!("{e}; a toolchain that the project names must be installed first"))
    })?;
    let mut query = Command::new(&tc.cargo);
    query.current_dir(dir).args(["locate-project", "--workspace", "--message-format", "plain"]);
    let out = crate::child::output(&mut query).map_err(|e| format!("cargo locate-project: {e}"))?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).trim().to_owned());
    }
    let manifest = String::from_utf8(out.stdout).map_err(|e| format!("cargo locate-project: {e}"))?;
    Path::new(manifest.trim_end_matches('\n'))
        .parent()
        .and_then(|root| root.canonicalize().ok())
        .ok_or_else(|| format!("cargo locate-project: unexpected answer {manifest:?}"))
}

#[cfg(not(test))]
fn env_var_os(name: &str) -> Option<OsString> { std::env::var_os(name) }
#[cfg(test)]
fn env_var_os(name: &str) -> Option<OsString> { tests::test_env_var_os(name) }

#[cfg(not(test))]
fn env_forge_home() -> PathBuf { store::forge_home() }
#[cfg(test)]
fn env_forge_home() -> PathBuf { tests::test_env_forge_home() }

#[cfg(not(test))]
fn env_has_profile_dir_name() -> bool {
    std::env::vars_os().any(|(k, v)| !v.is_empty() && k.to_str().is_some_and(|s| s.starts_with("CARGO_PROFILE_") && s.ends_with("_DIR_NAME")))
}
#[cfg(test)]
fn env_has_profile_dir_name() -> bool { tests::test_env_has_profile_dir_name() }

#[cfg(not(test))]
fn apply_test_env_to_command(_cmd: &mut Command) {}
#[cfg(test)]
fn apply_test_env_to_command(cmd: &mut Command) { tests::apply_test_env_to_command(cmd); }

pub(crate) fn project_target_dir(cwd: &Path) -> PathBuf {
    let var = |name: &str| env_var_os(name).filter(|v| !v.is_empty());
    if let Some(dir) = var("CARGO_TARGET_DIR").or_else(|| var("CARGO_BUILD_TARGET_DIR")) {
        return cwd.join(dir);
    }
    workspace_root(cwd).map(|root| root.join("target")).unwrap_or_else(|| cwd.to_path_buf())
}

pub(crate) const SEEDED_MARKER: &str = ".forge-seeded";

#[derive(Debug, Clone, PartialEq, Eq)]
struct BuildDirUnresolved(String);

impl BuildDirUnresolved {
    fn new(reason: impl Into<String>) -> Self { Self(reason.into()) }
    fn silent() -> Self { Self(String::new()) }
}

fn target_triple_dir<'a>(t: &'a str, host: Option<&'a str>) -> Option<&'a OsStr> {
    if t == "host-tuple" {
        let h = host.filter(|h| !h.is_empty() && !h.contains(['/', '\\']) && !matches!(*h, "." | ".."))?;
        Some(OsStr::new(h))
    } else if t.ends_with(".json") {
        Path::new(t).file_stem()
    } else {
        Some(OsStr::new(t))
    }
}

fn profile_dirs_with_host(target: &Path, name: &str, triples: &[String], host: Option<&str>) -> Option<Vec<PathBuf>> {
    if triples.is_empty() {
        return Some(vec![target.join(name)]);
    }
    triples.iter().map(|t| Some(target.join(target_triple_dir(t, host)?).join(name))).collect()
}

fn dirs_are_cold(dirs: &[PathBuf]) -> bool {
    dirs.iter().all(|dir| !dir.exists() || dir.join(SEEDED_MARKER).is_file())
}

fn configured_targets_in(parsed: &CargoArgs, cwd: &Path, tc: Option<&Toolchain>) -> Option<Vec<String>> {
    if !parsed.targets.is_empty() { return Some(parsed.targets.clone()); }
    let place = ConfigPlace::in_dir(cwd, parsed).ok()?;
    if !parsed.config_args.overrides.is_empty() {
        return tc.and_then(|tc| query_targets(tc, &parsed.config_args, &place).ok());
    }
    let env_target = env_var_os("CARGO_BUILD_TARGET");
    match read_targets(place.dirs(), env_target.as_deref()).ok()? {
        Some(targets) => Some(targets),
        None => tc.and_then(|tc| query_targets(tc, &parsed.config_args, &place).ok()),
    }
}

fn target_profile_dirs_with(
    parsed: &CargoArgs,
    cwd: &Path,
    project_dir: &Path,
    ws_root_hint: Option<&Path>,
    tc: Option<&Toolchain>,
    known_targets: Option<&[String]>,
    pre_resolved_build_dir: Option<&Result<PathBuf, BuildDirUnresolved>>,
) -> Result<Vec<PathBuf>, BuildDirUnresolved> {
    let owned;
    let build_dir = match pre_resolved_build_dir {
        Some(Ok(dir)) => dir.as_path(),
        Some(Err(err)) => return Err(err.clone()),
        None => {
            owned = resolve_build_dir_exact(parsed, cwd, project_dir, ws_root_hint, tc)?;
            owned.as_path()
        }
    };
    let prof = profile_dir_name(&parsed.profile).ok_or_else(BuildDirUnresolved::silent)?;
    let targets = match known_targets {
        Some(t) => Cow::Borrowed(t),
        None => Cow::Owned(configured_targets_in(parsed, cwd, tc).ok_or_else(BuildDirUnresolved::silent)?),
    };
    profile_dirs_with_host(build_dir, prof, &targets, tc.map(Toolchain::host)).ok_or_else(BuildDirUnresolved::silent)
}

fn dir_is_absent_or_empty(dir: &Path) -> bool {
    match fs::symlink_metadata(dir) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => true,
        Ok(md) if md.is_dir() => fs::read_dir(dir).is_ok_and(|mut rd| rd.next().is_none()),
        _ => false,
    }
}

fn profile_dir_is_fresh(profile_dir: &Path) -> bool {
    match fs::symlink_metadata(profile_dir) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => true,
        Ok(md) if md.is_dir() => [".fingerprint", "deps", "build"].iter().all(|s| dir_is_absent_or_empty(&profile_dir.join(s))),
        _ => false,
    }
}

fn all_profile_dirs(target_dir: &Path, prof: &str, targets: &[String], host: &str) -> Option<Vec<PathBuf>> {
    let mut dirs = Vec::with_capacity(1 + targets.len());
    dirs.push(target_dir.join(prof));
    for t in targets {
        dirs.push(target_dir.join(target_triple_dir(t, Some(host))?).join(prof));
    }
    Some(dirs)
}

/// True only when every profile dir Cargo will write into is verified empty before Cargo starts (fails closed).
#[allow(clippy::too_many_arguments)]
fn fresh_profile_target(
    parsed: &CargoArgs,
    cwd: &Path,
    project_dir: &Path,
    tc: &Toolchain,
    elsewhere: bool,
    has_temp_target: bool,
    known_targets: Option<&[String]>,
    pre_resolved_build_dir: Option<&Result<PathBuf, BuildDirUnresolved>>,
) -> bool {
    if parsed.no_store { return false; }
    if elsewhere { return has_temp_target; }
    if env_has_profile_dir_name()
        || parsed.config_args.unstable.iter().any(|z| z.contains("target-applies-to-host"))
        || inspect_config_overrides(cwd, &parsed.config_args.overrides).sets_dir_name_or_unknown
    {
        return false;
    }
    let Ok(place) = ConfigPlace::in_dir(cwd, parsed) else { return false };
    if config_sets_profile_dir_name(place.dirs()) != Ok(false) { return false; }
    if project_dir != cwd && config_sets_profile_dir_name(project_dir.ancestors().map(|d| d.join(".cargo"))) != Ok(false) {
        return false;
    }
    let owned;
    let build_dir = match pre_resolved_build_dir {
        Some(Ok(dir)) => dir.as_path(),
        Some(Err(_)) => return false,
        None => match resolve_build_dir_exact(parsed, cwd, project_dir, None, Some(tc)) {
            Ok(dir) => { owned = dir; owned.as_path() }
            Err(_) => return false,
        },
    };
    if workspace_manifest(project_dir, read_manifest(project_dir).as_ref()).is_none() { return false; }
    let Some(prof) = profile_dir_name(&parsed.profile) else { return false };
    let targets = match known_targets {
        Some(t) => Cow::Borrowed(t),
        None => match effective_targets(parsed, tc) {
            Ok(t) => Cow::Owned(t),
            Err(_) => return false,
        },
    };
    all_profile_dirs(build_dir, prof, &targets, tc.host()).is_some_and(|dirs| dirs.iter().all(|d| profile_dir_is_fresh(d)))
}

fn target_dir_arg(args: &[String]) -> Option<PathBuf> {
    let mut args = args.iter().take_while(|a| *a != "--");
    let mut found = None;
    while let Some(arg) = args.next() {
        if arg == "--target-dir" {
            found = args.next().map(PathBuf::from);
        } else if let Some(dir) = arg.strip_prefix("--target-dir=") {
            found = Some(PathBuf::from(dir));
        }
    }
    found
}

/// Why a toolchain was selected.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Source {
    ForgeCargo,
    Argument,
    Env,
    Project,
    Default,
    Marker,
    Plugin,
    Nightly,
    Rustup,
    Path,
}

impl Source {
    pub(crate) fn chosen(self) -> bool {
        matches!(self, Source::ForgeCargo | Source::Argument | Source::Env)
    }
}

pub(crate) struct Toolchain {
    cargo: PathBuf,
    pub(crate) rustc: PathBuf,
    pub(crate) version: String,
    pub(crate) source: Source,
    dir: Option<PathBuf>,
    direct_rustc: Option<bool>,
}

impl Toolchain {
    pub(crate) fn cargo_path(&self) -> &Path { &self.cargo }
    fn is_direct_rustc(&self) -> bool { self.direct_rustc.unwrap_or_else(|| direct_toolchain_binary(&self.rustc).is_some()) }
    fn new(cargo: PathBuf, rustc: PathBuf, source: Source) -> Option<Toolchain> { Toolchain::new_in(cargo, rustc, source, None) }

    fn new_in(cargo: PathBuf, rustc: PathBuf, source: Source, dir: Option<&Path>) -> Option<Toolchain> {
        let rustc_direct = direct_toolchain_binary(&rustc);
        let version = tool_version_with_direct(&rustc, dir, "rustc", |v| v.contains("host: "), rustc_direct.as_ref())?;
        let rustc_sysroot = rustc_direct.as_ref().and_then(|(c, d)| Some((c.parent()?.parent()?, d.as_slice())));
        let cargo_direct = direct_toolchain_binary_with_drivers(&cargo, rustc_sysroot);
        tool_version_with_direct(&cargo, dir, "cargo", |v| v.starts_with("cargo "), cargo_direct.as_ref()).map(|_| Toolchain {
            cargo,
            rustc,
            version,
            source,
            dir: dir.map(Path::to_path_buf),
            direct_rustc: Some(rustc_direct.is_some()),
        })
    }

    fn in_dir(dir: &Path, source: Source) -> Option<Toolchain> { Toolchain::new(tool_in(dir, "cargo"), tool_in(dir, "rustc"), source) }
    pub(crate) fn cargo(&self) -> &Path { &self.cargo }
    pub(crate) fn sysroot(&self) -> &Path { self.rustc.parent().and_then(Path::parent).unwrap_or(Path::new("")) }

    pub(crate) fn name(&self) -> Option<String> {
        let dir = self.sysroot();
        if dir.parent()?.file_name()? != "toolchains" { return None; }
        let name = dir.file_name()?.to_str()?;
        Some(name.strip_suffix(HOST_TARGET).and_then(|n| n.strip_suffix('-')).unwrap_or(name).to_owned())
    }

    /// Stable name after `rustup update`: `nightly` -> dated manifest, `stable` -> release version.
    fn pinned_name(&self) -> Option<String> {
        let name = self.name()?;
        if name == "nightly" {
            let manifest = fs::read_to_string(self.sysroot().join("lib/rustlib/multirust-channel-manifest.toml")).unwrap_or_default();
            let date = manifest.lines().take(10).find_map(|l| l.strip_prefix("date = \"")?.strip_suffix('"'));
            return Some(date.map_or(name, |d| format!("nightly-{d}")));
        }
        if name == "stable" {
            return Some(self.release().map_or(name, str::to_owned));
        }
        Some(name)
    }

    pub(crate) fn release(&self) -> Option<&str> {
        self.version.lines().find_map(|l| l.strip_prefix("release: ")).map(str::trim).filter(|r| !r.is_empty())
    }

    pub(crate) fn matches_channel(&self, channel: &str) -> bool {
        if let Some(name) = self.name() && (channel == name || channel == format!("{name}-{HOST_TARGET}")) {
            return true;
        }
        self.release().is_some_and(|rel| {
            channel == rel
                || channel == format!("{rel}-{HOST_TARGET}")
                || (channel == "stable" && !self.nightly() && !rel.contains("beta"))
                || (channel == "nightly" && self.nightly())
        })
    }

    fn has_driver(&self, driver: &str) -> bool {
        if has_driver(self.sysroot(), driver) { return true; }
        if has_driver(self.sysroot(), "rustc_driver-") { return false; }
        rustc_sysroot_in(&self.rustc, self.dir.as_deref()).is_some_and(|s| has_driver(&s, driver))
    }

    pub(crate) fn nightly(&self) -> bool {
        self.version.lines().any(|l| l.starts_with("release:") && (l.contains("nightly") || l.contains("dev")))
    }

    pub(crate) fn host(&self) -> &str {
        self.version.lines().find_map(|l| l.strip_prefix("host: ")).unwrap_or("")
    }
}

fn home() -> PathBuf { std::env::home_dir().unwrap_or_default() }

pub(super) fn proxy(tool: &str) -> PathBuf {
    let cargo_home = crate::util::cargo_home(None).unwrap_or_else(|| home().join(".cargo"));
    let p = cargo_home.join("bin").join(format!("{tool}{}", std::env::consts::EXE_SUFFIX));
    if p.exists() { p } else { PathBuf::from(tool) }
}

fn pass_through_cargo() -> PathBuf {
    std::env::var_os("FORGE_CARGO").filter(|v| !v.is_empty()).map(PathBuf::from).unwrap_or_else(|| proxy("cargo"))
}

pub(crate) fn cargo_version(args: &[String]) -> Option<String> {
    let mut cmd = Command::new(pass_through_cargo());
    cmd.args(args).stdin(Stdio::null()).stderr(Stdio::inherit());
    let out = crate::child::output(&mut cmd).ok()?;
    let text = String::from_utf8(out.stdout).ok().filter(|t| out.status.success() && !t.trim().is_empty())?;
    Some(text.trim_end().to_string())
}

pub(crate) fn same_program(a: &Path, b: &Path) -> bool {
    if let (Ok(ca), Ok(cb)) = (a.canonicalize(), b.canonicalize()) && ca == cb {
        return true;
    }
    let (Ok(ma), Ok(mb)) = (fs::metadata(a), fs::metadata(b)) else { return false };
    if ma.len() != mb.len() { return false; }
    if let (Some(ia), Some(ib)) = (
        store::FileIdentity::from_path_with_metadata(a, &ma),
        store::FileIdentity::from_path_with_metadata(b, &mb),
    ) && ia.same_file(&ib)
    {
        return true;
    }
    fs::read(a).ok().is_some_and(|da| fs::read(b).ok().is_some_and(|db| da == db))
}

fn non_proxy_cargo(pass_through: &Path) -> bool {
    pass_through.is_file() && !same_program(pass_through, &proxy("rustup"))
}

fn cargo_notice(compiling: &Path, pass_through: &Path) -> Option<String> {
    if !non_proxy_cargo(pass_through) || same_program(pass_through, compiling) { return None; }
    Some(format!("compiling commands use {}; pass-through commands use {}", compiling.display(), pass_through.display()))
}

pub(super) fn xcrun(args: &[&str]) -> Option<String> {
    let out = Command::new("/usr/bin/xcrun").args(args).stderr(Stdio::null()).output().ok()?;
    let line = String::from_utf8(out.stdout).ok()?.trim_end().to_string();
    (out.status.success() && line.starts_with('/') && !line.contains('\n') && Path::new(&line).exists()).then_some(line)
}

/// Resolves macOS `xcrun` cc driver and SDK path asynchronously while Cargo starts.
struct LinkTools(Option<(PathBuf, std::sync::Arc<std::sync::Mutex<bool>>)>);

impl LinkTools {
    fn find(session: &Path) -> LinkTools {
        if !cfg!(target_os = "macos") || !Path::new("/usr/bin/xcrun").exists() {
            return LinkTools(None);
        }
        let file = crate::wrapper::link_tools_file(session);
        let out = file.clone();
        let over = std::sync::Arc::new(std::sync::Mutex::new(false));
        let build_over = over.clone();
        std::thread::spawn(move || {
            let path = std::env::var_os("PATH").unwrap_or_default();
            let shim = std::env::split_paths(&path).map(|d| d.join("cc")).find(|p| p.is_file()).as_deref() == Some(Path::new("/usr/bin/cc"));
            let cc = std::thread::spawn(move || if shim { xcrun(&["-f", "cc"]) } else { None });
            let sdk = if std::env::var_os("SDKROOT").is_some() { None } else { xcrun(&["--sdk", "macosx", "--show-sdk-path"]) };
            let cc = cc.join().ok().flatten();
            let Ok(over) = build_over.lock() else { return };
            if *over { return; }
            let tmp = out.with_extension("link-tmp");
            if fs::write(&tmp, format!("{}\n{}\n", cc.unwrap_or_default(), sdk.unwrap_or_default())).is_ok() {
                let _ = fs::rename(&tmp, &out);
            }
        });
        LinkTools(Some((file, over)))
    }

    fn remove(self) {
        if let Some((file, over)) = self.0 && let Ok(mut over) = over.lock() {
            *over = true;
            let _ = fs::remove_file(file);
        }
    }
}

fn tool_in(dir: &Path, name: &str) -> PathBuf {
    dir.join("bin").join(format!("{name}{}", std::env::consts::EXE_SUFFIX))
}

fn rustc_version(rustc: &Path) -> Option<String> { rustc_version_in(rustc, None) }
fn rustc_version_in(rustc: &Path, dir: Option<&Path>) -> Option<String> { tool_version_in(rustc, dir, "rustc", |v| v.contains("host: ")) }
fn cargo_works(cargo: &Path) -> bool { tool_version_in(cargo, None, "cargo", |v| v.starts_with("cargo ")).is_some() }

fn is_rustup_proxy(tool: &Path) -> bool {
    let canon = tool.canonicalize().unwrap_or_else(|_| tool.to_path_buf());
    if canon.file_stem().and_then(OsStr::to_str).is_some_and(|s| s.eq_ignore_ascii_case("rustup")) {
        return true;
    }
    let exe = format!("rustup{}", std::env::consts::EXE_SUFFIX);
    [proxy("rustup"), tool.with_file_name(&exe), canon.with_file_name(&exe)]
        .into_iter()
        .any(|c| c.is_file() && same_program(tool, &c))
}

fn is_script_file(path: &Path) -> bool {
    if path.extension().and_then(OsStr::to_str).is_some_and(|e| ["cmd", "bat", "ps1", "sh"].iter().any(|x| e.eq_ignore_ascii_case(x))) {
        return true;
    }
    let Ok(mut file) = fs::File::open(path) else { return true };
    let mut head = [0u8; 2];
    !matches!(file.read(&mut head), Ok(2) if &head != b"#!")
}

fn is_known_shim_path(path: &Path) -> bool {
    if path.file_stem().and_then(OsStr::to_str).is_some_and(|s| {
        matches!(s.to_ascii_lowercase().as_str(), "rustup" | "mise" | "rtx" | "asdf" | "volta" | "volta-shim" | "proto" | "proto-shim" | "anyenv" | "sccache")
    }) {
        return true;
    }
    path.components().any(|c| matches!(c, std::path::Component::Normal(n) if n.to_str().is_some_and(|s| s.eq_ignore_ascii_case("shims"))))
}

fn is_known_or_native_shim(path: &Path) -> bool {
    let canon = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    is_rustup_proxy(path) || is_known_shim_path(path) || is_known_shim_path(&canon) || !is_script_file(&canon)
}

fn sysroot_drivers(sysroot: &Path) -> Vec<String> {
    let mut drivers: Vec<String> = ["lib", "bin"]
        .iter()
        .filter_map(|d| fs::read_dir(sysroot.join(d)).ok())
        .flat_map(|rd| rd.flatten())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|name| name.contains("rustc_driver-"))
        .collect();
    drivers.sort();
    drivers.dedup();
    drivers
}

fn direct_toolchain_binary(tool: &Path) -> Option<(PathBuf, Vec<String>)> {
    direct_toolchain_binary_with_drivers(tool, None)
}

fn direct_toolchain_binary_with_drivers(tool: &Path, known_sysroot: Option<(&Path, &[String])>) -> Option<(PathBuf, Vec<String>)> {
    let canon = tool.canonicalize().ok()?;
    if is_rustup_proxy(tool) || is_known_shim_path(tool) || is_known_shim_path(&canon) || is_script_file(&canon) {
        return None;
    }
    let sysroot = canon.parent()?.parent()?;
    let drivers = match known_sysroot {
        Some((ks, d)) if ks == sysroot => d.to_vec(),
        _ => sysroot_drivers(sysroot),
    };
    let has_rustlib = sysroot.join("lib/rustlib").is_dir() || sysroot.join("lib64/rustlib").is_dir();
    let under_toolchains = sysroot.parent().and_then(Path::file_name) == Some(OsStr::new("toolchains"));
    if drivers.is_empty() && !has_rustlib && !under_toolchains { return None; }
    Some((canon, drivers))
}

fn unwrap_rustup_proxy(tool: PathBuf, kind: &str, dir: Option<&Path>) -> PathBuf {
    if !is_rustup_proxy(&tool) { return tool; }
    let sibling = tool.with_file_name(format!("rustup{}", std::env::consts::EXE_SUFFIX));
    let rustup = if sibling.is_file() { sibling } else if let Some(p) = resolve_rustup(&rustup_home()) { p } else { return tool };
    let mut cmd = Command::new(rustup);
    cmd.args(["which", kind]);
    if let Some(dir) = dir.filter(|d| d.is_dir()) { cmd.current_dir(dir); }
    let Some(out) = crate::child::output(&mut cmd).ok().filter(|o| o.status.success()) else { return tool };
    let resolved = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
    if resolved.is_file() && !is_rustup_proxy(&resolved) { resolved } else { tool }
}

fn rustc_sysroot_in(rustc: &Path, dir: Option<&Path>) -> Option<PathBuf> {
    let mut cmd = Command::new(rustc);
    cmd.args(["--print", "sysroot"]);
    if let Some(dir) = dir.filter(|d| d.is_dir()) { cmd.current_dir(dir); }
    let out = crate::child::output(&mut cmd).ok().filter(|o| o.status.success())?;
    let trimmed = String::from_utf8(out.stdout).ok()?;
    let trimmed = trimmed.trim();
    (!trimmed.is_empty()).then(|| PathBuf::from(trimmed))
}

fn neutral_probe_dir() -> PathBuf {
    if cfg!(unix) { PathBuf::from("/") } else { std::env::temp_dir() }
}

/// Unwraps non-direct shims and cwd-dependent wrappers to their direct sysroot `rustc` when `-vV` matches.
fn unwrap_shim_rustc(rustc: PathBuf, dir: Option<&Path>) -> PathBuf {
    if direct_toolchain_binary(&rustc).is_some() { return rustc; }
    let abs = if rustc.is_absolute() { rustc.clone() } else { std::env::current_dir().map(|c| c.join(&rustc)).unwrap_or_else(|_| rustc.clone()) };
    let Some(shim_ver) = rustc_version_in(&abs, dir) else { return rustc };
    if !is_known_or_native_shim(&rustc) && rustc_version_in(&abs, Some(&neutral_probe_dir())).as_deref() == Some(shim_ver.as_str()) {
        return rustc;
    }
    let Some(sysroot) = rustc_sysroot_in(&abs, dir) else { return rustc };
    let candidate = tool_in(&sysroot, "rustc");
    if direct_toolchain_binary(&candidate).is_none() { return rustc; }
    if rustc_version(&candidate).as_deref() == Some(shim_ver.as_str()) { candidate } else { rustc }
}

fn unwrap_shim_cargo(cargo: PathBuf, rustc: &Path, dir: Option<&Path>, allow_script: bool) -> PathBuf {
    if direct_toolchain_binary(&cargo).is_some() || direct_toolchain_binary(rustc).is_none() { return cargo; }
    if !allow_script && !is_known_or_native_shim(&cargo) { return cargo; }
    let candidate = rustc.with_file_name(format!("cargo{}", std::env::consts::EXE_SUFFIX));
    if direct_toolchain_binary(&candidate).is_none() { return cargo; }
    let check = |p: &Path, d: Option<&Path>| tool_version_in(p, d, "cargo", |v| v.starts_with("cargo "));
    match (check(&cargo, dir), check(&candidate, None)) {
        (Some(a), Some(b)) if a == b => candidate,
        _ => cargo,
    }
}

fn tool_file_identity(path: &Path, h: &mut Hasher) -> Option<()> {
    let md = fs::metadata(path).ok()?;
    h.field(path.as_os_str().as_encoded_bytes());
    h.field(format!("{} {:?} {:?}", md.len(), md.modified().ok(), md.permissions()));
    #[cfg(unix)]
    h.field(format!("{} {} {}.{}", md.dev(), md.ino(), md.ctime(), md.ctime_nsec()));
    Some(())
}

fn write_cache_atomic(path: &Path, content: &str) -> std::io::Result<()> {
    store::write_private_file_atomic(path, content.as_bytes())
}

fn tool_version_in(tool: &Path, dir: Option<&Path>, name: &str, valid: fn(&str) -> bool) -> Option<String> {
    let direct = direct_toolchain_binary(tool);
    tool_version_with_direct(tool, dir, name, valid, direct.as_ref())
}

fn tool_version_with_direct(
    tool: &Path,
    dir: Option<&Path>,
    name: &str,
    valid: fn(&str) -> bool,
    direct: Option<&(PathBuf, Vec<String>)>,
) -> Option<String> {
    let cache = direct.and_then(|(canon, drivers)| tool_cache_from_direct(canon, drivers, name));
    if let Some(cache) = &cache && let Ok(v) = fs::read_to_string(cache) && valid(&v) {
        return Some(v);
    }
    let mut cmd = Command::new(tool);
    cmd.arg("-vV");
    if let Some(dir) = dir.filter(|d| d.is_dir()) { cmd.current_dir(dir); }
    let out = crate::child::output(&mut cmd).ok()?;
    let v = String::from_utf8(out.stdout).ok().filter(|v| out.status.success() && valid(v))?;
    if let Some(cache) = &cache {
        let _ = write_cache_atomic(cache, &v);
    }
    Some(v)
}

/// Direct binaries use v2 domain (keeps warm stores reusable); proxies/shims use v3.
fn compute_rustc_id(tc: &Toolchain) -> String {
    let domain = if tc.is_direct_rustc() { "forge store v2 rustc id" } else { "forge store v3 rustc id" };
    let mut h = Hasher::derive_key(domain);
    h.field(&tc.version);
    h.field(tc.rustc.as_os_str().as_encoded_bytes());
    h.hex()
}

#[cfg(all(test, unix))]
fn tool_cache(tool: &Path, name: &str) -> Option<PathBuf> {
    let (canon, drivers) = direct_toolchain_binary(tool)?;
    tool_cache_from_direct(&canon, &drivers, name)
}

fn tool_cache_from_direct(canon: &Path, drivers: &[String], name: &str) -> Option<PathBuf> {
    let mut h = Hasher::derive_key("forge store v3 tool version");
    tool_file_identity(canon, &mut h)?;
    for driver in drivers { h.field(driver); }
    Some(store::forge_home().join("cache").join(format!("{name}-{}", &h.hex()[..24])))
}

pub(crate) fn project_toolchain(dir: &Path) -> Option<(PathBuf, String)> {
    dir.ancestors().flat_map(|d| [d.join("rust-toolchain"), d.join("rust-toolchain.toml")]).find_map(|file| {
        let text = fs::read_to_string(&file).ok()?;
        let channel = match toml_edit::Document::parse(text.as_str()) {
            Ok(doc) => {
                let get = |k| doc.get("toolchain")?.get(k)?.as_str().map(str::to_owned);
                get("channel").or_else(|| get("path"))?
            }
            Err(_) => text.lines().next()?.trim().to_owned(),
        };
        Some((file, channel))
    })
}

fn rustup_default_toolchain(rustup_home: &Path) -> Option<String> {
    let text = fs::read_to_string(rustup_home.join("settings.toml")).ok()?;
    let doc = toml_edit::Document::parse(text.as_str()).ok()?;
    doc.get("default_toolchain")?.as_str().map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned)
}

pub(crate) fn find_toolchain(explicit: Option<&str>) -> Result<Toolchain, String> {
    find_toolchain_in(explicit, &std::env::current_dir().unwrap_or_default())
}

pub(crate) fn find_toolchain_in(explicit: Option<&str>, dir: &Path) -> Result<Toolchain, String> {
    let plugins = find_plugins();
    let project = project_toolchain(dir).map(|(_, ch)| ch);
    find_toolchain_for(explicit, &plugins, project.as_deref(), Some(dir))
}

pub(crate) fn rustup_home() -> PathBuf {
    std::env::var_os("RUSTUP_HOME").map(PathBuf::from).unwrap_or_else(|| home().join(".rustup"))
}

fn toolchain_from_env(rustup_home: &Path, plugins: &[PathBuf]) -> Option<String> {
    let name = std::env::var("RUSTUP_TOOLCHAIN").ok().filter(|n| !n.is_empty())?;
    if name.contains("nightly") { return Some(name); }
    let tc = toolchain_dirs(rustup_home, &name).iter().find_map(|d| Toolchain::in_dir(d, Source::Env))?;
    plugins.iter().any(|p| plugin_mismatch(p, &tc).is_none()).then_some(name)
}

pub(crate) fn offline_mode() -> bool {
    std::env::var("FORGE_OFFLINE").ok().is_some_and(|v| {
        let v = v.trim();
        !v.is_empty() && !matches!(v.to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off")
    })
}

fn resolve_tool(spec: &OsStr) -> Option<PathBuf> {
    let p = Path::new(spec);
    if p.components().count() > 1 || p.is_absolute() {
        return p.is_file().then(|| p.to_path_buf());
    }
    let dirs: Vec<PathBuf> = std::env::split_paths(&std::env::var_os("PATH")?).collect();
    #[cfg(unix)]
    { crate::native_cache::find(&dirs, spec) }
    #[cfg(not(unix))]
    {
        let exe = if p.extension().is_none() && !std::env::consts::EXE_SUFFIX.is_empty() {
            let mut s = spec.to_os_string();
            s.push(std::env::consts::EXE_SUFFIX);
            PathBuf::from(s)
        } else {
            p.to_path_buf()
        };
        dirs.iter().map(|d| d.join(&exe)).find(|c| c.is_file())
    }
}

fn resolve_rustup(rustup_home: &Path) -> Option<PathBuf> {
    resolve_tool(OsStr::new("rustup")).or_else(|| {
        rustup_home.join("toolchains").is_dir().then(|| proxy("rustup")).filter(|p| p.is_file())
    })
}

fn cargo_from_env() -> Option<PathBuf> {
    let path = std::env::var_os("CARGO").filter(|v| !v.is_empty()).and_then(|v| resolve_tool(&v))?;
    (!std::env::current_exe().ok().is_some_and(|exe| same_program(&path, &exe))).then_some(path)
}

fn find_path_toolchain(source: Source, dir: Option<&Path>) -> Option<Toolchain> {
    let rustc = std::env::var_os("RUSTC").filter(|v| !v.is_empty()).and_then(|v| resolve_tool(&v))
        .or_else(|| resolve_tool(OsStr::new("rustc")))?;
    let rustc = unwrap_shim_rustc(unwrap_rustup_proxy(rustc, "rustc", dir), dir);
    let sibling = rustc.with_file_name(format!("cargo{}", std::env::consts::EXE_SUFFIX));
    let cargo = cargo_from_env()
        .or_else(|| sibling.is_file().then_some(sibling))
        .or_else(|| resolve_tool(OsStr::new("cargo")))?;
    let cargo = unwrap_shim_cargo(unwrap_rustup_proxy(cargo, "cargo", dir), &rustc, dir, false);
    Toolchain::new_in(cargo, rustc, source, dir)
}

pub(crate) fn toolchain_chosen() -> bool {
    std::env::var_os("FORGE_CARGO").is_some()
        || std::env::var_os("FORGE_RUSTC").is_some()
        || toolchain_from_env(&rustup_home(), &find_plugins()).is_some()
}

pub(crate) fn toolchain_installed(rustup_home: &Path, name: &str) -> bool {
    toolchain_dirs(rustup_home, name).iter().any(|dir| Toolchain::in_dir(dir, Source::Marker).is_some())
}

fn find_toolchain_for(explicit: Option<&str>, plugins: &[PathBuf], project_channel: Option<&str>, dir: Option<&Path>) -> Result<Toolchain, String> {
    let err = || "FORGE_CARGO / FORGE_RUSTC do not point to a working toolchain".to_string();
    if let Some(cargo) = std::env::var_os("FORGE_CARGO").map(PathBuf::from) {
        let rustc = std::env::var_os("FORGE_RUSTC").map(PathBuf::from)
            .unwrap_or_else(|| cargo.with_file_name(format!("rustc{}", std::env::consts::EXE_SUFFIX)));
        let same_dir = cargo.parent() == rustc.parent();
        let cargo = unwrap_rustup_proxy(cargo, "cargo", dir);
        let rustc_orig = unwrap_rustup_proxy(rustc, "rustc", dir);
        let rustc = unwrap_shim_rustc(rustc_orig.clone(), dir);
        let cargo = unwrap_shim_cargo(cargo, &rustc, dir, same_dir && rustc != rustc_orig);
        return Toolchain::new_in(cargo, rustc, Source::ForgeCargo, dir).ok_or_else(err);
    }
    if let Some(rustc) = std::env::var_os("FORGE_RUSTC").map(PathBuf::from) {
        let rustc = unwrap_shim_rustc(unwrap_rustup_proxy(rustc, "rustc", dir), dir);
        let sibling = rustc.with_file_name(format!("cargo{}", std::env::consts::EXE_SUFFIX));
        let cargo = sibling.is_file().then_some(sibling)
            .or_else(cargo_from_env)
            .or_else(|| resolve_tool(OsStr::new("cargo")))
            .map(|c| unwrap_shim_cargo(unwrap_rustup_proxy(c, "cargo", dir), &rustc, dir, false));
        return cargo.and_then(|c| Toolchain::new_in(c, rustc, Source::ForgeCargo, dir)).ok_or_else(err);
    }
    let home = rustup_home();
    let from_env = toolchain_from_env(&home, plugins);
    let selected = explicit.map(|n| (n, Source::Argument)).or(from_env.as_deref().map(|n| (n, Source::Env)));
    find_rustup_toolchain(&home, selected, plugins, project_channel, dir)
}

fn toolchain_dirs(rustup_home: &Path, name: &str) -> [PathBuf; 2] {
    [format!("{name}-{HOST_TARGET}"), name.to_string()].map(|dir| rustup_home.join("toolchains").join(dir))
}

pub(crate) fn missing_tool(rustup_home: &Path, name: &str) -> Option<&'static str> {
    let dir = toolchain_dirs(rustup_home, name).into_iter().find(|d| d.is_dir())?;
    if rustc_version(&tool_in(&dir, "rustc")).is_none() { return Some("rustc"); }
    (!cargo_works(&tool_in(&dir, "cargo"))).then_some("cargo")
}

fn find_rustup_toolchain(rustup_home: &Path, selected: Option<(&str, Source)>, plugins: &[PathBuf], project_channel: Option<&str>, dir: Option<&Path>) -> Result<Toolchain, String> {
    let direct = |name: &str, source: Source| toolchain_dirs(rustup_home, name).iter().find_map(|d| Toolchain::in_dir(d, source));
    let via_rustup = |name: Option<&str>, source: Source| {
        let rustup = resolve_rustup(rustup_home)?;
        let which = |tool: &str| {
            let mut c = Command::new(&rustup);
            c.args(["which", tool]);
            if let Some(n) = name { c.args(["--toolchain", n]); }
            if let Some(d) = dir.filter(|d| d.is_dir()) { c.current_dir(d); }
            let out = crate::child::output(&mut c).ok().filter(|o| o.status.success())?;
            Some(PathBuf::from(String::from_utf8(out.stdout).ok()?.trim()))
        };
        Toolchain::new_in(which("cargo")?, which("rustc")?, source, dir)
    };
    if let Some((name, source)) = selected {
        return direct(name, source)
            .or_else(|| via_rustup(Some(name), source))
            .or_else(|| (missing_tool(rustup_home, name).is_none()).then(|| find_path_toolchain(source, dir).filter(|tc| tc.matches_channel(name))).flatten())
            .ok_or_else(|| match missing_tool(rustup_home, name) {
                Some(tool) => format!("toolchain `{name}` has no working {tool}"),
                None => format!("toolchain `{name}` not found"),
            });
    }
    let matching_plugin = |tc: &Toolchain| plugins.iter().find(|p| plugin_mismatch(p, tc).is_none());
    if let Some(channel) = project_channel && let Some(tc) = direct(channel, Source::Project) && matching_plugin(&tc).is_some() {
        return Ok(tc);
    }
    if let Some(default) = rustup_default_toolchain(rustup_home)
        && let Some(tc) = direct(&default, Source::Default)
        && let Some(plugin) = matching_plugin(&tc)
    {
        let floating = matches!(tc.name().as_deref(), Some("stable" | "nightly" | "beta"));
        if floating
            && let Some(marker) = Marker::read(plugin).filter(|m| m.built_for(&tc))
            && let Some(pinned) = marker.toolchain.as_deref().filter(|p| !matches!(*p, "stable" | "nightly" | "beta"))
            && let Some(pinned_tc) = direct(pinned, Source::Marker)
        {
            return Ok(pinned_tc);
        }
        return Ok(tc);
    }
    for plugin in plugins {
        if let Some(tc) = Marker::read(plugin).filter(|m| !m.foreign()).and_then(|m| m.toolchain).and_then(|n| direct(&n, Source::Marker)) {
            return Ok(tc);
        }
    }
    let tc = direct("nightly", Source::Nightly).or_else(|| via_rustup(None, Source::Rustup));
    if !plugins.is_empty() && tc.as_ref().is_none_or(|tc| matching_plugin(tc).is_none()) {
        for plugin in plugins {
            if let Some(tc) = plugin_driver(plugin).and_then(|d| toolchain_with_driver(rustup_home, &d)) {
                return Ok(tc);
            }
        }
    }
    tc.or_else(|| direct("stable", Source::Default))
        .or_else(|| find_path_toolchain(Source::Path, dir))
        .ok_or_else(|| "no Rust toolchain found (install rustup, or ensure rustc and cargo are on PATH)".to_string())
}

fn toolchain_with_driver(rustup_home: &Path, driver: &str) -> Option<Toolchain> {
    let mut dirs: Vec<PathBuf> = fs::read_dir(rustup_home.join("toolchains")).ok()?.flatten().map(|e| e.path()).filter(|d| has_driver(d, driver)).collect();
    dirs.sort_by_key(|dir| {
        let name = dir.file_name().unwrap_or_default().to_string_lossy().into_owned();
        let short = name.strip_suffix(HOST_TARGET).and_then(|n| n.strip_suffix('-')).unwrap_or(&name);
        let minor = short.as_bytes().first().is_some_and(u8::is_ascii_digit);
        let pinned = short.starts_with("nightly-2") || (minor && short.bytes().filter(|&b| b == b'.').count() >= 2);
        (!pinned, !minor, name)
    });
    dirs.iter().find_map(|dir| Toolchain::in_dir(dir, Source::Plugin))
}

fn has_driver(sysroot: &Path, driver: &str) -> bool {
    ["lib", "bin"].iter().filter_map(|d| fs::read_dir(sysroot.join(d)).ok()).flat_map(|rd| rd.flatten())
        .any(|e| e.file_name().to_string_lossy().contains(driver))
}

fn elf_plugin_driver(data: &[u8]) -> Option<String> {
    crate::binfmt::elf_needed(data)?.into_iter().find_map(|lib| {
        let driver = lib.strip_prefix("lib")?.strip_suffix(".so")?;
        let hash = driver.strip_prefix("rustc_driver-")?;
        (hash.len() >= 8 && hash.bytes().all(|b| b.is_ascii_hexdigit())).then(|| driver.to_owned())
    })
}

fn scan_plugin_driver(data: &[u8]) -> Option<String> {
    if data.starts_with(b"\x7fELF") { return elf_plugin_driver(data); }
    const PREFIX: &[u8] = b"rustc_driver-";
    let find_in = |slice: &[u8]| {
        memchr::memmem::find_iter(slice, PREFIX).find_map(|at| {
            let hash = data[at + PREFIX.len()..].iter().take_while(|b| b.is_ascii_hexdigit()).count();
            (hash >= 8).then(|| String::from_utf8_lossy(&data[at..at + PREFIX.len() + hash]).into_owned())
        })
    };
    let head = data.len().min(64 << 10);
    find_in(&data[..head]).or_else(|| (head < data.len()).then(|| find_in(data)).flatten())
}

fn plugin_meta_key(canon: &Path, id: &store::FileIdentity) -> String {
    let mut h = Hasher::derive_key("forge store v2 plugin meta");
    h.field(canon.as_os_str().as_encoded_bytes());
    h.field(id.dev.to_string());
    h.field(id.ino.to_string());
    h.field(id.len.to_string());
    h.field(format!("{}:{}", id.mtime, id.mtime_nsec));
    h.field(format!("{}:{}", id.ctime, id.ctime_nsec));
    h.hex()
}

fn valid_plugin_digest(digest: &str) -> bool {
    digest.strip_prefix("blake3-").is_some_and(|hex| hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
}

type PluginInfoMap = HashMap<String, (Option<String>, String)>;

/// Returns `(rustc_driver_name, backend_digest)` for `plugin`, cached by settled metadata.
fn plugin_info(plugin: &Path) -> std::io::Result<(Option<String>, String)> {
    static CACHE: Mutex<Option<PluginInfoMap>> = Mutex::new(None);
    let started = SystemTime::now();
    let canon = plugin.canonicalize().unwrap_or_else(|_| plugin.to_path_buf());
    let md = fs::metadata(&canon)?;
    let meta_key = store::FileIdentity::from_path_with_metadata(&canon, &md)
        .filter(|id| id.settled(started))
        .map(|id| plugin_meta_key(&canon, &id));
    let cache_file = |key: &str| store::forge_home().join("cache").join(format!("plugin-meta-v1-{}", &key[..24.min(key.len())]));
    if let Some(ref key) = meta_key {
        if let Some(entry) = CACHE.lock().unwrap().as_ref().and_then(|m| m.get(key)).cloned() {
            return Ok(entry);
        }
        if let Ok(text) = fs::read_to_string(cache_file(key))
            && let Some(rest) = text.trim_end_matches('\n').strip_prefix("v1\t")
        {
            let mut p = rest.split('\t');
            if let (Some(k), Some(digest), Some(driver), None) = (p.next(), p.next(), p.next(), p.next())
                && k == key && valid_plugin_digest(digest)
            {
                let entry = ((!driver.is_empty()).then(|| driver.to_string()), digest.to_string());
                CACHE.lock().unwrap().get_or_insert_with(HashMap::new).insert(key.clone(), entry.clone());
                return Ok(entry);
            }
        }
    }
    let data = fs::read(&canon)?;
    let entry = (scan_plugin_driver(&data), format!("blake3-{}", hash::hex_of(&data)));
    if let Some(key) = meta_key
        && store::FileIdentity::from_path(&canon).map(|now| plugin_meta_key(&canon, &now)).as_deref() == Some(key.as_str())
    {
        CACHE.lock().unwrap().get_or_insert_with(HashMap::new).insert(key.clone(), entry.clone());
        let cache_path = cache_file(&key);
        let drv = entry.0.as_deref().unwrap_or("");
        if !drv.contains(['\t', '\n', '\r']) && store::create_private_dir_all(cache_path.parent().unwrap()).is_ok() {
            let _ = crate::wrapper::write_artifact_record(&cache_path, &format!("v1\t{key}\t{}\t{drv}\n", entry.1));
        }
    }
    Ok(entry)
}

fn plugin_driver(plugin: &Path) -> Option<String> { plugin_info(plugin).ok().and_then(|(d, _)| d) }

pub(crate) fn plugin_mismatch(plugin: &Path, tc: &Toolchain) -> Option<String> {
    let line = |v: &str| v.lines().next().unwrap_or("?").to_string();
    let marker = Marker::read(plugin);
    if let Some(m) = &marker && !m.built_for(tc) {
        let (built, this) = (line(&m.version), line(&tc.version));
        let host = |v: &str| v.lines().find_map(|l| l.strip_prefix("host: ")).map(str::to_owned);
        if built == this && let (Some(a), Some(b)) = (host(&m.version), host(&tc.version)) && a != b {
            return Some(format!("the Forge plugin was built for `{built}` on {a}, not on {b}"));
        }
        return Some(format!("the Forge plugin was built for `{built}`, not `{this}`"));
    }
    let driver = plugin_driver(plugin).filter(|d| !tc.has_driver(d))?;
    Some(match marker {
        Some(_) => format!("the Forge plugin links against another rustc than its marker says ({driver})"),
        None => format!("the Forge plugin was built for another rustc ({driver}) than `{}`", line(&tc.version)),
    })
}

pub(crate) fn plugin_links_to(plugin: &Path, tc: &Toolchain) -> Option<bool> {
    plugin_driver(plugin).map(|driver| tc.has_driver(&driver))
}

fn installed_plugins(backend_dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let top = backend_dir.join(PLUGIN);
    if top.is_file() { out.push(top); }
    if let Ok(rd) = fs::read_dir(backend_dir) {
        let mut subdirs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
        subdirs.sort();
        for dir in subdirs {
            let candidate = dir.join(PLUGIN);
            if candidate.is_file() { out.push(candidate); }
        }
    }
    out
}

pub(crate) fn plugins_from_backend_path(path: &Path) -> Vec<PathBuf> {
    if path.is_file() { return vec![path.to_path_buf()]; }
    if path.is_dir() {
        let mut found = installed_plugins(path);
        let mut seen = HashSet::new();
        found.retain(|p| seen.insert(p.canonicalize().unwrap_or_else(|_| p.clone())));
        return found;
    }
    Vec::new()
}

pub(crate) fn forge_backend_error(path: &Path) -> String {
    if path.is_dir() {
        format!("FORGE_BACKEND: no {PLUGIN} found in {}; expected {PLUGIN} or <toolchain>/{PLUGIN} inside it, or a direct path to {PLUGIN}", path.display())
    } else {
        format!("FORGE_BACKEND: {} is not a file or backend directory", path.display())
    }
}

pub(crate) fn find_plugins() -> Vec<PathBuf> {
    if let Some(p) = std::env::var_os("FORGE_BACKEND").map(PathBuf::from) {
        return plugins_from_backend_path(&p);
    }
    let exe_dir = std::env::current_exe().ok().and_then(|e| e.canonicalize().ok()).and_then(|e| e.parent().map(Path::to_path_buf));
    let sibling = exe_dir.as_ref().map(|d| d.join(PLUGIN)).filter(|p| p.is_file());
    let installed = installed_plugins(&store::forge_home().join("backend"));
    let mut all = Vec::with_capacity(installed.len() + usize::from(sibling.is_some()));
    if std::env::var_os("FORGE_HOME").is_some() {
        all.extend(installed);
        all.extend(sibling);
    } else {
        all.extend(sibling);
        all.extend(installed);
        if let Some(bundled) = exe_dir.as_ref().and_then(|d| d.parent()).map(|p| installed_plugins(&p.join("backend"))) {
            all.extend(bundled);
        }
    }
    let mut seen = HashSet::new();
    all.retain(|p| seen.insert(p.canonicalize().unwrap_or_else(|_| p.clone())));
    all
}

pub(crate) fn select_plugin_for(plugins: &[PathBuf], tc: &Toolchain) -> Option<PathBuf> {
    let matching: Vec<&PathBuf> = plugins.iter().filter(|p| plugin_mismatch(p, tc).is_none()).collect();
    if let Some(&p) = matching.iter().find(|p| Marker::read(p).is_some()) {
        return Some(p.clone());
    }
    let parent_is = |p: &Path, tag: &str| p.parent().and_then(Path::file_name).and_then(OsStr::to_str) == Some(tag);
    for tag in [tc.release().map(str::to_owned), tc.pinned_name(), tc.name()].into_iter().flatten() {
        if let Some(&by_dir) = matching.iter().find(|p| parent_is(p, &tag)) {
            return Some(by_dir.clone());
        }
    }
    matching.first().copied().or_else(|| plugins.first()).cloned()
}

pub(crate) fn find_plugin_for(tc: &Toolchain) -> Option<PathBuf> {
    select_plugin_for(&find_plugins(), tc)
}

pub(crate) fn allow_untrusted_plugin() -> bool {
    std::env::var_os("FORGE_ALLOW_UNTRUSTED_BACKEND").is_some_and(|v| !v.is_empty() && v != "0")
}

/// Resolves symlinks and verifies every component is owned by this user/root and not writable by others.
#[cfg(unix)]
pub(crate) fn trusted_plugin(path: &Path) -> Result<PathBuf, String> {
    resolve_trusted(path, false, crate::trust::Writers::current()).map_err(|why| format!("the Forge plugin is untrusted: {why}"))
}
#[cfg(not(unix))]
pub(crate) fn trusted_plugin(path: &Path) -> Result<PathBuf, String> { Ok(path.to_path_buf()) }

pub(crate) fn untrusted_plugin(path: &Path) -> Option<String> { trusted_plugin(path).err() }

#[cfg(unix)]
pub(crate) fn trusted_dir(dir: &Path) -> Result<PathBuf, String> { resolve_trusted(dir, true, crate::trust::Writers::current()) }
#[cfg(not(unix))]
pub(crate) fn trusted_dir(dir: &Path) -> Result<PathBuf, String> { Ok(dir.to_path_buf()) }

#[cfg(all(test, unix))]
pub(crate) fn untrusted_dir(dir: &Path) -> Option<String> { trusted_dir(dir).err() }

#[cfg(unix)]
fn resolve_trusted(path: &Path, want_dir: bool, writers: &crate::trust::Writers) -> Result<PathBuf, String> {
    use std::path::Component;
    let check = |p: &Path, md: &fs::Metadata| -> Result<(), String> {
        let (mode, dir) = (md.mode(), md.is_dir());
        let sticky = dir && mode & 0o1000 != 0;
        let what = if dir { "the directory " } else { "" };
        if !writers.owner(p, md.uid()) {
            let outside = if writers.unmapped.as_ref().is_some_and(|u| u.uid == md.uid()) { " outside this user namespace" } else { "" };
            Err(format!("{what}{} belongs to another user{outside} (uid {})", p.display(), md.uid()))
        } else if mode & 0o002 != 0 && !sticky {
            Err(format!("{what}{} is writable by every user (mode {:o})", p.display(), mode & 0o7777))
        } else if mode & 0o020 != 0 && !sticky && !writers.group(md.gid()) {
            Err(format!("{what}{} is writable by group {}, which other users can be in (mode {:o})", p.display(), md.gid(), mode & 0o7777))
        } else {
            Ok(())
        }
    };
    let inspect = |p: &Path| fs::symlink_metadata(p).map_err(|e| format!("cannot inspect {}: {e}", p.display()));
    enum Part { Root, Up, Name(OsString) }
    let push = |todo: &mut Vec<Part>, p: &Path| {
        let parts: Vec<Part> = p.components().filter_map(|c| match c {
            Component::RootDir => Some(Part::Root),
            Component::ParentDir => Some(Part::Up),
            Component::Normal(n) => Some(Part::Name(n.to_os_string())),
            _ => None,
        }).collect();
        todo.extend(parts.into_iter().rev());
    };
    let abs = std::path::absolute(path).map_err(|e| format!("cannot inspect {}: {e}", path.display()))?;
    let (mut todo, mut resolved, mut last, mut links) = (Vec::new(), PathBuf::from("/"), None, 0);
    push(&mut todo, &abs);
    while let Some(part) = todo.pop() {
        match part {
            Part::Root => {
                resolved = PathBuf::from("/");
                let md = inspect(&resolved)?;
                check(&resolved, &md)?;
                last = Some(md);
            }
            Part::Up => {
                resolved.pop();
                last = Some(inspect(&resolved)?);
            }
            Part::Name(name) => {
                let next = resolved.join(name);
                let md = inspect(&next)?;
                if md.file_type().is_symlink() {
                    if !writers.owner(&next, md.uid()) {
                        return Err(format!("symbolic link {} belongs to another user (uid {})", next.display(), md.uid()));
                    }
                    links += 1;
                    if links > 40 { return Err(format!("too many symbolic links in {}", path.display())); }
                    let target = fs::read_link(&next).map_err(|e| format!("cannot inspect {}: {e}", next.display()))?;
                    push(&mut todo, &target);
                    continue;
                }
                check(&next, &md)?;
                if !md.is_dir() && !todo.is_empty() { return Err(format!("{} is not a directory", next.display())); }
                resolved = next;
                last = Some(md);
            }
        }
    }
    match last {
        Some(md) if md.is_dir() == want_dir && (want_dir || md.is_file()) => Ok(resolved),
        _ if want_dir => Err(format!("{} is not a directory", resolved.display())),
        _ => Err(format!("{} is not a regular file", resolved.display())),
    }
}

fn backend_digest(plugin: &Path) -> std::io::Result<String> { plugin_info(plugin).map(|(_, d)| d) }
pub(crate) fn version_marker(plugin: &Path) -> PathBuf { plugin.with_extension("rustc-version") }

struct ConfigPlace {
    cwd: PathBuf,
    cargo_home: PathBuf,
    start: Option<PathBuf>,
}

impl ConfigPlace {
    fn from_config(config_args: &ConfigArgs) -> Result<ConfigPlace, String> {
        let mut cwd = std::env::current_dir().map_err(|e| e.to_string())?;
        if let Some(dir) = &config_args.directory {
            cwd = cwd.join(dir).canonicalize().map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        let cargo_home = cargo_home_for(&cwd, env_var_os);
        Ok(ConfigPlace { start: Some(cwd.clone()), cwd, cargo_home })
    }

    fn of(args: &CargoArgs) -> Result<ConfigPlace, String> {
        let mut place = Self::from_config(&args.config_args)?;
        if args.subcommand.as_deref() == Some("install") {
            place.start = args.project.as_ref().map(|p| place.cwd.join(p).canonicalize()).transpose().map_err(|e| e.to_string())?;
        }
        Ok(place)
    }

    fn in_dir(cwd: &Path, args: &CargoArgs) -> Result<ConfigPlace, String> {
        let cwd = cwd.to_path_buf();
        let cargo_home = cargo_home_for(&cwd, env_var_os);
        let start = if args.subcommand.as_deref() == Some("install") {
            args.project.as_ref().map(|p| cwd.join(p).canonicalize()).transpose().map_err(|e| e.to_string())?
        } else {
            Some(cwd.clone())
        };
        Ok(ConfigPlace { start, cwd, cargo_home })
    }

    fn dirs(&self) -> impl Iterator<Item = PathBuf> {
        self.start.iter().flat_map(|p| p.ancestors().map(|d| d.join(".cargo"))).chain(std::iter::once(self.cargo_home.clone()))
    }
}

/// As in Cargo, legacy `config` hides `config.toml`.
pub(crate) fn config_file(dir: &Path) -> PathBuf {
    let legacy = dir.join("config");
    if legacy.exists() { legacy } else { dir.join("config.toml") }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Marker {
    pub(crate) version: String,
    pub(crate) toolchain: Option<String>,
}

impl Marker {
    pub(crate) fn read(plugin: &Path) -> Option<Marker> {
        fs::read_to_string(version_marker(plugin)).ok().map(|t| Marker::parse(&t))
    }

    fn parse(text: &str) -> Marker {
        let name = |l: &str| l.strip_prefix("toolchain:").map(|n| n.trim().to_owned());
        Marker {
            version: text.lines().filter(|l| name(l).is_none()).flat_map(|l| [l, "\n"]).collect(),
            toolchain: text.lines().find_map(name).filter(|n| !n.is_empty()),
        }
    }

    fn to_text(&self) -> String {
        let mut text = format!("{}\n", self.version.trim_end());
        if let Some(name) = &self.toolchain { text += &format!("toolchain: {name}\n"); }
        text
    }

    pub(crate) fn built_for(&self, tc: &Toolchain) -> bool {
        self.version.trim_end().lines().eq(tc.version.trim_end().lines())
    }

    pub(crate) fn foreign(&self) -> bool {
        self.version.lines().find_map(|l| l.strip_prefix("host: ")).is_some_and(|h| h.trim() != HOST_TARGET)
    }
}

fn effective_targets(args: &CargoArgs, tc: &Toolchain) -> Result<Vec<String>, String> {
    if !args.targets.is_empty() { return Ok(args.targets.clone()); }
    let place = ConfigPlace::of(args)?;
    let query = || query_targets(tc, &args.config_args, &place);
    if !args.config_args.overrides.is_empty() { return query(); }
    let env_target = env_var_os("CARGO_BUILD_TARGET");
    match read_targets(place.dirs(), env_target.as_deref())? {
        Some(targets) => Ok(targets),
        None => query(),
    }
}

pub(crate) fn build_targets(args: &CargoArgs, tc: &Toolchain) -> Vec<String> {
    effective_targets(args, tc).unwrap_or_else(|_| args.targets.clone())
}

fn resolve_runner(mut words: Vec<String>, root: &Path) -> Vec<String> {
    if let Some(prog) = words.first_mut() {
        let p = Path::new(prog.as_str());
        if p.is_relative() && (prog.contains('/') || prog.contains('\\')) {
            *prog = root.join(p).to_string_lossy().into_owned();
        }
    }
    words
}

pub(crate) fn cfg_matches(expression: &str, cfgs: &[String]) -> Option<bool> {
    let cfg = crate::util::parse_cfg(expression)?;
    Some(cfg.eval(&|name, value| match value {
        Some(v) => cfgs.iter().any(|c| c.strip_prefix(name).and_then(|c| c.strip_prefix("=\"")).and_then(|c| c.strip_suffix('"')) == Some(v)),
        None => cfgs.iter().any(|c| c == name),
    }))
}

fn runner_in(doc: &toml_edit::Document<impl AsRef<str>>, cwd: &Path, triple: &str, cfgs: impl FnOnce() -> Vec<String>) -> Option<Vec<String>> {
    let tables = doc.get("target")?.as_table()?;
    let runner = |table: &toml_edit::Item| {
        let value = table.get("runner")?.as_value()?;
        let (words, program) = if let Some(line) = value.as_str() {
            (line.split_whitespace().map(str::to_owned).collect::<Vec<_>>(), value)
        } else {
            let array = value.as_array()?;
            (array.iter().map(|w| w.as_str().map(str::to_owned)).collect::<Option<_>>()?, array.get(0)?)
        };
        if words.is_empty() { return None; }
        let line = doc.raw().get(program.span()?.end..)?.lines().next().unwrap_or("");
        let file = line.split_once('#').map(|(_, origin)| Path::new(origin.trim_start()));
        let root = file.filter(|p| p.is_absolute()).and_then(Path::parent).and_then(Path::parent).unwrap_or(cwd);
        Some(resolve_runner(words, root))
    };
    if let Some(words) = tables.get(triple).and_then(runner) { return Some(words); }
    let mut conditional = tables.iter().filter_map(|(k, t)| Some((k.strip_prefix("cfg(")?.strip_suffix(')')?, runner(t)?))).peekable();
    conditional.peek()?;
    let cfgs = cfgs();
    conditional.find(|(expr, _)| cfg_matches(expr, &cfgs) == Some(true)).map(|(_, w)| w)
}

pub(crate) fn target_runner(args: &CargoArgs, tc: Option<&Toolchain>, triple: &str) -> Result<Option<Vec<String>>, String> {
    if triple.is_empty() { return Ok(None); }
    let var = format!("CARGO_TARGET_{}_RUNNER", triple.to_uppercase().replace(['-', '.'], "_"));
    if let Ok(line) = std::env::var(&var) {
        let words: Vec<String> = line.split_whitespace().map(str::to_owned).collect();
        if !words.is_empty() { return Ok(Some(resolve_runner(words, &ConfigPlace::of(args)?.cwd))); }
    }
    if args.config_args.overrides.is_empty() && args.config_args.directory.is_none() && !cargo_config_mentions(&["runner", "include"]) {
        return Ok(None);
    }
    let Some(tc) = tc else { return Err("no toolchain to ask".into()) };
    let place = ConfigPlace::of(args)?;
    let Some(text) = config_output(tc, &args.config_args, &place, "target", "--show-origin")? else { return Ok(None) };
    let doc = toml_edit::Document::parse(text).map_err(|e| format!("reading Cargo target configuration: {e}"))?;
    Ok(runner_in(&doc, &place.cwd, triple, || {
        let mut cmd = Command::new(&tc.rustc);
        cmd.args(["--print", "cfg", "--target", triple]);
        if place.cwd.is_dir() { cmd.current_dir(&place.cwd); }
        crate::child::output(&mut cmd).ok().filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).lines().map(str::to_owned).collect()).unwrap_or_default()
    }))
}

pub(crate) fn package_env(args: &CargoArgs, tc: &Toolchain, manifest: &Path) -> HashMap<PathBuf, Vec<(String, String)>> {
    let mut query = Command::new(&tc.cargo);
    if let Some(dir) = &args.config_args.directory { query.current_dir(dir); }
    for flag in &args.config_args.unstable { query.arg("-Z").arg(flag); }
    query.env("RUSTC", &tc.rustc).args(["metadata", "--format-version=1", "--no-deps", "--offline", "--manifest-path"]).arg(manifest);
    for value in &args.config_args.overrides { query.arg("--config").arg(value); }
    crate::child::output(&mut query).ok().filter(|o| o.status.success())
        .and_then(|o| serde_json::from_slice::<Value>(&o.stdout).ok())
        .map(|m| package_env_of(&m)).unwrap_or_default()
}

fn package_env_of(metadata: &Value) -> HashMap<PathBuf, Vec<(String, String)>> {
    let text = |v: &Value| v.as_str().unwrap_or("").to_string();
    metadata["packages"].as_array().into_iter().flatten().filter_map(|p| {
        let authors = p["authors"].as_array().into_iter().flatten().filter_map(Value::as_str).collect::<Vec<_>>().join(":");
        let vars = vec![
            ("CARGO_PKG_AUTHORS".into(), authors),
            ("CARGO_PKG_DESCRIPTION".into(), text(&p["description"])),
            ("CARGO_PKG_HOMEPAGE".into(), text(&p["homepage"])),
            ("CARGO_PKG_REPOSITORY".into(), text(&p["repository"])),
            ("CARGO_PKG_LICENSE".into(), text(&p["license"])),
            ("CARGO_PKG_LICENSE_FILE".into(), text(&p["license_file"])),
            ("CARGO_PKG_RUST_VERSION".into(), text(&p["rust_version"])),
            ("CARGO_PKG_README".into(), text(&p["readme"])),
        ];
        Some((PathBuf::from(p["manifest_path"].as_str()?), vars))
    }).collect()
}

pub(crate) fn config_env(args: &CargoArgs, tc: Option<&Toolchain>) -> Result<Vec<(String, String, bool)>, String> {
    if args.config_args.overrides.is_empty() && args.config_args.directory.is_none() && !cargo_config_mentions(&["env", "include"]) {
        return Ok(Vec::new());
    }
    let Some(tc) = tc else { return Err("no toolchain to ask".into()) };
    let place = ConfigPlace::of(args)?;
    let Some(Value::Object(vars)) = query_config(tc, &args.config_args, &place, "env")? else { return Ok(Vec::new()) };
    let root = place.start.as_deref().and_then(|s| s.ancestors().find(|d| config_file(&d.join(".cargo")).is_file()));
    Ok(env_entries(&vars, root))
}

fn env_entries(vars: &serde_json::Map<String, Value>, root: Option<&Path>) -> Vec<(String, String, bool)> {
    vars.iter().filter_map(|(name, entry)| {
        let (value, force, relative) = match entry {
            Value::String(v) => (v.clone(), false, false),
            Value::Object(f) => (
                f.get("value")?.as_str()?.to_owned(),
                f.get("force").and_then(Value::as_bool).unwrap_or(false),
                f.get("relative").and_then(Value::as_bool).unwrap_or(false),
            ),
            _ => return None,
        };
        let value = match root {
            Some(r) if relative => r.join(&value).to_string_lossy().into_owned(),
            _ => value,
        };
        Some((name.clone(), value, force))
    }).collect()
}

fn read_targets(dirs: impl Iterator<Item = PathBuf>, env_target: Option<&OsStr>) -> Result<Option<Vec<String>>, String> {
    let mut array_targets = None;
    for dir in dirs {
        let doc = match read_config_toml(&dir) {
            Ok(Some((_, doc))) => doc,
            Ok(None) => continue,
            Err(_) if array_targets.is_some() => return Ok(None),
            Err((path, e)) => return Err(format!("{}: {e}", path.display())),
        };
        let target = doc.get("build").and_then(|b| b.get("target"));
        if array_targets.is_none() && let Some(t) = target.and_then(|t| t.as_str()) {
            return Ok(Some(vec![env_target.and_then(OsStr::to_str).unwrap_or(t).to_owned()]));
        }
        if doc.contains_key("include") { return Ok(None); }
        if let Some(target) = target {
            if array_targets.is_some() || env_target.is_some() { return Ok(None); }
            let Some(arr) = target.as_array() else { return Ok(None) };
            let Some(vals) = arr.iter().map(|v| v.as_str().map(str::to_owned)).collect::<Option<Vec<_>>>() else { return Ok(None) };
            array_targets = Some(vals);
        }
    }
    Ok(Some(array_targets.unwrap_or_else(|| env_target.and_then(OsStr::to_str).into_iter().map(str::to_owned).collect())))
}

fn query_config(tc: &Toolchain, opts: &ConfigArgs, place: &ConfigPlace, key: &str) -> Result<Option<Value>, String> {
    config_output(tc, opts, place, key, "--format=json-value")?
        .map(|text| serde_json::from_str(&text).map_err(|_| format!("expected JSON for Cargo {key}")))
        .transpose()
}

fn config_output(tc: &Toolchain, opts: &ConfigArgs, place: &ConfigPlace, key: &str, format: &str) -> Result<Option<String>, String> {
    let ConfigPlace { cwd, cargo_home, start } = place;
    let start = start.as_deref();
    let mut query = Command::new(&tc.cargo);
    apply_test_env_to_command(&mut query);
    query.current_dir(start.unwrap_or(Path::new("/"))).env("CARGO_HOME", cargo_home);
    if !tc.nightly() || crate::wrapper::rustc_bootstrap_disabled() { query.env("RUSTC_BOOTSTRAP", "1"); }
    for flag in &opts.unstable { query.arg("-Z").arg(flag); }
    for value in &opts.overrides {
        query.arg("--config");
        let path = cwd.join(value);
        if start != Some(cwd) && path.is_file() { query.arg(path); } else { query.arg(value); }
    }
    query.args(["-Zunstable-options", "config", "get", key, format, "--color=never"]);
    let output = crate::child::output(&mut query).map_err(|e| format!("querying Cargo {key}: {e}"))?;
    if !output.status.success() {
        let err = String::from_utf8_lossy(&output.stderr);
        if err.lines().any(|l| l == format!("error: config value `{key}` is not set")) { return Ok(None); }
        return Err(format!("querying Cargo {key}: {}", err.trim()));
    }
    Ok(Some(String::from_utf8_lossy(&output.stdout).into_owned()))
}

fn query_targets(tc: &Toolchain, opts: &ConfigArgs, place: &ConfigPlace) -> Result<Vec<String>, String> {
    match query_config(tc, opts, place, "build.target")? {
        None => Ok(Vec::new()),
        Some(Value::String(t)) => Ok(vec![t]),
        Some(Value::Array(ts)) => ts.into_iter().map(|t| match t {
            Value::String(s) => Ok(s),
            _ => Err("expected a string in Cargo build.target".into()),
        }).collect(),
        _ => Err("expected a string or array in Cargo build.target".into()),
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Llvm {
    NoCode,
    Expected(String),
    Broken(String),
}

impl From<String> for Llvm {
    fn from(why: String) -> Llvm { Llvm::Expected(why) }
}

pub(crate) fn host_mismatch(host: &str) -> Option<String> {
    if !crate::wrapper::host_supported(HOST_TARGET) {
        return Some(format!("the Forge plugin does not run on {HOST_TARGET} hosts"));
    }
    (host != HOST_TARGET).then(|| format!("the Forge plugin requires a {HOST_TARGET} host (host is {host})"))
}

/// Selects the Forge backend and effective targets (including host-code parity for frontend checks).
fn choose_backend(args: &CargoArgs, kind: Kind, tc: &Toolchain) -> Result<(PathBuf, Vec<String>), Llvm> {
    if args.llvm { return Err(Llvm::Expected("--llvm".into())); }
    match kind {
        Kind::Codegen | Kind::Tests => forge_backend(args, tc),
        Kind::Check if is_frontend_check(args.subcommand.as_deref()) => forge_backend(args, tc).map_err(|_| Llvm::NoCode),
        _ => Err(Llvm::NoCode),
    }
}

fn forge_backend(args: &CargoArgs, tc: &Toolchain) -> Result<(PathBuf, Vec<String>), Llvm> {
    if crate::wrapper::rustc_bootstrap_disabled() {
        return Err(Llvm::Expected("RUSTC_BOOTSTRAP=-1 disables -Zcodegen-backend".into()));
    }
    let toolchain = |why: String| if tc.source.chosen() { Llvm::Expected(why) } else { Llvm::Broken(why) };
    if let Some(why) = host_mismatch(tc.host()) { return Err(toolchain(why)); }
    let mut targets = effective_targets(args, tc)?;
    for t in &mut targets {
        if t == "host-tuple" { *t = tc.host().to_owned(); }
    }
    if targets.iter().map(String::as_str).chain(targets.is_empty().then_some(tc.host()))
        .any(|t| crate::wrapper::is_experimental_windows(t) && !crate::wrapper::supported_target(t))
    {
        return Err(Llvm::Expected(crate::wrapper::WINDOWS_OPT_IN.into()));
    }
    if let Some(t) = targets.iter().find(|t| !crate::wrapper::supported_target(t)) {
        return Err(Llvm::Expected(format!("the Forge backend only targets {} (not {t})", FORGE_TARGETS.join(", "))));
    }
    let plugin = find_plugin_for(tc).ok_or_else(|| Llvm::Broken(missing_plugin_reason()))?;
    let checked = match trusted_plugin(&plugin) {
        Ok(checked) => checked,
        Err(why) => {
            if !allow_untrusted_plugin() {
                return Err(Llvm::Broken(format!("{why}: not loading it (set FORGE_ALLOW_UNTRUSTED_BACKEND=1 to load it anyway)")));
            }
            eprintln!("forge: warning: {why}; loading it because FORGE_ALLOW_UNTRUSTED_BACKEND is set");
            plugin.clone()
        }
    };
    if let Some(why) = plugin_mismatch(&plugin, tc) { return Err(Llvm::Broken(why)); }
    Ok((checked, targets))
}

fn build_std_args(parsed: &CargoArgs, tc: &Toolchain, targets: &[String], wasm_unwind: bool) -> Result<Vec<String>, String> {
    if !tc.nightly() { return Err("requires a nightly toolchain".into()); }
    if !matches!(parsed.subcommand.as_deref(), Some("build" | "b" | "run" | "r")) {
        return Err("only for `build` and `run`".into());
    }
    if parsed.cargo.iter().any(|a| a.starts_with("-Zbuild-std") || a == "build-std") {
        return Ok(parsed.cargo.clone());
    }
    if !tc.sysroot().join("lib/rustlib/src/rust/library/std/Cargo.toml").exists() {
        return Err("the toolchain has no `rust-src` component (`rustup component add rust-src`)".into());
    }
    let all = || targets.iter().map(String::as_str).chain(targets.is_empty().then_some(tc.host()));
    let wasm = all().filter(|t| t.starts_with("wasm32")).count();
    if wasm != 0 && wasm != all().count() {
        return Err("wasm32 and native targets in one build (build them separately)".into());
    }
    let crates = if wasm != 0 && !wasm_unwind { "std,panic_abort" } else { "std,panic_unwind,panic_abort" };
    let mut extra = vec![format!("-Zbuild-std={crates}")];
    if targets.is_empty() { extra.push(format!("--target={}", tc.host())); }
    let mut args = parsed.cargo.clone();
    let end = args.iter().position(|a| a == "--").unwrap_or(args.len());
    args.splice(end..end, extra);
    Ok(args)
}

fn missing_plugin_reason_with(forge_backend: Option<&Path>, forge_home_set: bool) -> String {
    if let Some(p) = forge_backend {
        return if p.is_dir() { forge_backend_error(p) } else { "the Forge plugin is missing".into() };
    }
    if forge_home_set {
        "the Forge plugin is missing under FORGE_HOME (use FORGE_STORE to move only the build store)".into()
    } else {
        "the Forge plugin is missing".into()
    }
}

fn missing_plugin_reason() -> String {
    let backend = std::env::var_os("FORGE_BACKEND").map(PathBuf::from);
    missing_plugin_reason_with(backend.as_deref(), std::env::var_os("FORGE_HOME").is_some_and(|v| !v.is_empty()))
}

fn broken_warning(why: &str) -> String {
    format!("forge: warning: {why}: compiling everything with LLVM (`forge doctor` says what is wrong, `forge setup` installs the plugin again)")
}

fn frontend_threads(threads: usize, asked: bool, broken: bool) -> Option<usize> {
    if broken && !asked { Some(1) } else { (threads > 1).then_some(threads) }
}

/// Explicit frontend thread setting parsed from rustflags (used for `FORGE_VERBOSE` reporting).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExplicitFrontendThreads {
    Count(usize),
    Passthrough,
}

fn parse_explicit_thread_value(val: &str) -> ExplicitFrontendThreads {
    match val.trim().parse::<usize>() {
        Ok(n) if n > 0 => ExplicitFrontendThreads::Count(n),
        _ => ExplicitFrontendThreads::Passthrough,
    }
}

fn rustflags_frontend_threads<'a>(tokens: impl IntoIterator<Item = &'a str>) -> Option<ExplicitFrontendThreads> {
    let mut found = None;
    let mut iter = tokens.into_iter();
    while let Some(arg) = iter.next() {
        if arg == "--jobs-frontend" {
            found = Some(iter.next().map_or(ExplicitFrontendThreads::Passthrough, parse_explicit_thread_value));
        } else if let Some(val) = arg.strip_prefix("--jobs-frontend=") {
            found = Some(parse_explicit_thread_value(val));
        } else if let Some(rest) = if arg == "-Z" { iter.next() } else { arg.strip_prefix("-Z") } {
            if let Some(val) = rest.strip_prefix("threads=") {
                found = Some(parse_explicit_thread_value(val));
            } else if rest == "threads" {
                found = Some(ExplicitFrontendThreads::Passthrough);
            }
        }
    }
    found
}

fn get_config_texts<'a>(cache: &'a mut Option<Vec<(PathBuf, String)>>, cwd: &Path) -> &'a [(PathBuf, String)] {
    cache.get_or_insert_with(|| read_cargo_config_texts(cwd, &cargo_home_for(cwd, |k| std::env::var_os(k))))
}

fn time_log_needed(env_enabled: bool, overrides: &[String], config_texts: &[(PathBuf, String)]) -> bool {
    env_enabled
        || overrides.iter().any(|o| !o.contains('=') || o.contains(forge::ir::time::ENV) || o.contains("include"))
        || config_texts.iter().any(|(_, text)| text.contains(forge::ir::time::ENV) || text.contains("include"))
}

fn target_cfg_atom_matches(atom: &str, target: &str) -> bool {
    let atom = atom.trim();
    if atom == "windows" { return target.contains("-windows-"); }
    if atom == "unix" { return !target.contains("-windows-") && !target.starts_with("wasm"); }
    let Some((key, raw_val)) = atom.split_once('=') else { return false };
    let (key, val) = (key.trim(), raw_val.trim().trim_matches('"'));
    match key {
        "target_os" => match val {
            "windows" => target.contains("-windows-"),
            "macos" => target.contains("-apple-darwin"),
            "ios" => target.contains("-apple-ios"),
            "linux" => target.contains("-linux-"),
            "android" => target.contains("-android"),
            "freebsd" => target.contains("-freebsd"),
            "wasi" => target.contains("-wasi"),
            "none" => target.ends_with("-none") || target.contains("-none-"),
            other => target.contains(&format!("-{other}")),
        },
        "target_arch" => target.starts_with(&format!("{val}-")),
        "target_env" => !val.is_empty() && (target.ends_with(&format!("-{val}")) || target.contains(&format!("-{val}-"))),
        "target_vendor" => target.contains(&format!("-{val}-")),
        _ => false,
    }
}

fn target_cfg_expr_matches(expr: &str, target: &str) -> bool {
    let expr = expr.trim();
    if let Some(inner) = expr.strip_prefix("all(").and_then(|s| s.strip_suffix(')')) {
        let inner = inner.trim();
        return inner.is_empty() || split_cfg_args(inner).all(|p| target_cfg_expr_matches(p, target));
    }
    if let Some(inner) = expr.strip_prefix("any(").and_then(|s| s.strip_suffix(')')) {
        return split_cfg_args(inner).any(|p| target_cfg_expr_matches(p, target));
    }
    if let Some(inner) = expr.strip_prefix("not(").and_then(|s| s.strip_suffix(')')) {
        return !target_cfg_expr_matches(inner, target);
    }
    target_cfg_atom_matches(expr, target)
}

fn split_cfg_args(s: &str) -> impl Iterator<Item = &str> {
    let (mut parts, mut depth, mut in_str, mut start) = (Vec::new(), 0usize, false, 0usize);
    for (idx, b) in s.bytes().enumerate() {
        match b {
            b'"' => in_str = !in_str,
            b'(' if !in_str => depth += 1,
            b')' if !in_str => depth = depth.saturating_sub(1),
            b',' if !in_str && depth == 0 => {
                parts.push(s[start..idx].trim());
                start = idx + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() { parts.push(tail); }
    parts.into_iter()
}

fn target_table_key_matches(key: &str, target: &str) -> bool {
    key == target || key.strip_prefix("cfg(").and_then(|s| s.strip_suffix(')')).is_some_and(|e| target_cfg_expr_matches(e, target))
}

fn collect_config_docs_with_includes(path: &Path, text: &str, depth: usize, out: &mut Vec<toml_edit::Document<String>>) {
    let Ok(doc) = toml_edit::Document::parse(text.to_owned()) else { return };
    if depth < 4 && let Some(parent) = path.parent() && let Some(inc) = doc.get("include") {
        let mut inc_paths = Vec::new();
        if let Some(s) = inc.as_str() {
            inc_paths.push(s.to_owned());
        } else if let Some(arr) = inc.as_array() {
            for elem in arr.iter() {
                if let Some(s) = elem.as_str().or_else(|| elem.as_inline_table()?.get("path")?.as_str()) {
                    inc_paths.push(s.to_owned());
                }
            }
        }
        for rel in inc_paths {
            let inc_path = parent.join(rel);
            if let Ok(inc_text) = fs::read_to_string(&inc_path) {
                collect_config_docs_with_includes(&inc_path, &inc_text, depth + 1, out);
            }
        }
    }
    out.push(doc);
}

fn config_docs_for_thread_scan(cwd: &Path, overrides: &[String], config_texts: &[(PathBuf, String)]) -> Vec<toml_edit::Document<String>> {
    let hint = |s: &str| s.contains("jobs-frontend") || s.contains("threads") || s.contains("include");
    if !config_texts.iter().any(|(_, t)| hint(t)) && !overrides.iter().any(|o| !o.contains('=') || hint(o)) {
        return Vec::new();
    }
    let mut docs = Vec::new();
    for (path, text) in config_texts {
        if hint(text) { collect_config_docs_with_includes(path, text, 0, &mut docs); }
    }
    for spec in overrides {
        let path = cwd.join(spec);
        if !spec.contains('=') && path.is_file() {
            if let Ok(text) = fs::read_to_string(&path) && hint(&text) {
                collect_config_docs_with_includes(&path, &text, 0, &mut docs);
            }
        } else if hint(spec) && let Ok(doc) = toml_edit::Document::parse(spec.clone()) {
            docs.push(doc);
        }
    }
    docs
}

fn profile_rustflags_from_docs(docs: &[toml_edit::Document<String>], profile_name: &str) -> Option<ExplicitFrontendThreads> {
    let mut found = None;
    for doc in docs {
        let Some(profiles) = doc.get("profile") else { continue };
        let (mut name, mut chain) = (profile_name, Vec::new());
        for _ in 0..8 {
            let Some(tbl) = profiles.get(name) else { break };
            if let Some(flags) = tbl.get("rustflags").and_then(toml_rustflags) { chain.push(flags); }
            let Some(parent) = tbl.get("inherits").and_then(|v| v.as_str()) else { break };
            name = parent;
        }
        for flags in chain.into_iter().rev() {
            if let Some(explicit) = rustflags_frontend_threads(flags.iter().map(String::as_str)) {
                found = Some(explicit);
            }
        }
    }
    found
}

#[allow(clippy::too_many_arguments)]
fn explicit_rustflags_frontend_threads_with(
    cwd: &Path,
    subcommand: Option<&str>,
    cargo_args: &[String],
    overrides: &[String],
    config_texts: &[(PathBuf, String)],
    profile_name: &str,
    manifest_profile_rustflags: Option<&[String]>,
    targets: &[String],
    host: &str,
    env: impl Fn(&str) -> Option<String>,
) -> Option<ExplicitFrontendThreads> {
    let docs = config_docs_for_thread_scan(cwd, overrides, config_texts);
    let mut result = if let Some(val) = env("CARGO_ENCODED_RUSTFLAGS") {
        rustflags_frontend_threads(val.split('\x1f'))
    } else if let Some(val) = env("RUSTFLAGS") {
        rustflags_frontend_threads(val.split_whitespace())
    } else {
        let active: Vec<&str> = if targets.is_empty() { vec![host] } else { targets.iter().map(String::as_str).collect() };
        let mut found = None;
        visit_target_and_build_rustflags(&active, &docs, &env, target_table_key_matches, |toks| {
            if let Some(e) = rustflags_frontend_threads(toks.iter().copied()) { found = Some(e); }
        });
        found
    };
    if let Some(flags) = manifest_profile_rustflags
        && let Some(e) = rustflags_frontend_threads(flags.iter().map(String::as_str))
    {
        result = Some(e);
    }
    if let Some(e) = profile_rustflags_from_docs(&docs, profile_name) {
        result = Some(e);
    }
    let profile_var = format!("CARGO_PROFILE_{}_RUSTFLAGS", profile_name.to_uppercase().replace('-', "_"));
    if let Some(val) = env(&profile_var) && let Some(e) = rustflags_frontend_threads(val.split_whitespace()) {
        result = Some(e);
    }
    if subcommand == Some("rustc")
        && let Some(pos) = cargo_args.iter().position(|a| a == "--")
        && let Some(e) = rustflags_frontend_threads(cargo_args[pos + 1..].iter().map(String::as_str))
    {
        result = Some(e);
    }
    result
}

fn verbose_frontend_threads_label(threads: Option<usize>, explicit: Option<ExplicitFrontendThreads>) -> String {
    match explicit {
        Some(ExplicitFrontendThreads::Count(n)) => n.to_string(),
        Some(ExplicitFrontendThreads::Passthrough) => "user".to_string(),
        None => threads.unwrap_or(1).to_string(),
    }
}

const FORGE_TRACE_ENV: &str = "FORGE_TRACE";

fn trace_enables(val: Option<&OsStr>, target: &str) -> bool {
    val.and_then(OsStr::to_str).is_some_and(|s| {
        s.split(',').any(|p| {
            let p = p.trim();
            p.eq_ignore_ascii_case(target) || p.eq_ignore_ascii_case("all") || p == "1"
        })
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
enum FrontSpan {
    ArgsAndAlias = 0,
    StoreAndToolchain = 1,
    PowerAndSession = 2,
    ChooseBackend = 3,
    ManifestAndProfile = 4,
    FpInvalidate = 5,
    ColdAndFrontend = 6,
    SchedulerStart = 7,
    CargoWait = 8,
    PostCargo = 9,
}

impl FrontSpan {
    const COUNT: usize = 10;
    const ALL: [(FrontSpan, &'static str); Self::COUNT] = [
        (FrontSpan::ArgsAndAlias, "args_and_alias"),
        (FrontSpan::StoreAndToolchain, "store_and_toolchain"),
        (FrontSpan::PowerAndSession, "power_and_session"),
        (FrontSpan::ChooseBackend, "choose_backend"),
        (FrontSpan::ManifestAndProfile, "manifest_and_profile"),
        (FrontSpan::FpInvalidate, "fp_invalidate"),
        (FrontSpan::ColdAndFrontend, "cold_and_frontend"),
        (FrontSpan::SchedulerStart, "scheduler_start"),
        (FrontSpan::CargoWait, "cargo_wait"),
        (FrontSpan::PostCargo, "post_cargo"),
    ];
}

struct FrontTraceInner {
    started: Instant,
    active: Option<(FrontSpan, Instant)>,
    spans: [Duration; FrontSpan::COUNT],
}

/// Opt-in startup span tracer (`FORGE_TRACE=front|all|1`). Zero-overhead when `None`.
struct FrontTrace(Option<FrontTraceInner>);

impl FrontTrace {
    fn from_env() -> Self { Self::from_var(std::env::var_os(FORGE_TRACE_ENV).as_deref()) }

    fn from_var(val: Option<&OsStr>) -> Self {
        Self(trace_enables(val, "front").then(|| FrontTraceInner {
            started: Instant::now(),
            active: None,
            spans: [Duration::ZERO; FrontSpan::COUNT],
        }))
    }

    fn enter(&mut self, span: FrontSpan) {
        if let Some(inner) = self.0.as_mut() {
            let now = Instant::now();
            if let Some((prev, start)) = inner.active.replace((span, now)) {
                inner.spans[prev as usize] += now.saturating_duration_since(start);
            }
        }
    }

    fn pause(&mut self) {
        if let Some(inner) = self.0.as_mut() && let Some((prev, start)) = inner.active.take() {
            inner.spans[prev as usize] += start.elapsed();
        }
    }

    fn disarm(&mut self) { self.0 = None; }

    fn format_summary(&mut self) -> Option<String> {
        use std::fmt::Write as _;
        self.pause();
        let inner = self.0.as_ref()?;
        let mut out = String::from("forge: trace front (ms):\n");
        for (span, name) in FrontSpan::ALL {
            let _ = writeln!(out, "  {name:<20} {:>8.2} ms", inner.spans[span as usize].as_secs_f64() * 1e3);
        }
        let _ = writeln!(out, "  {:<20} {:>8.2} ms", "total", inner.started.elapsed().as_secs_f64() * 1e3);
        Some(out)
    }

    fn finish(&mut self) {
        if let Some(summary) = self.format_summary() { eprint!("{summary}"); }
        self.0 = None;
    }

    fn finish_noop_hit(&mut self, hit_elapsed: Duration) {
        if let Some(inner) = self.0.take() {
            eprint!(
                "forge: trace front (ms):\n  {:<20} {:>8.2} ms\n  {:<20} {:>8.2} ms\n",
                "noop_seal_hit", hit_elapsed.as_secs_f64() * 1e3,
                "total", inner.started.elapsed().as_secs_f64() * 1e3,
            );
        }
    }
}

impl Drop for FrontTrace {
    fn drop(&mut self) { self.finish(); }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ThreadsScope { Every, Forge, None }

fn frontend_threads_scope(nightly: bool, stable_bootstrap: bool, bootstrap_disabled: bool) -> ThreadsScope {
    if bootstrap_disabled { ThreadsScope::None }
    else if nightly { ThreadsScope::Every }
    else if stable_bootstrap { ThreadsScope::Forge }
    else { ThreadsScope::None }
}

fn threads_probe_cache(rustc: &Path, version: &str) -> Option<PathBuf> {
    let canon = rustc.canonicalize().ok()?;
    let mut h = Hasher::derive_key("forge store v3 rustc threads");
    h.field(version);
    tool_file_identity(&canon, &mut h)?;
    if let Some((_, drivers)) = direct_toolchain_binary(&canon) {
        for driver in drivers { h.field(driver); }
    }
    Some(store::forge_home().join("cache").join(format!("rustc-threads-{}", &h.hex()[..24])))
}

fn stable_parallel_frontend(rustc: &Path, version: &str, dir: &Path) -> bool {
    match threads_probe_cache(rustc, version) {
        Some(cache) => remembered_answer(&cache, || probe_parallel_frontend_in(rustc, Some(dir), THREADS_PROBE_TIMEOUT)),
        None => probe_parallel_frontend_in(rustc, Some(dir), THREADS_PROBE_TIMEOUT).unwrap_or(false),
    }
}

fn remembered_answer(cache: &Path, ask: impl FnOnce() -> Option<bool>) -> bool {
    match fs::read_to_string(cache).as_deref() {
        Ok("1") => return true,
        Ok("0") => return false,
        _ => {}
    }
    let Some(answer) = ask() else { return false };
    let _ = write_cache_atomic(cache, if answer { "1" } else { "0" });
    answer
}

const THREADS_PROBE_TIMEOUT: Duration = Duration::from_secs(30);

#[cfg(all(test, unix))]
fn probe_parallel_frontend(rustc: &Path, timeout: Duration) -> Option<bool> {
    probe_parallel_frontend_in(rustc, None, timeout)
}

fn probe_parallel_frontend_in(rustc: &Path, dir: Option<&Path>, timeout: Duration) -> Option<bool> {
    let out = crate::private_tmp::PrivateDir::new("threads-probe").ok()?;
    let mut cmd = Command::new(rustc);
    cmd.args(["-Zthreads=2", "--crate-type=lib", "--crate-name=forge_threads_probe", "--emit=metadata", "--out-dir"])
        .arg(out.path()).arg("-")
        .env("RUSTC_BOOTSTRAP", "1")
        .env_remove("MAKEFLAGS").env_remove("MFLAGS").env_remove("CARGO_MAKEFLAGS").env_remove("RUSTC_LOG")
        .stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped());
    if let Some(dir) = dir.filter(|d| d.is_dir()) { cmd.current_dir(dir); }
    let mut child = crate::child::spawn(&mut cmd).ok()?;
    let stderr = child.stderr.take();
    let said = std::thread::spawn(move || {
        let mut text = Vec::new();
        if let Some(mut s) = stderr { let _ = s.read_to_end(&mut text); }
        text
    });
    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if start.elapsed() < timeout => std::thread::sleep(Duration::from_millis(5)),
            Ok(None) => { let _ = child.kill(); let _ = child.wait(); return None; }
            Err(_) => return None,
        }
    };
    status.code()?;
    let said = said.join().unwrap_or_default();
    if status.success() && said.iter().all(u8::is_ascii_whitespace) { return Some(true); }
    let text = String::from_utf8_lossy(&said);
    (text.contains("threads") || text.contains("only accepted on the nightly compiler") || text.contains("unknown unstable option")).then_some(false)
}

fn fallback_warning(krate: &str, reason: &str, earlier: bool) -> String {
    if let Some(what) = reason.strip_prefix(crate::wrapper::HOST_REASON) {
        let what = format!("the proc-macro `{krate}`, compiled by the Forge backend, {what}");
        return if earlier {
            format!("forge: warning: {what} in an earlier build: `{krate}` and the host libraries it links are compiled with LLVM")
        } else {
            format!("forge: warning: {what}: using LLVM for it and for the host libraries it links, and continuing the build")
        };
    }
    if let Some(mac) = reason.strip_prefix(crate::wrapper::HOST_LIB_REASON) {
        return format!("forge: warning: `{krate}` (a host library of the proc-macro {mac}) is compiled with LLVM");
    }
    if let Some(what) = restored_crash(krate, reason) {
        return format!("forge: warning: {what}: using LLVM for that crate in this build only, and continuing");
    }
    let what = backend_failure(krate, reason);
    if earlier {
        format!("forge: warning: {what} in an earlier build: `{krate}` is compiled with LLVM")
    } else {
        format!("forge: warning: {what}: using LLVM for that crate and continuing the build")
    }
}

fn retry_warnings(log: &str, warned: &mut Vec<String>) -> Vec<String> {
    let mut out = Vec::new();
    for line in log.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        if f[0] != crate::wrapper::LLVM_RETRY || f.len() < 2 || warned.iter().any(|w| w == f[1]) {
            continue;
        }
        out.push(fallback_warning(f[1], f.get(4).unwrap_or(&""), false));
        warned.push(f[1].to_string());
    }
    out
}

fn lto_off_warning(profile: &str, lto: Option<&str>, user_set_lto: bool) -> Option<String> {
    (lto == Some("off") && !user_set_lto).then(|| format!(
        "forge: warning: profile `{profile}` sets lto = \"off\": rustc then skips Forge's per-crate merge of codegen units and whole-program mode, \
         which makes binaries larger; use `lto = false` to keep the per-crate merge, or remove the key for whole-program mode too \
         (set FORGE_LTO=local for per-crate merge without whole-program mode, FORGE_LTO=1/auto for whole-program mode, or FORGE_LTO=0 to keep \"off\" and silence this)"
    ))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LtoPlan {
    forge_lto: Option<Option<&'static str>>,
    force_cargo_lto_false: bool,
    warn_lto_off: bool,
}

fn plan_forge_lto(profile_release: bool, generates_code: bool, profile_lto: Option<&str>, user_forge_lto: Option<&str>) -> LtoPlan {
    let user_set_lto = user_forge_lto.is_some();
    let is_local = user_forge_lto == Some("local");
    let user_enables_lto = user_forge_lto.is_some_and(|v| !v.is_empty() && v != "0");
    let forge_lto = if is_local {
        Some(None)
    } else if user_set_lto {
        None
    } else {
        match profile_lto {
            Some("false" | "off") => None,
            Some(_) => Some(Some("1")),
            None if profile_release => Some(Some("auto")),
            None => None,
        }
    };
    LtoPlan {
        forge_lto,
        force_cargo_lto_false: profile_lto != Some("off") || is_local || user_enables_lto,
        warn_lto_off: profile_release && generates_code && profile_lto == Some("off") && !user_set_lto,
    }
}

impl LtoPlan {
    fn apply_cargo_lto(self, cmd: &mut Command, args: &mut Vec<String>, parsed: &CargoArgs, var: &str) {
        let profile = &parsed.profile;
        if profile.contains(['-', '_']) && profile_dir_name(profile).is_some() {
            let value = if self.force_cargo_lto_false {
                "false"
            } else if effective_env(cmd, var).as_deref() == Some(OsStr::new("off")) {
                "'off'"
            } else {
                return;
            };
            cmd.env_remove(var);
            args.insert(parsed.subcommand_at + 1, format!("--config=profile.'{profile}'.lto={value}"));
        } else if self.force_cargo_lto_false {
            cmd.env(var, "false");
        }
    }
}

fn exdev_note(text: &str) -> Option<String> {
    let store = text.lines().find_map(|l| l.strip_prefix("exdev\t")).filter(|s| !s.is_empty())?;
    Some(format!("forge: note: store ({store}) and target are on different filesystems; reflinks disabled — move store with 'forge store config set --project <path>'"))
}

fn show_build_summary(parsed: &CargoArgs) -> bool {
    !parsed.quiet && !matches!(parsed.subcommand.as_deref(), Some("run" | "r"))
}

fn memory_notes(text: &str) -> Vec<String> {
    use crate::size::human;
    let (mut units, mut ms, mut low, mut budget) = (0u64, 0u64, None::<u64>, None::<u64>);
    let mut heavy = BTreeMap::<u64, (u64, u64)>::new();
    for line in text.lines() {
        let mut f = line.split('\t');
        let (Some(k), Some(_), Some(val), Some(wait), Some(why), None) = (f.next(), f.next(), f.next(), f.next(), f.next(), f.next()) else { continue };
        if k != scheduler::MEMORY_WAIT { continue; }
        let (Ok(val), Ok(wait)) = (val.parse::<u64>(), wait.parse::<u64>()) else { continue };
        match why {
            "low" => low = Some(low.map_or(val, |b| b.min(val))),
            "budget" => budget = Some(val),
            "heavy" if val > 0 => {
                let (c, t) = heavy.entry(val).or_default();
                *c += 1;
                *t = t.saturating_add(wait);
                continue;
            }
            _ => continue,
        }
        units += 1;
        ms = ms.saturating_add(wait);
    }
    let secs = ms as f64 / 1000.0;
    let pressure = match (low, budget) {
        (Some(avail), Some(b)) => Some(format!("forge: note: memory ran low ({} available) and the scheduler's memory budget ({}) was full, so fewer rustc ran at once: {units} waited {secs:.1} s in all. FORGE_MAX_MEMORY sets the budget, FORGE_SCHEDULER_MEM=0 turns the memory limit off", human(avail), human(b))),
        (Some(avail), None) => Some(format!("forge: note: memory ran low ({} available), so fewer rustc ran at once: {units} waited {secs:.1} s for it in all. FORGE_SCHEDULER_MEM=0 turns the memory limit off", human(avail))),
        (None, Some(b)) => Some(format!("forge: note: {units} rustc waited {secs:.1} s in all to fit the scheduler's memory budget ({}). FORGE_MAX_MEMORY sets it, FORGE_SCHEDULER_MEM=0 turns the limit off", human(b))),
        (None, None) => None,
    };
    let mut notes: Vec<_> = pressure.into_iter().collect();
    for (limit, (count, total)) in heavy {
        notes.push(format!("forge: note: {count} rustc waited {:.1} s in all because the scheduler limited heavy crates to {limit} at a time. FORGE_SCHEDULER_MEM=0 turns the memory limit off", total as f64 / 1000.0));
    }
    notes
}

fn s3_note(text: &str) -> Option<String> {
    let (mut first_reason, mut count) = (None, 0u64);
    for line in text.lines() {
        let mut f = line.split('\t');
        let (Some("s3-err"), Some(_), Some(_), Some(_), Some(detail), None) = (f.next(), f.next(), f.next(), f.next(), f.next(), f.next()) else { continue };
        if first_reason.is_none() && !detail.is_empty() { first_reason = Some(detail); }
        count += 1;
    }
    let reason = first_reason?;
    Some(if count > 1 {
        format!("forge: warning: remote S3 cache error ({reason}; +{} more); fell back to local compilation", count - 1)
    } else {
        format!("forge: warning: remote S3 cache error ({reason}); fell back to local compilation")
    })
}

fn restored_crash(krate: &str, reason: &str) -> Option<String> {
    let how = reason.strip_prefix(crate::wrapper::RESTORED_REASON)?;
    Some(format!("rustc crashed on `{krate}` with an incremental session restored from the store (it {how})"))
}

fn backend_failure(krate: &str, reason: &str) -> String {
    match reason.strip_prefix(crate::wrapper::PANIC_REASON) {
        Some(p) => format!("the Forge backend panicked on `{krate}` ({p})"),
        None => format!("the Forge backend cannot compile `{krate}` yet ({reason})"),
    }
}

fn host_macros(parsed: &CargoArgs, env: Option<&str>) -> (bool, bool) {
    if let Some(on) = parsed.host_macros { return (on, true); }
    match env.map(str::trim).filter(|v| !v.is_empty()) {
        Some(v) => (!["0", "false", "no", "off"].iter().any(|off| v.eq_ignore_ascii_case(off)), true),
        None => (true, false),
    }
}

fn no_llvm_fallback(parsed: &CargoArgs) -> bool {
    parsed.no_llvm_fallback || std::env::var("FORGE_NO_LLVM_FALLBACK").is_ok_and(|v| !v.is_empty() && v != "0")
}

fn refused_error(why: &str) -> String {
    format!("forge: error: {why}, and --no-llvm-fallback forbids that (drop the option to allow LLVM)")
}

fn refuse(errors: Vec<String>, link_tools: LinkTools, rustc_version: String) -> CargoRun {
    for error in &errors { eprintln!("{error}"); }
    link_tools.remove();
    CargoRun { code: 101, stdout: String::new(), rustc_version }
}

fn runs_doctests(parsed: &CargoArgs) -> bool {
    if !matches!(parsed.subcommand.as_deref(), Some("test" | "t")) { return false; }
    let (mut no_run, mut doc, mut selected) = (false, false, false);
    for arg in parsed.cargo.iter().skip(parsed.subcommand_at + 1).take_while(|a| *a != "--") {
        match arg.split_once('=').map_or(arg.as_str(), |(f, _)| f) {
            "--no-run" => no_run = true,
            "--doc" => doc = true,
            "--lib" | "--bins" | "--bin" | "--tests" | "--test" | "--examples" | "--example" | "--benches" | "--bench" | "--all-targets" => selected = true,
            _ => {}
        }
    }
    !no_run && (doc || !selected)
}

fn whole_build_refusal(llvm: &Llvm) -> Option<String> {
    match llvm {
        Llvm::NoCode => None,
        Llvm::Expected(why) if why == "--llvm" => Some("forge: error: --llvm and --no-llvm-fallback contradict each other".into()),
        Llvm::Expected(why) | Llvm::Broken(why) => Some(refused_error(&format!("this build would compile everything with LLVM ({why})"))),
    }
}

fn explain_misses(parsed: &CargoArgs) -> bool {
    parsed.explain_misses || std::env::var_os("FORGE_EXPLAIN_MISSES").is_some_and(|v| !v.is_empty() && v != "0")
}

fn summarize(text: &str) -> Option<String> {
    let (mut hits, mut hit_bytes, mut hit_ms, mut misses, mut stored) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut cloned, mut hardlinked, mut copied) = (false, false, false);
    let (mut native_hits, mut native_misses, mut s3_hits, mut s3_puts) = (0u64, 0u64, 0u64, 0u64);
    let mut backend_reused = std::collections::BTreeSet::new();
    for line in text.lines() {
        let mut f = line.split('\t');
        let (Some(kind), Some(krate), Some(bytes), Some(ms), Some(detail), None) =
            (f.next(), f.next(), f.next(), f.next(), f.next(), f.next())
        else { continue };
        match kind {
            "hit" => {
                hits += 1;
                hit_bytes += bytes.parse::<u64>().unwrap_or(0);
                hit_ms += ms.parse::<u64>().unwrap_or(0);
                match detail { "clone" => cloned = true, "hardlink" => hardlinked = true, _ => copied = true }
            }
            "miss" => { misses += 1; stored += detail.starts_with("stored") as u64; }
            "cc-hit" => native_hits += 1,
            "cc-miss" => native_misses += 1,
            "s3-hit" => s3_hits += 1,
            "s3-put" => s3_puts += 1,
            crate::wrapper::BACKEND_REUSE_EVENT => { backend_reused.insert(krate); }
            _ => {}
        }
    }
    if hits + misses == 0 { return None; }
    let how = match (cloned, hardlinked, copied) {
        (_, true, false) => "hardlinked, no extra disk",
        (_, true, true) => "hardlinked & copied",
        (_, false, true) => "copied",
        (_, false, false) => "cloned, no extra disk",
    };
    let mut s = format!("forge: {} from the store", counted(hits, "unit", "units"));
    if hits > 0 { s += &format!(" ({} {how}; {:.1} s of rustc skipped)", human(hit_bytes), hit_ms as f64 / 1000.0); }
    s += &format!(", {misses} compiled ({stored} added to the store)");
    if !backend_reused.is_empty() {
        s += &format!("; backend: {} reused optimized code", counted(backend_reused.len() as u64, "compiled unit", "compiled units"));
    }
    if s3_hits + s3_puts > 0 {
        s += &format!("; remote S3: {}, {s3_puts} uploaded", counted(s3_hits, "hit", "hits"));
    }
    if native_hits + native_misses > 0 {
        s += &format!("; C/C++: {} reused, {native_misses} compiled", counted(native_hits, "object", "objects"));
    }
    Some(s)
}

fn compiled_anything(log: &str) -> bool {
    log.lines().any(|line| line.starts_with("miss\t") || line.starts_with("cc-miss\t"))
}

fn auto_gc_roots(store_root: &Path) -> Vec<PathBuf> {
    vec![store_root.to_path_buf(), #[cfg(unix)] crate::native_objects::default_root()]
}

fn auto_gc_due(roots: &[PathBuf]) -> bool {
    roots.iter().any(|root| Store::new(root).auto_gc_due())
}

fn collect_after_build(store_root: &Path) {
    let home = store::forge_home();
    Store::new(store_root).maybe_gc_incremental(store::resolve_incr_max_size(&home));
    let Ok(Some((_, cfg))) = store::load_trusted_config_strict(&home) else { return };
    if cfg.max_size.is_none() || !auto_gc_due(&auto_gc_roots(store_root)) { return; }
    let Ok(exe) = std::env::current_exe() else { return };
    let mut cmd = Command::new(exe);
    cmd.args(["store", "gc", "--auto"]).env("FORGE_STORE", store_root)
        .stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut cmd, 0);
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(&mut cmd, 0x0000_0200 | 0x0800_0000);
    if let Ok(mut child) = crate::child::spawn(&mut cmd) {
        std::thread::spawn(move || child.wait());
    }
}

pub fn cargo(args: &[String]) -> i32 { cargo_with(args, None) }

const ENV_FROM_PLUGIN: &str = "__FORGE_FROM_PLUGIN";
const ENV_PLUGIN_TOOLCHAIN: &str = "__FORGE_PLUGIN_TOOLCHAIN";
const ENV_INHERITED_RUSTUP_TOOLCHAIN: &str = "__FORGE_INHERITED_RUSTUP_TOOLCHAIN";

const PLUGIN_TOOL_VARS: &[(&str, &str, bool)] = &[
    ("RUSTC", "__FORGE_INHERITED_RUSTC", false),
    ("CARGO_BUILD_RUSTC", "__FORGE_INHERITED_CARGO_BUILD_RUSTC", false),
    ("RUSTC_WRAPPER", "__FORGE_INHERITED_RUSTC_WRAPPER", true),
    ("RUSTC_WORKSPACE_WRAPPER", "__FORGE_INHERITED_RUSTC_WORKSPACE_WRAPPER", true),
    ("CARGO_BUILD_RUSTC_WRAPPER", "__FORGE_INHERITED_CARGO_BUILD_RUSTC_WRAPPER", true),
    ("CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER", "__FORGE_INHERITED_CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER", true),
    ("RUSTDOC", "__FORGE_INHERITED_RUSTDOC", false),
    ("CARGO_BUILD_RUSTDOC", "__FORGE_INHERITED_CARGO_BUILD_RUSTDOC", false),
];

pub(crate) fn from_plugin() -> bool {
    std::env::var_os(ENV_FROM_PLUGIN).is_some_and(|v| !v.is_empty())
}

fn clear_plugin_env(cmd: &mut Command) {
    cmd.env_remove(ENV_FROM_PLUGIN).env_remove(ENV_PLUGIN_TOOLCHAIN).env_remove(ENV_INHERITED_RUSTUP_TOOLCHAIN);
    for &(_, snapshot, _) in PLUGIN_TOOL_VARS { cmd.env_remove(snapshot); }
    if let Some(cargo) = std::env::var_os("CARGO").filter(|v| !v.is_empty())
        && let Ok(exe) = std::env::current_exe()
        && resolve_tool(&cargo).is_some_and(|p| same_program(&p, &exe))
    {
        cmd.env_remove("CARGO");
    }
}

fn encode_inherited_var(val: &OsStr) -> OsString {
    let mut out = OsString::with_capacity(val.len() + 1);
    out.push("=");
    out.push(val);
    out
}

fn var_changed_by_plugin_with(var_val: Option<&OsStr>, inherited_encoded: Option<&OsStr>, self_exe: Option<&Path>, treat_empty_as_override: bool) -> bool {
    let Some(val) = var_val else {
        return inherited_encoded.is_some_and(|inh| !inh.is_empty() && inh != OsStr::new("="));
    };
    if val.is_empty() && !treat_empty_as_override { return false; }
    if inherited_encoded.is_some_and(|inh| inh == encode_inherited_var(val)) { return false; }
    if !val.is_empty() && let Some(exe) = self_exe && resolve_tool(val).is_some_and(|p| same_program(&p, exe)) {
        return false;
    }
    true
}

fn plugin_custom_tool_override() -> bool {
    if !from_plugin() { return false; }
    let self_exe = std::env::current_exe().ok();
    PLUGIN_TOOL_VARS.iter().any(|&(var, inh, treat_empty)| {
        var_changed_by_plugin_with(std::env::var_os(var).as_deref(), std::env::var_os(inh).as_deref(), self_exe.as_deref(), treat_empty)
    })
}

fn plugin_explicit_toolchain_with(is_from_plugin: bool, plugin_tc: Option<&str>, inherited_rustup_tc: Option<&str>, current_rustup_tc: Option<&str>) -> Option<String> {
    if !is_from_plugin { return None; }
    fn clean(s: Option<&str>) -> Option<&str> {
        s.map(str::trim).filter(|s| !s.is_empty())
    }
    let (current, plugin, inherited) = (clean(current_rustup_tc), clean(plugin_tc), clean(inherited_rustup_tc));
    if let Some(tc) = plugin {
        return Some(current.filter(|&c| c != tc).unwrap_or(tc).to_string());
    }
    current.filter(|&c| Some(c) != inherited).map(str::to_string)
}

fn plugin_explicit_toolchain() -> Option<String> {
    plugin_explicit_toolchain_with(
        from_plugin(),
        std::env::var(ENV_PLUGIN_TOOLCHAIN).ok().as_deref(),
        std::env::var(ENV_INHERITED_RUSTUP_TOOLCHAIN).ok().as_deref(),
        std::env::var("RUSTUP_TOOLCHAIN").ok().as_deref(),
    )
}

fn exec_pass_through_cargo(args: &[String], parsed: &CargoArgs, cargo_bin: &Path, timings_log: Option<&Path>, prefer_resolved_toolchain: bool) -> i32 {
    let resolved_tc = (prefer_resolved_toolchain).then(|| {
        let tc_name = parsed.toolchain.as_deref()?;
        find_toolchain_in(Some(tc_name), &invocation_dir(parsed)).ok()
    }).flatten();
    let mut cmd = if let Some(tc) = &resolved_tc {
        let mut c = Command::new(tc.cargo());
        if tc.name().is_some() && let Some(name) = tc.sysroot().file_name() {
            c.env("RUSTUP_TOOLCHAIN", name);
        }
        c.args(if args.first().is_some_and(|a| a.starts_with('+')) { &args[1..] } else { args });
        c
    } else {
        let mut c = Command::new(cargo_bin);
        c.args(args);
        c
    };
    clear_plugin_env(&mut cmd);
    if offline_mode() && std::env::var_os("CARGO_NET_OFFLINE").is_none() { cmd.env("CARGO_NET_OFFLINE", "true"); }
    if let Some(log) = timings_log { cmd.env(crate::timings::ENV, log); }
    finish(crate::child::status(&mut cmd))
}

pub fn cargo_with(args: &[String], timings_log: Option<&Path>) -> i32 {
    let mut trace = FrontTrace::from_env();
    let noop_state = if let Some(eligible) = crate::noop_seal::check_eligible(args, timings_log) {
        let hit_start = Instant::now();
        match crate::noop_seal::try_fast_path(eligible) {
            crate::noop_seal::FastPathProbe::HitExitZero => { trace.finish_noop_hit(hit_start.elapsed()); return 0; }
            crate::noop_seal::FastPathProbe::RunNormal(state) => Some(*state),
        }
    } else {
        None
    };
    trace.enter(FrontSpan::ArgsAndAlias);
    let (mut parsed, is_plain_alias, expanded_external) = match expand_alias_outcome(args) {
        AliasExpansion::Build(p) => (*p, true, None),
        AliasExpansion::External(expanded) => (parse_cargo_args(&expanded.args), false, Some(expanded)),
        AliasExpansion::Plain => (parse_cargo_args(args), true, None),
        AliasExpansion::None => (parse_cargo_args(args), false, None),
    };
    let (effective_args, alias_starts) = expanded_external.as_ref().map_or((args, &[][..]), |e| (&e.args[..], &e.alias_starts[..]));
    if parsed.toolchain.is_none() { parsed.toolchain = plugin_explicit_toolchain(); }
    parsed.timings_log = timings_log.map(Path::to_path_buf);
    let kind = parsed.subcommand.as_deref().map_or(Kind::Plain, kind_of);
    trace.pause();
    if plugin_custom_tool_override() {
        trace.disarm();
        if kind != Kind::Plain && no_llvm_fallback(&parsed) {
            eprintln!("{}", refused_error("a cargo subcommand overrode RUSTC/RUSTC_WRAPPER/RUSTDOC and would bypass Forge"));
            return 101;
        }
        return exec_pass_through_cargo(args, &parsed, &pass_through_cargo(), timings_log, true);
    }
    if kind == Kind::Plain {
        trace.disarm();
        let builtin = parsed.subcommand.as_deref().is_some_and(|sub| PLAIN_BUILTINS.contains(&sub));
        let cargo_bin = pass_through_cargo();
        let resolve_tc_bin = |tc: Option<&str>| {
            tc.and_then(|tc| find_toolchain_in(Some(tc), &invocation_dir(&parsed)).ok()?.cargo().parent().map(Path::to_path_buf))
        };
        if !builtin && !is_plain_alias
            && let Some(ext) = direct_external_subcommand(effective_args, alias_starts)
            && let Ok(forge_exe) = std::env::current_exe()
            && let Some(plugin) = find_external_subcommand(ext.subcommand, &cargo_bin, resolve_tc_bin(ext.toolchain.or(parsed.toolchain.as_deref())).as_deref())
        {
            if let Err(code) = check_cargo_globals(&cargo_bin, &ext) { return code; }
            let mut cmd = Command::new(plugin);
            cmd.args(ext.args).env("CARGO", forge_exe).env(ENV_FROM_PLUGIN, "1");
            if let Some(dir) = ext.directory { cmd.current_dir(dir); }
            if !from_plugin() {
                for &(var, snapshot, _) in PLUGIN_TOOL_VARS {
                    match std::env::var_os(var) {
                        Some(v) => { cmd.env(snapshot, encode_inherited_var(&v)); }
                        None => { cmd.env_remove(snapshot); }
                    }
                }
                match std::env::var_os("RUSTUP_TOOLCHAIN") {
                    Some(v) => { cmd.env(ENV_INHERITED_RUSTUP_TOOLCHAIN, v); }
                    None => { cmd.env_remove(ENV_INHERITED_RUSTUP_TOOLCHAIN); }
                }
            }
            if let Some(tc) = ext.toolchain { cmd.env("RUSTUP_TOOLCHAIN", tc).env(ENV_PLUGIN_TOOLCHAIN, tc); }
            if ext.no_llvm_fallback { cmd.env("FORGE_NO_LLVM_FALLBACK", "1"); }
            if let Some(hm) = ext.host_macros { cmd.env("FORGE_HOST_MACROS", if hm { "1" } else { "0" }); }
            if ext.explain_misses { cmd.env("FORGE_EXPLAIN_MISSES", "1"); }
            if offline_mode() && std::env::var_os("CARGO_NET_OFFLINE").is_none() { cmd.env("CARGO_NET_OFFLINE", "true"); }
            if let Some(log) = timings_log { cmd.env(crate::timings::ENV, log); }
            return finish(crate::child::status(&mut cmd));
        }
        if !builtin && !is_plain_alias && no_llvm_fallback(&parsed)
            && let Some(sub) = parsed.subcommand.as_deref()
            && find_external_subcommand(sub, &cargo_bin, resolve_tc_bin(parsed.toolchain.as_deref()).as_deref()).is_some()
        {
            eprintln!("{}", refused_error(&format!("external subcommand `{sub}` would run through plain cargo and bypass Forge (move the flags before `{sub}` after it)")));
            return 101;
        }
        let args = if builtin { without_forge_flags(args) } else { args.to_vec() };
        if !from_plugin() && !parsed.quiet && non_proxy_cargo(&cargo_bin)
            && let Ok(tc) = find_toolchain_in(parsed.toolchain.as_deref(), &invocation_dir(&parsed))
            && let Some(notice) = cargo_notice(tc.cargo(), &cargo_bin)
        {
            eprintln!("forge: {notice}");
        }
        return exec_pass_through_cargo(&args, &parsed, &cargo_bin, timings_log, from_plugin());
    }
    if parsed.subcommand.as_deref() == Some("install") {
        trace.disarm();
        if let Some(code) = crate::install::run(&mut parsed) { return code; }
        trace = FrontTrace::from_env();
    }
    let noop_state = matches!(kind, Kind::Codegen | Kind::Check).then_some(noop_state).flatten();
    run_cargo_traced(&parsed, kind, false, trace, noop_state).code
}

const PLAIN_BUILTINS: &[&str] = &[
    "add", "clean", "config", "fetch", "generate-lockfile", "git-checkout", "help", "info", "init", "locate-project",
    "login", "logout", "metadata", "new", "owner", "pkgid", "read-manifest", "remove", "report", "rm", "search", "tree",
    "uninstall", "update", "vendor", "verify-project", "version", "yank",
];

#[derive(Debug, PartialEq, Eq)]
struct DirectExternal<'a> {
    subcommand: &'a str,
    toolchain: Option<&'a str>,
    args: &'a [String],
    no_llvm_fallback: bool,
    host_macros: Option<bool>,
    explain_misses: bool,
    globals: Vec<&'a str>,
    alias_globals: Vec<Vec<&'a str>>,
    directory: Option<&'a str>,
}

fn direct_external_subcommand<'a>(args: &'a [String], mut alias_starts: &[usize]) -> Option<DirectExternal<'a>> {
    let (mut i, toolchain) = match args.first().and_then(|a| a.strip_prefix('+')).filter(|t| !t.is_empty()) {
        Some(tc) => (1, Some(tc)),
        None => (0, None),
    };
    let (mut no_llvm_fallback, mut host_macros, mut explain_misses, mut directory) = (false, None, false, None);
    let (mut typed, mut alias_globals) = (Vec::new(), Vec::with_capacity(alias_starts.len()));
    while let Some(arg) = args.get(i).map(String::as_str) {
        while alias_starts.first() == Some(&i) {
            alias_globals.push(Vec::new());
            alias_starts = &alias_starts[1..];
        }
        let command_line = alias_globals.is_empty();
        let globals = alias_globals.last_mut().unwrap_or(&mut typed);
        match arg {
            "--quiet" | "--verbose" | "--offline" | "--locked" | "--frozen" => { globals.push(arg); i += 1; }
            a if a.strip_prefix('-').is_some_and(|f| !f.is_empty() && f.chars().all(|c| matches!(c, 'q' | 'v'))) => { globals.push(arg); i += 1; }
            "-Zhelp" | "-Z=help" => return None,
            "--color" | "--config" | "-C" | "-Z" => {
                let value = args.get(i + 1)?;
                if arg == "-Z" && value == "help" { return None; }
                if arg == "-C" && command_line { directory = Some(value.as_str()); }
                globals.extend([arg, value.as_str()]);
                i += 2;
            }
            a if ["--color=", "--config=", "-C", "-Z"].iter().any(|flag| a.starts_with(flag)) => {
                if command_line && let Some(dir) = a.strip_prefix("-C") { directory = Some(dir.strip_prefix('=').unwrap_or(dir)); }
                globals.push(arg);
                i += 1;
            }
            "--no-llvm-fallback" => { no_llvm_fallback = true; i += 1; }
            "--host-macros" => { host_macros = Some(true); i += 1; }
            "--no-host-macros" => { host_macros = Some(false); i += 1; }
            "--explain-misses" => { explain_misses = true; i += 1; }
            a if a.starts_with('-') || a.starts_with('+') => return None,
            sub => {
                if kind_of(sub) != Kind::Plain || PLAIN_BUILTINS.contains(&sub) { return None; }
                return Some(DirectExternal {
                    subcommand: sub, toolchain, args: &args[i..], no_llvm_fallback, host_macros, explain_misses,
                    globals: typed, alias_globals, directory,
                });
            }
        }
    }
    None
}

fn check_cargo_globals(cargo_bin: &Path, ext: &DirectExternal) -> Result<(), i32> {
    let check = |globals: &[&str], dir: Option<&str>, action: &str, verbosity: Option<&str>| {
        let mut cmd = Command::new(cargo_bin);
        if let Some(tc) = ext.toolchain { cmd.arg(format!("+{tc}")); }
        if let Some(dir) = dir { cmd.current_dir(dir); }
        cmd.args(globals).arg(action).args(verbosity).stdout(Stdio::null());
        clear_plugin_env(&mut cmd);
        match finish(crate::child::status(&mut cmd)) { 0 => Ok(()), code => Err(code) }
    };
    let trivial = |flags: &[&str]| matches!(flags, [] | ["-q" | "--quiet" | "-v" | "--verbose"]);
    if !trivial(&ext.globals) { check(&ext.globals, None, "version", None)?; }
    let Some((last, intermediate)) = ext.alias_globals.split_last() else { return Ok(()) };
    for flags in intermediate {
        if !trivial(flags) { check(flags, ext.directory, "--help", None)?; }
    }
    let mut flags = Cow::Borrowed(last);
    if let Some(i) = flags.iter().position(|a| a.starts_with("-C")) {
        check(&flags, ext.directory, "--help", None)?;
        let len = if flags[i] == "-C" { 2 } else { 1 };
        flags.to_mut().drain(i..i + len);
    }
    let verbosity = ext.globals.iter().copied().find(|a| matches!(*a, "-q" | "--quiet" | "--verbose") || a.starts_with("-v"));
    if !trivial(&flags) || (!flags.is_empty() && verbosity.is_some()) {
        check(&flags, ext.directory, "version", verbosity)?;
    }
    Ok(())
}

fn find_external_subcommand(subcommand: &str, cargo_bin: &Path, toolchain_bin: Option<&Path>) -> Option<PathBuf> {
    let cargo_home = crate::util::cargo_home(None).unwrap_or_else(|| home().join(".cargo"));
    find_external_subcommand_in(subcommand, &cargo_home.join("bin"), cargo_bin, toolchain_bin, std::env::var_os("PATH").as_deref())
}

fn same_dir_entry(a: &Path, b: &Path) -> bool {
    a == b || matches!((fs::canonicalize(a), fs::canonicalize(b)), (Ok(ca), Ok(cb)) if ca == cb)
}

fn find_external_subcommand_in(subcommand: &str, cargo_home_bin: &Path, cargo_bin: &Path, toolchain_bin: Option<&Path>, path_var: Option<&OsStr>) -> Option<PathBuf> {
    if subcommand.is_empty() || matches!(subcommand, "." | "..") || subcommand.contains(['/', '\\']) { return None; }
    let path_dirs: Vec<PathBuf> = path_var.map(std::env::split_paths).into_iter().flatten().collect();
    let mut dirs = Vec::new();
    if let Some(dir) = toolchain_bin.filter(|d| !d.as_os_str().is_empty()) { dirs.push(dir.to_path_buf()); }
    if !cargo_home_bin.as_os_str().is_empty() && !path_dirs.iter().any(|d| same_dir_entry(d, cargo_home_bin)) {
        dirs.push(cargo_home_bin.to_path_buf());
    }
    dirs.extend(path_dirs);
    if let Some(dir) = cargo_bin.parent().filter(|d| !d.as_os_str().is_empty()) && !dirs.iter().any(|d| same_dir_entry(d, dir)) {
        dirs.push(dir.to_path_buf());
    }
    let bin_name = format!("cargo-{subcommand}{}", std::env::consts::EXE_SUFFIX);
    #[cfg(unix)]
    { crate::native_cache::find(&dirs, OsStr::new(&bin_name)) }
    #[cfg(not(unix))]
    { dirs.iter().map(|d| d.join(&bin_name)).find(|c| c.is_file()) }
}

fn without_forge_flags(args: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len());
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        i += 1;
        match a {
            "--" => { out.extend(args[i - 1..].iter().cloned()); break; }
            "--llvm" | "--unwind" | "--no-store" | "--host-macros" | "--no-host-macros" | "--no-llvm-fallback" | "--explain-misses" => {}
            "--power" => i += 1,
            _ if a.starts_with("--power=") => {}
            _ => out.push(a.to_string()),
        }
    }
    out
}

#[derive(Debug, Default, PartialEq, Eq)]
struct RawHead {
    toolchain: Option<String>,
    config_args: ConfigArgs,
    subcommand_at: usize,
}

fn scan_raw_head(args: &[String]) -> Option<RawHead> {
    let mut head = RawHead::default();
    let mut i = 0;
    if let Some(t) = args.first().and_then(|a| a.strip_prefix('+')).filter(|t| !t.is_empty()) {
        head.toolchain = Some(t.to_string());
        i = 1;
    }
    while i < args.len() {
        let pos = i;
        let a = args[i].as_str();
        i += 1;
        if a == "--" { return None; }
        if a == "--power" { i += 1; continue; }
        if let Some(v) = flag_value(args, a, "--config", &mut i) {
            head.config_args.overrides.push(v);
        } else if let Some(v) = flag_value(args, a, "-C", &mut i) {
            head.config_args.directory = Some(v.into());
        } else if let Some(v) = flag_value(args, a, "-Z", &mut i) {
            head.config_args.unstable.push(v);
        } else if matches!(a, "--color" | "--explain") {
            i += 1;
        } else if !a.starts_with('-') {
            head.subcommand_at = pos;
            return Some(head);
        }
    }
    None
}

#[derive(Debug)]
struct ExternalAlias {
    args: Vec<String>,
    alias_starts: Vec<usize>,
}

#[derive(Debug)]
enum AliasExpansion {
    None,
    Build(Box<CargoArgs>),
    External(ExternalAlias),
    Plain,
}

fn expand_alias_outcome_with(args: &[String], mut lookup: impl FnMut(&str) -> Option<Vec<String>>) -> AliasExpansion {
    let Some(mut head) = scan_raw_head(args) else { return AliasExpansion::None };
    let first = args[head.subcommand_at].as_str();
    if kind_of(first) != Kind::Plain || PLAIN_BUILTINS.contains(&first) { return AliasExpansion::None; }
    let (mut expanded, mut seen, mut alias_starts) = (args.to_vec(), HashSet::new(), Vec::new());
    for _ in 0..16 {
        let name = expanded[head.subcommand_at].clone();
        if !seen.insert(name.clone()) { return AliasExpansion::Plain; }
        let Some(words) = lookup(&name) else {
            return if alias_starts.is_empty() { AliasExpansion::None } else { AliasExpansion::External(ExternalAlias { args: expanded, alias_starts }) };
        };
        alias_starts.push(head.subcommand_at);
        if words.is_empty() { return AliasExpansion::Plain; }
        expanded.splice(head.subcommand_at..=head.subcommand_at, words);
        let Some(next_head) = scan_raw_head(&expanded) else { return AliasExpansion::Plain };
        head = next_head;
        let sub = expanded[head.subcommand_at].as_str();
        if kind_of(sub) != Kind::Plain { return AliasExpansion::Build(Box::new(parse_cargo_args(&expanded))); }
        if PLAIN_BUILTINS.contains(&sub) { return AliasExpansion::Plain; }
    }
    AliasExpansion::Plain
}

fn expand_alias_outcome(args: &[String]) -> AliasExpansion {
    let Some(initial) = scan_raw_head(args) else { return AliasExpansion::None };
    let first = args[initial.subcommand_at].as_str();
    if kind_of(first) != Kind::Plain || PLAIN_BUILTINS.contains(&first) { return AliasExpansion::None; }
    let dir = invocation_dir_from(initial.config_args.directory.as_deref());
    let in_env = std::env::vars_os().any(|(k, _)| k.to_str().is_some_and(|k| k.starts_with("CARGO_ALIAS_")));
    if initial.config_args.overrides.is_empty() && !in_env && !cargo_config_mentions_from(&dir, &["alias", "include"]) {
        return AliasExpansion::None;
    }
    let Ok(tc) = find_toolchain_in(initial.toolchain.as_deref(), &dir) else { return AliasExpansion::None };
    let Ok(place) = ConfigPlace::from_config(&initial.config_args) else { return AliasExpansion::None };
    expand_alias_outcome_with(args, |name| {
        match query_config(&tc, &initial.config_args, &place, &format!("alias.{name}")).ok()?? {
            Value::String(s) => Some(s.split_whitespace().map(str::to_string).collect()),
            Value::Array(items) => items.into_iter().map(|i| match i { Value::String(s) => Some(s), _ => None }).collect(),
            _ => None,
        }
    })
}

pub struct CargoRun {
    pub code: i32,
    pub stdout: String,
    pub rustc_version: String,
}

fn rustc_version_at_least(version: &str, min_major: u32, min_minor: u32) -> bool {
    let Some(rel) = version.lines().find_map(|l| l.strip_prefix("release: ")) else { return false };
    let mut parts = rel.split(['.', '-']);
    match (parts.next().and_then(|s| s.parse::<u32>().ok()), parts.next().and_then(|s| s.parse::<u32>().ok())) {
        (Some(maj), Some(min)) => (maj, min) >= (min_major, min_minor),
        _ => false,
    }
}

fn linux_gnu_no_lld_env(host: &str, rustc_version: &str, no_lld: bool) -> Option<&'static str> {
    if !no_lld || !host.ends_with("-unknown-linux-gnu") { return None; }
    Some(if host == "x86_64-unknown-linux-gnu" && rustc_version_at_least(rustc_version, 1, 90) { "disable-rustc" } else { "1" })
}

pub(crate) const FORGE_TURBO_ENV: &str = "FORGE_TURBO";
pub(crate) const FORGE_CGU_CACHE_ENV: &str = "FORGE_CGU_CACHE";

pub(crate) fn parse_turbo_var(val: Option<&OsStr>) -> (bool, Option<String>) {
    let Some(raw) = val else { return (false, None) };
    let Some(s) = raw.to_str() else {
        return (false, Some("unknown FORGE_TURBO value (non-UTF-8; expected 1, true, yes, on, 0, false, no, or off); ignoring FORGE_TURBO".into()));
    };
    let trimmed = s.trim();
    if trimmed.is_empty() { return (false, None); }
    match trimmed.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => (true, None),
        "0" | "false" | "no" | "off" => (false, None),
        _ => (false, Some(format!("unknown FORGE_TURBO value `{trimmed}` (expected 1, true, yes, on, 0, false, no, or off); ignoring FORGE_TURBO"))),
    }
}

pub(crate) fn turbo_enabled() -> bool {
    parse_turbo_var(std::env::var_os(FORGE_TURBO_ENV).as_deref()).0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CguCacheSetting { Off, On, Verify }

impl CguCacheSetting {
    pub(crate) fn as_str(self) -> &'static str {
        match self { Self::Off => "0", Self::On => "1", Self::Verify => "verify" }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SettingSource { ExplicitEnv, Turbo, Default }

pub(crate) fn resolve_cgu_cache_setting(env_val: Option<&OsStr>, turbo: bool) -> (CguCacheSetting, SettingSource) {
    if let Some(raw) = env_val && raw.to_str().is_none_or(|s| !s.trim().is_empty()) {
        let mode = match raw.to_str().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("verify") => CguCacheSetting::Verify,
            Some("1" | "true" | "yes" | "on") => CguCacheSetting::On,
            _ => CguCacheSetting::Off,
        };
        return (mode, SettingSource::ExplicitEnv);
    }
    if turbo { (CguCacheSetting::On, SettingSource::Turbo) } else { (CguCacheSetting::Off, SettingSource::Default) }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TurboStatus {
    pub enabled: bool,
    pub warning: Option<String>,
    pub fast_noop: crate::noop_seal::Mode,
    pub fast_noop_explicit: bool,
    pub cgu_cache: CguCacheSetting,
    pub cgu_cache_explicit: bool,
}

pub(crate) fn resolve_turbo_status(turbo_env: Option<&OsStr>, fast_noop_env: Option<&OsStr>, cgu_cache_env: Option<&OsStr>) -> TurboStatus {
    let (enabled, warning) = parse_turbo_var(turbo_env);
    let fast_noop_explicit = fast_noop_env.is_some_and(|v| v.to_str().is_none_or(|s| !s.trim().is_empty()));
    let fast_noop = crate::noop_seal::Mode::from_vars(fast_noop_env, turbo_env);
    let (cgu_cache, cgu_source) = resolve_cgu_cache_setting(cgu_cache_env, enabled);
    TurboStatus { enabled, warning, fast_noop, fast_noop_explicit, cgu_cache, cgu_cache_explicit: cgu_source == SettingSource::ExplicitEnv }
}

pub(crate) fn describe_turbo_status() -> TurboStatus {
    resolve_turbo_status(
        std::env::var_os(FORGE_TURBO_ENV).as_deref(),
        std::env::var_os(crate::noop_seal::FORGE_FAST_NOOP_ENV).as_deref(),
        std::env::var_os(FORGE_CGU_CACHE_ENV).as_deref(),
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LinkerSource { EnvForgeLinker, EnvForgeNoLld, Config, Turbo, Default }

impl LinkerSource {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::EnvForgeLinker => "FORGE_LINKER",
            Self::EnvForgeNoLld => "FORGE_NO_LLD=1",
            Self::Config => "[build] linker in config.toml",
            Self::Turbo => "FORGE_TURBO",
            Self::Default => "default",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ResolvedLinker {
    pub env_linker: Option<String>,
    pub env_no_lld: Option<&'static str>,
    pub warning: Option<String>,
    pub active_kind: &'static str,
    pub version: Option<String>,
    pub path: Option<PathBuf>,
    pub source: LinkerSource,
}

impl ResolvedLinker {
    fn plain(active_kind: &'static str, source: LinkerSource, warning: Option<String>) -> Self {
        Self { env_linker: None, env_no_lld: None, warning, active_kind, version: None, path: None, source }
    }
}

fn resolve_linker_setting(
    env_linker: Option<&str>,
    env_no_lld: bool,
    config_linker: Result<Option<String>, String>,
    turbo: bool,
) -> (Option<crate::wrapper::LinkerPreference>, Option<String>, LinkerSource) {
    use crate::wrapper::LinkerPreference;
    let mut warning = None;
    if let Some(raw) = env_linker.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(pref) = LinkerPreference::parse(raw) {
            return (Some(pref), None, LinkerSource::EnvForgeLinker);
        }
        warning = Some(format!("unknown FORGE_LINKER value `{raw}` (expected auto, wild, mold, lld, or system); ignoring FORGE_LINKER"));
    }
    if env_no_lld { return (Some(LinkerPreference::System), warning, LinkerSource::EnvForgeNoLld); }
    match config_linker {
        Ok(Some(raw)) if !raw.trim().is_empty() => {
            let trimmed = raw.trim();
            if let Some(pref) = LinkerPreference::parse(trimmed) {
                return (Some(pref), warning, LinkerSource::Config);
            }
            warning = warning.or_else(|| Some(format!("unknown [build] linker value `{trimmed}` in config.toml (expected auto, wild, mold, lld, or system); ignoring [build] linker")));
        }
        Ok(_) => {}
        Err(why) => warning = warning.or_else(|| Some(format!("ignoring invalid [build] in config.toml ({why})"))),
    }
    if turbo { (Some(LinkerPreference::Auto), warning, LinkerSource::Turbo) } else { (None, warning, LinkerSource::Default) }
}

fn resolve_keep_host_linker(host: &str, raw: Option<&str>) -> (bool, Option<String>) {
    let Some(raw) = raw.filter(|_| host.ends_with("-pc-windows-msvc")) else { return (false, None) };
    match crate::wrapper::parse_keep_host_linker(raw) {
        Some(keep) => (keep, None),
        None => (false, Some(format!("unknown FORGE_HOST_LINKER value `{}` (expected keep or auto); ignoring FORGE_HOST_LINKER", raw.trim()))),
    }
}

/// Finds `name` in absolute `PATH` entries only (skips `.` / relative dirs to prevent repo shadowing).
fn find_executable_on_path(path_env: Option<&OsStr>, name: &str) -> Option<PathBuf> {
    let file_name = if cfg!(windows) && !name.ends_with(std::env::consts::EXE_SUFFIX) {
        format!("{name}{}", std::env::consts::EXE_SUFFIX)
    } else {
        name.to_string()
    };
    for dir in std::env::split_paths(path_env?).filter(|d| d.is_absolute()) {
        let candidate = dir.join(&file_name);
        let Ok(md) = fs::metadata(&candidate) else { continue };
        if !md.is_file() { continue; }
        #[cfg(unix)]
        if std::os::unix::fs::PermissionsExt::mode(&md.permissions()) & 0o111 == 0 { continue; }
        return Some(fs::canonicalize(&candidate).unwrap_or(candidate));
    }
    None
}

fn sanitize_linker_version(raw: &str) -> Option<String> {
    const MAX_LEN: usize = 128;
    let first = raw.lines().map(str::trim).find(|l| !l.is_empty())?;
    let (mut out, mut prev_space) = (String::with_capacity(first.len().min(MAX_LEN)), false);
    for ch in first.chars() {
        if out.chars().count() >= MAX_LEN { break; }
        if ch.is_control() || ch == '\t' || ch == ' ' {
            if !prev_space && !out.is_empty() { out.push(' '); prev_space = true; }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    let trimmed = out.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

fn probe_external_linker_version(bin: &Path) -> Result<String, String> {
    let mut cmd = Command::new(bin);
    cmd.arg("--version").stdin(Stdio::null());
    let out = crate::child::output(&mut cmd).map_err(|e| format!("failed to run `{}`: {e}", bin.display()))?;
    if !out.status.success() { return Err(format!("`{} --version` exited with {}", bin.display(), out.status)); }
    sanitize_linker_version(&String::from_utf8_lossy(&out.stdout))
        .or_else(|| sanitize_linker_version(&String::from_utf8_lossy(&out.stderr)))
        .ok_or_else(|| format!("`{} --version` produced empty version output", bin.display()))
}

#[cfg(unix)]
static SHIM_TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn ensure_linker_shim(forge_home: &Path, kind: crate::wrapper::ExternalLinkerKind, canonical_bin: &Path, version: &str) -> Result<PathBuf, String> {
    let mut h = Hasher::derive_key("forge linker shim v1");
    h.field(kind.as_str());
    h.field(canonical_bin.to_string_lossy().as_ref());
    h.field(version);
    let shim_dir = forge_home.join("linkers").join(format!("{}-{}", kind.as_str(), &h.hex()[..24]));
    let dir_str = shim_dir.to_str().ok_or_else(|| format!("linker shim directory {} is not valid UTF-8", shim_dir.display()))?;
    if dir_str.contains(['\t', '\n', '\r', '\0']) {
        return Err(format!("linker shim directory {} contains control characters", shim_dir.display()));
    }
    #[cfg(unix)]
    {
        let ld_path = shim_dir.join("ld");
        if fs::read_link(&ld_path).is_ok_and(|t| t == canonical_bin) { return Ok(shim_dir); }
        store::create_private_dir_all(&shim_dir).map_err(|e| format!("cannot create {}: {e}", shim_dir.display()))?;
        let seq = SHIM_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp = shim_dir.join(format!(".ld.tmp-{}-{seq}", std::process::id()));
        let _ = fs::remove_file(&tmp);
        std::os::unix::fs::symlink(canonical_bin, &tmp).map_err(|e| format!("cannot symlink {} -> {}: {e}", tmp.display(), canonical_bin.display()))?;
        if let Err(e) = fs::rename(&tmp, &ld_path) {
            let _ = fs::remove_file(&tmp);
            return Err(format!("cannot install {}: {e}", ld_path.display()));
        }
        Ok(shim_dir)
    }
    #[cfg(not(unix))]
    { let _ = (canonical_bin, version, shim_dir); Err("external Linux linker shims are only supported on Unix".to_string()) }
}

fn try_resolve_external_linux_linker(
    kind: crate::wrapper::ExternalLinkerKind,
    forge_home: &Path,
    path_env: Option<&OsStr>,
    disable_rustc_lld: bool,
    create_shim: bool,
) -> Result<(PathBuf, String, Option<String>), String> {
    let bin = find_executable_on_path(path_env, kind.as_str()).ok_or_else(|| format!("`{}` was not found on PATH", kind.as_str()))?;
    let version = probe_external_linker_version(&bin)?;
    let env_val = if create_shim {
        let shim_dir = ensure_linker_shim(forge_home, kind, &bin, &version)?;
        crate::wrapper::ForgeLinker::External { kind, shim_dir, version: version.clone(), disable_rustc_lld }.encode_env()
    } else {
        None
    };
    Ok((bin, version, env_val))
}

#[allow(clippy::too_many_arguments)]
fn resolve_build_linker_with(
    host: &str,
    rustc_version: &str,
    sysroot: Option<&Path>,
    forge_home: &Path,
    path_env: Option<&OsStr>,
    env_linker: Option<&str>,
    env_no_lld: bool,
    config_linker: Result<Option<String>, String>,
    turbo: bool,
    create_shim: bool,
) -> ResolvedLinker {
    use crate::wrapper::{ExternalLinkerKind, ForgeLinker, LinkerPreference};
    let (pref, mut warning, source) = resolve_linker_setting(env_linker, env_no_lld, config_linker, turbo);

    if host.ends_with("-unknown-linux-gnu") {
        let disable_rustc_lld = host == "x86_64-unknown-linux-gnu" && rustc_version_at_least(rustc_version, 1, 90);
        let bundled_lld = sysroot.and_then(|s| crate::wrapper::bundled_linux_lld_path(s, host));
        let default_lld = |w: Option<String>| ResolvedLinker { path: bundled_lld.clone(), ..ResolvedLinker::plain("lld", source, w) };
        let external = |kind: ExternalLinkerKind, (bin, ver, env_l), w| ResolvedLinker {
            env_linker: env_l, version: Some(ver), path: Some(bin), ..ResolvedLinker::plain(kind.as_str(), source, w)
        };
        return match pref.unwrap_or(LinkerPreference::Lld) {
            LinkerPreference::Lld => default_lld(warning),
            LinkerPreference::System => ResolvedLinker { env_no_lld: linux_gnu_no_lld_env(host, rustc_version, true), ..ResolvedLinker::plain("system", source, warning) },
            LinkerPreference::Auto => {
                for kind in [ExternalLinkerKind::Wild, ExternalLinkerKind::Mold] {
                    if let Ok(found) = try_resolve_external_linux_linker(kind, forge_home, path_env, disable_rustc_lld, create_shim) {
                        return external(kind, found, warning);
                    }
                }
                default_lld(warning)
            }
            LinkerPreference::Wild | LinkerPreference::Mold => {
                let kind = if pref == Some(LinkerPreference::Wild) { ExternalLinkerKind::Wild } else { ExternalLinkerKind::Mold };
                match try_resolve_external_linux_linker(kind, forge_home, path_env, disable_rustc_lld, create_shim) {
                    Ok(found) => external(kind, found, warning),
                    Err(reason) => {
                        let name = kind.as_str();
                        default_lld(Some(format!("FORGE_LINKER={name} requested, but {reason} (install {name} or use FORGE_LINKER=auto|lld); falling back to rust-lld")))
                    }
                }
            }
        };
    }

    if host.ends_with("-pc-windows-msvc") {
        let bundled_lld = sysroot.and_then(|s| crate::wrapper::bundled_windows_rust_lld_path(s, host));
        return match pref {
            Some(LinkerPreference::Lld) => ResolvedLinker { env_linker: ForgeLinker::Lld.encode_env(), path: bundled_lld, ..ResolvedLinker::plain("lld", source, warning) },
            Some(kind @ (LinkerPreference::Wild | LinkerPreference::Mold)) => ResolvedLinker::plain("link.exe", source, Some(format!("FORGE_LINKER={} is only supported on Linux GNU hosts; using default link.exe", kind.as_str()))),
            Some(LinkerPreference::System) => ResolvedLinker { env_linker: ForgeLinker::System { disable_rustc_lld: false }.encode_env(), ..ResolvedLinker::plain("link.exe", source, warning) },
            None | Some(LinkerPreference::Auto) => ResolvedLinker::plain("link.exe", source, warning),
        };
    }

    let active_kind = if host.ends_with("-apple-darwin") { "ld-prime" } else { "system" };
    if let Some(kind @ (LinkerPreference::Wild | LinkerPreference::Mold)) = pref {
        warning = Some(format!("FORGE_LINKER={} is only supported on Linux GNU hosts; using default {active_kind}", kind.as_str()));
    }
    ResolvedLinker::plain(active_kind, source, warning)
}

pub(crate) fn describe_active_linker(host: &str, rustc_version: &str, sysroot: Option<&Path>) -> ResolvedLinker {
    let forge_home = store::forge_home();
    let env_linker = std::env::var("FORGE_LINKER").ok();
    let env_no_lld = std::env::var_os("FORGE_NO_LLD").is_some_and(|v| !v.is_empty() && v != "0");
    resolve_build_linker_with(
        host, rustc_version, sysroot, &forge_home, std::env::var_os("PATH").as_deref(),
        env_linker.as_deref(), env_no_lld, store::load_trusted_build_linker(&forge_home), turbo_enabled(), false,
    )
}

/// Computes Cargo's dep-info configuration digest per `ConfigScope` so units recompile only when their own settings change.
fn compilation_config<'a>(
    scope: ConfigScope,
    inherited: impl Iterator<Item = (OsString, OsString)>,
    overrides: impl Iterator<Item = (&'a OsStr, Option<&'a OsStr>)>,
) -> String {
    let (context, settings, options, plugin): (&str, &[&str], &[&str], bool) = match scope {
        ConfigScope::Target => (
            "forge store v2 cargo config",
            &["__FORGE_BACKEND_ID", "__FORGE_UNWIND", "__FORGE_CROSS"],
            &["__FORGE_HOST_MACROS", "__FORGE_RELOCATE", "__FORGE_EAGER_CRATES", "__FORGE_NO_LLD", "__FORGE_LINKER", "__FORGE_HOST_LINKER", "__FORGE_NO_LLVM_FALLBACK", "__FORGE_DEV_DYLIB",
              crate::wrapper::PGO_USE_ID_ENV, crate::wrapper::PGO_HOST_ENV],
            true,
        ),
        ConfigScope::Host => (
            "forge store v2 cargo host config",
            &["__FORGE_UNWIND", "__FORGE_CROSS"],
            &["__FORGE_HOST_MACROS", "__FORGE_RELOCATE", "__FORGE_NO_LLD", "__FORGE_LINKER", "__FORGE_HOST_LINKER"],
            false,
        ),
        ConfigScope::Check => ("forge store v2 cargo check config", &[], &["__FORGE_RELOCATE"], false),
    };
    let codegen = |name: &str| {
        !matches!(name, FORGE_TRACE_ENV | crate::noop_seal::FORGE_FAST_NOOP_ENV | FORGE_TURBO_ENV | FORGE_CGU_CACHE_ENV)
            && ((plugin && name.starts_with("FORGE_")) || name.ends_with("_DEPLOYMENT_TARGET"))
            && crate::wrapper::tracks_env(name)
    };
    let keep = |name: &str| settings.contains(&name) || options.contains(&name) || codegen(name);
    let mut vars: BTreeMap<String, OsString> = inherited
        .filter_map(|(k, v)| Some((k.into_string().ok().filter(|n| keep(n))?, v)))
        .collect();
    for (name, value) in overrides {
        let Some(name) = name.to_str().filter(|n| keep(n)) else { continue };
        match value {
            Some(v) => { vars.insert(name.to_owned(), v.to_owned()); }
            None => { vars.remove(name); }
        }
    }
    let set = |name: &str| vars.get(name).is_some_and(|v| !v.is_empty());
    let cross = cross_moves(scope, set("__FORGE_UNWIND"), set("__FORGE_HOST_MACROS"));
    let mut h = Hasher::derive_key(context);
    for &name in settings {
        h.field(name);
        let value = vars.get(name).and_then(|v| v.to_str()).unwrap_or_default();
        h.field(if name == "__FORGE_CROSS" && !cross { "" } else { value });
    }
    for &name in options {
        if let Some(value) = vars.get(name).and_then(|v| v.to_str()) {
            h.field(name);
            h.field(value);
        }
    }
    for (name, value) in vars {
        if codegen(&name) && let Some(value) = value.to_str() {
            h.field(name);
            h.field(value);
        }
    }
    h.hex()
}

fn cross_moves(scope: ConfigScope, unwinds: bool, host_macros: bool) -> bool {
    match scope {
        ConfigScope::Target => unwinds && !host_macros,
        ConfigScope::Host => unwinds,
        ConfigScope::Check => false,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RlibRoots {
    Library,
    Examples,
    LibraryAndExamples,
}

/// Fast local check for whether a single manifest unambiguously publishes an rlib/lib target.
fn manifest_package_publishes_rlib(pkg_dir: &Path, doc: &toml_edit::Document<String>) -> Option<bool> {
    let pkg = doc.get("package")?.as_table()?;
    if let Some(lib) = doc.get("lib") {
        let lib = lib.as_table()?;
        if lib.get("required-features").is_some() { return None; }
        if lib.get("proc-macro").and_then(|v| v.as_bool()) == Some(true) { return Some(false); }
        return match lib.get("crate-type").or_else(|| lib.get("crate_type")) {
            None => Some(true),
            Some(item) => {
                let mut publishes = false;
                for v in item.as_array()? {
                    if matches!(v.as_str()?, "lib" | "rlib") { publishes = true; }
                }
                Some(publishes)
            }
        };
    }
    Some(pkg.get("autolib").and_then(|v| v.as_bool()) != Some(false) && pkg_dir.join("src/lib.rs").is_file())
}

fn manifest_has_path_dep_outside(pkg_dir: &Path, doc: &toml_edit::Document<String>, known: &HashSet<PathBuf>) -> bool {
    const DEP_KEYS: &[&str] = &["dependencies", "dev-dependencies", "build-dependencies"];
    let has_outside = |table: &toml_edit::Table| -> bool {
        table.iter().any(|(_, item)| {
            let Some(path) = item.get("path").and_then(|v| v.as_str()) else { return false };
            let dep_dir = pkg_dir.join(path);
            !known.contains(&dep_dir) && dep_dir.canonicalize().ok().is_none_or(|c| !known.contains(&c))
        })
    };
    let table_outside = |root: &toml_edit::Table| {
        DEP_KEYS.iter().any(|k| root.get(k).and_then(|v| v.as_table()).is_some_and(&has_outside))
    };
    if table_outside(doc.as_table()) { return true; }
    if doc.get("workspace").and_then(|w| w.get("dependencies")).and_then(|v| v.as_table()).is_some_and(&has_outside) {
        return true;
    }
    doc.get("target")
        .and_then(|v| v.as_table())
        .is_some_and(|targets| targets.iter().filter_map(|(_, t)| t.as_table()).any(table_outside))
}

/// Fast manifest check for `[lib]`, `-p <pkg>`, and `--workspace` to avoid spawning `cargo metadata`.
fn fast_workspace_rlib_selection(dir: &Path, workspace: bool, packages: &[&str]) -> Option<bool> {
    if packages.iter().any(|p| p.contains(['*', '?', '[', '@', ':', '/', '#'])) { return None; }
    let doc = read_manifest(dir)?;
    let ws = doc.get("workspace").and_then(|w| w.as_table());
    if ws.and_then(|w| w.get("exclude")).is_some_and(|e| e.as_array().is_none_or(|a| !a.is_empty())) {
        return None;
    }
    let wanted: HashSet<&str> = packages.iter().copied().collect();
    if wanted.is_empty() {
        if !workspace && doc.get("package").is_some() && ws.is_none_or(|w| w.get("default-members").is_none()) {
            return manifest_package_publishes_rlib(dir, &doc);
        }
    } else if ws.is_none() {
        return (wanted.len() == 1
            && doc.get("package").and_then(|p| p.get("name")).and_then(|n| n.as_str()).is_some_and(|n| wanted.contains(n)))
        .then(|| manifest_package_publishes_rlib(dir, &doc))
        .flatten();
    }
    let ws = ws?;
    if wanted.is_empty() && !workspace && (doc.get("package").is_some() || ws.get("default-members").is_some()) {
        return None;
    }
    let members = ws.get("members")?.as_array()?;
    let (mut member_dirs, mut seen_dirs) = (Vec::new(), HashSet::new());
    let mut push_dir = |p: PathBuf| {
        if let Ok(canon) = p.canonicalize() {
            if seen_dirs.insert(canon) {
                seen_dirs.insert(p.clone());
                member_dirs.push(p);
            }
        } else if seen_dirs.insert(p.clone()) {
            member_dirs.push(p);
        }
    };
    if doc.get("package").is_some() { push_dir(dir.to_path_buf()); }
    let mut complete = true;
    for item in members {
        let pat = item.as_str()?.trim_end_matches('/');
        if pat.is_empty() || pat == "." {
            push_dir(dir.to_path_buf());
        } else if !pat.contains(['*', '?', '[']) {
            let mdir = dir.join(pat);
            if !mdir.join("Cargo.toml").is_file() { return None; }
            push_dir(mdir);
        } else if let Some(prefix) = pat.strip_suffix("/*") && !prefix.contains(['*', '?', '[']) {
            for entry in fs::read_dir(dir.join(prefix)).ok()? {
                let entry = entry.ok()?;
                let path = entry.path();
                if !path.is_dir() { continue; }
                if entry.file_name().to_str().is_none() { complete = false; continue; }
                if path.join("Cargo.toml").is_file() { push_dir(path); }
            }
        } else {
            complete = false;
        }
    }
    let (mut matched, mut publishes, mut inspected, mut any_unknown) = (HashSet::new(), false, Vec::new(), false);
    for mdir in member_dirs {
        let Some(mdoc) = read_manifest(&mdir) else { complete = false; continue; };
        if mdir != dir && mdoc.contains_key("workspace") { complete = false; continue; }
        let Some(name) = mdoc.get("package").and_then(|p| p.get("name")).and_then(|n| n.as_str()) else {
            complete = false;
            continue;
        };
        if !wanted.is_empty() {
            if !wanted.contains(name) { continue; }
            matched.insert(name.to_owned());
            match manifest_package_publishes_rlib(&mdir, &mdoc)? {
                true => publishes = true,
                false => {}
            }
            if matched.len() == wanted.len() { return Some(publishes); }
        } else {
            match manifest_package_publishes_rlib(&mdir, &mdoc) {
                Some(true) => return Some(true),
                Some(false) => inspected.push((mdir, mdoc)),
                None => any_unknown = true,
            }
        }
    }
    if !wanted.is_empty() { return (matched.len() == wanted.len()).then_some(publishes); }
    if !complete || any_unknown
        || manifest_has_path_dep_outside(dir, &doc, &seen_dirs)
        || inspected.iter().any(|(m, d)| manifest_has_path_dep_outside(m, d, &seen_dirs))
    {
        return None;
    }
    Some(false)
}

fn workspace_rlib_selection(tc: &Toolchain, dir: &Path, overrides: &[String], workspace: bool, packages: &[&str], roots: RlibRoots) -> Option<bool> {
    if workspace && !packages.is_empty() { return None; }
    if overrides.is_empty() && roots == RlibRoots::Library
        && let Some(publishes) = fast_workspace_rlib_selection(dir, workspace, packages)
    {
        return Some(publishes);
    }
    let metadata = workspace_metadata(tc, &dir.join("Cargo.toml"), overrides).ok()?;
    metadata_publishes_rlib(&metadata, workspace, packages, roots)
}

pub(crate) fn workspace_metadata(tc: &Toolchain, manifest: &Path, overrides: &[String]) -> Result<serde_json::Value, String> {
    let mut query = Command::new(&tc.cargo);
    for value in overrides { query.arg("--config").arg(value); }
    query.env("RUSTC", &tc.rustc).args(["metadata", "--format-version=1", "--no-deps", "--offline", "--manifest-path"]).arg(manifest);
    let output = crate::child::output(&mut query).map_err(|e| format!("cargo metadata: {e}"))?;
    if !output.status.success() {
        return Err(format!("cargo metadata: {}", String::from_utf8_lossy(&output.stderr).trim()));
    }
    serde_json::from_slice(&output.stdout).map_err(|e| format!("cargo metadata: {e}"))
}

fn metadata_publishes_rlib(metadata: &serde_json::Value, workspace: bool, packages: &[&str], roots: RlibRoots) -> Option<bool> {
    let defaults: HashSet<_> = if !workspace && packages.is_empty() {
        metadata["workspace_default_members"].as_array()?.iter().filter_map(|id| id.as_str()).collect()
    } else {
        metadata["workspace_default_members"].as_array()?;
        HashSet::new()
    };
    let packages: HashSet<_> = packages.iter().copied().collect();
    let (mut matched, mut publishes) = (HashSet::new(), false);
    for package in metadata["packages"].as_array()? {
        let name = package["name"].as_str()?;
        if !packages.is_empty() {
            if !packages.contains(&name) { continue; }
            matched.insert(name);
        } else if !workspace && !package["id"].as_str().is_some_and(|id| defaults.contains(id)) {
            continue;
        }
        for target in package["targets"].as_array()? {
            let kinds = target["kind"].as_array()?;
            if roots != RlibRoots::Library && kinds.iter().any(|k| k == "example")
                && target["crate_types"].as_array()?.iter().any(|ty| ty == "lib" || ty == "rlib")
            {
                return None;
            }
            if roots != RlibRoots::Examples && kinds.iter().any(|k| k == "lib" || k == "rlib") {
                if target.get("required-features").is_some_and(|f| f.as_array().is_none_or(|a| !a.is_empty())) {
                    return None;
                }
                publishes = true;
            }
        }
    }
    (packages.len() == matched.len()).then_some(publishes)
}

/// Decides simple root selections locally without triggering a unit-graph / registry query.
fn local_rlib_selection(args: &[String], dir: &Path, manifest: Option<&toml_edit::Document<String>>, workspace_selection: impl FnOnce(bool, &[&str], RlibRoots) -> Option<bool>) -> Option<bool> {
    let mut args = args.iter().map(String::as_str);
    let (mut executable_roots, mut examples, mut configured, mut lib, mut workspace) = (false, false, false, false, false);
    let mut packages = Vec::new();
    while let Some(arg) = args.next() {
        let (flag, inline) = arg.split_once('=').map_or((arg, None), |(k, v)| (k, Some(v)));
        let mut value = || inline.or_else(|| args.next());
        match flag {
            "build" | "b" | "--release" | "-r" | "--locked" | "--offline" | "--frozen" | "--quiet" | "-q"
            | "--all-features" | "--no-default-features" | "--verbose" | "-v" | "-vv"
            | "--keep-going" | "--ignore-rust-version" | "--timings" | "--future-incompat-report" if inline.is_none() => {}
            "--target" | "--target-dir" | "--jobs" | "-j" | "--features" | "-F" | "--profile" | "--message-format" | "--color"
                if value().is_some() => {}
            "--manifest-path" if Path::new(value()?).file_name()? == "Cargo.toml" => {}
            "--config" if value().is_some() => configured = true,
            "--bins" | "--tests" | "--benches" if inline.is_none() => executable_roots = true,
            "--bin" | "--test" | "--bench" if value().is_some() => executable_roots = true,
            "--lib" if inline.is_none() => lib = true,
            "--examples" if inline.is_none() => examples = true,
            "--example" if value().is_some() => examples = true,
            "--all-targets" if inline.is_none() => { lib = true; examples = true; }
            "-p" | "--package" => packages.push(value()?),
            "--workspace" | "--all" if inline.is_none() => workspace = true,
            _ if arg.starts_with("-j") && arg.len() > 2 && arg[2..].bytes().all(|c| c.is_ascii_digit()) => {}
            _ if arg.starts_with("-p") && arg.len() > 2 => packages.push(&arg[2..]),
            _ if arg.starts_with("-F") && arg.len() > 2 => {}
            _ => return None,
        }
    }
    if examples {
        let roots = if lib { RlibRoots::LibraryAndExamples } else { RlibRoots::Examples };
        return workspace_selection(workspace, &packages, roots);
    }
    if executable_roots && !lib { return Some(false); }
    if configured || workspace || !packages.is_empty() {
        return workspace_selection(workspace, &packages, RlibRoots::Library);
    }
    let doc = manifest?;
    let package = doc.get("package").and_then(|p| p.as_table());
    if package.is_none() || doc.contains_key("lib") || doc.get("workspace").is_some_and(|w| w.get("default-members").is_some()) {
        return workspace_selection(false, &[], RlibRoots::Library);
    }
    let package = package?;
    Some(package.get("autolib").and_then(|v| v.as_bool()) != Some(false) && dir.join("src/lib.rs").is_file())
}

const CHECK_ONLY_FLAGS: &[&str] = &[
    "--no-deps", "--fix", "--allow-dirty", "--allow-staged", "--allow-no-vcs", "--broken-code", "--edition", "--edition-idioms",
    "--document-private-items", "--open",
];

fn build_of_check(args: &[String], subcommand_at: usize) -> Vec<String> {
    let end = args.iter().position(|a| a == "--").unwrap_or(args.len());
    args[..end]
        .iter()
        .enumerate()
        .filter_map(|(i, arg)| {
            if i == subcommand_at { Some("build".to_owned()) }
            else if i < subcommand_at || !CHECK_ONLY_FLAGS.contains(&arg.as_str()) { Some(arg.clone()) }
            else { None }
        })
        .collect()
}

/// Whether the selected roots publish an rlib (requiring native objects across their dependency closure).
fn publishes_rlib(parsed: &CargoArgs, toolchain: &Toolchain, dir: &Path, manifest: Option<&toml_edit::Document<String>>) -> bool {
    let build;
    let args = match parsed.subcommand.as_deref() {
        Some("rustc") => return true,
        Some("b" | "build") => &parsed.cargo,
        Some("c" | "check" | "clippy" | "d" | "doc" | "fix") => {
            build = build_of_check(&parsed.cargo, parsed.subcommand_at);
            &build
        }
        _ => return false,
    };
    if let Some(publishes) = local_rlib_selection(args, dir, manifest, |all, names, roots| {
        workspace_rlib_selection(toolchain, dir, &parsed.config_args.overrides, all, names, roots)
    }) {
        return publishes;
    }
    let mut query = Command::new(&toolchain.cargo);
    if !toolchain.nightly() { query.env("RUSTC_BOOTSTRAP", "1"); }
    query.env("RUSTC", &toolchain.rustc).args(args).args(["-Zunstable-options", "--unit-graph"]);
    let mut roots_publish = || -> Option<bool> {
        let output = crate::child::output(&mut query).ok()?;
        if !output.status.success() { return None; }
        let graph: serde_json::Value = serde_json::from_slice(&output.stdout).ok()?;
        let units = graph["units"].as_array()?;
        for index in graph["roots"].as_array()? {
            let unit = units.get(usize::try_from(index.as_u64()?).ok()?)?;
            if unit["mode"].as_str()? == "build" && unit["target"]["crate_types"].as_array()?.iter().any(|ty| ty == "lib" || ty == "rlib") {
                return Some(true);
            }
        }
        Some(false)
    };
    roots_publish().unwrap_or(true)
}

fn eager_note_path(cmd: &Command, store_root: &Path, dir: &Path) -> Option<PathBuf> {
    let backend = cmd.get_envs().find(|(k, _)| *k == "__FORGE_BACKEND_ID")?.1?.to_owned();
    let mut h = Hasher::derive_key("forge store v2 eager libs");
    h.field(backend.to_string_lossy().as_bytes());
    h.field(dir.to_string_lossy().as_bytes());
    Some(store_root.join(store::STORE_VERSION).join("eager").join(h.hex()))
}

fn effective_env(cmd: &Command, name: &str) -> Option<OsString> {
    match cmd.get_envs().find(|(k, _)| *k == name) {
        Some((_, value)) => value.map(OsStr::to_owned),
        None => std::env::var_os(name),
    }
}

fn keep_native_code(cmd: &mut Command) {
    let var = |name: &str| effective_env(cmd, name).and_then(|v| v.into_string().ok());
    if crate::wrapper::defers_native_code(var("FORGE_LTO").as_deref(), var("FORGE_LAZY_LIBS").as_deref()) {
        cmd.env("FORGE_LAZY_LIBS", "0");
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Pgo {
    counters: bool,
    profile: Option<(PathBuf, String)>,
}

impl Pgo {
    fn new(counters: Option<&OsStr>, profile: Option<&OsStr>) -> Result<Pgo, String> {
        let set = |v: Option<&OsStr>| v.filter(|v| !v.to_string_lossy().trim().is_empty()).map(Path::new).map(Path::to_owned);
        let (counters, profile) = (set(counters), set(profile));
        if counters.is_some() && profile.is_some() {
            return Err("FORGE_PGO_GEN and FORGE_PGO_USE cannot be set at the same time".into());
        }
        if let Some(dir) = &counters
            && (dir.extension().is_some_and(|e| e.eq_ignore_ascii_case("fprof")) || (dir.exists() && !dir.is_dir()))
        {
            return Err(format!("FORGE_PGO_GEN takes a directory, not a file (`{}`)", dir.display()));
        }
        let profile = match profile {
            Some(path) => {
                let contents = forge::ir::pgo::PgoProfile::load(&path).map_err(|why| format!("FORGE_PGO_USE: {why}"))?;
                Some((std::path::absolute(&path).unwrap_or(path), crate::hash::hex(&contents.content_hash())))
            }
            None => None,
        };
        Ok(Pgo { counters: counters.is_some(), profile })
    }

    fn set_env(&self, cmd: &mut Command, subcommand: Option<&str>, has_target: bool, optimized: bool) {
        use crate::wrapper::{PGO_GEN_OUT_ENV, PGO_HOST_ENV, PGO_HOST_NO_OPT, PGO_HOST_NO_TARGET, PGO_NOWHERE, PGO_USE_ENV, PGO_USE_ID_ENV};
        if let Some((path, id)) = &self.profile {
            cmd.env(PGO_USE_ENV, path).env(PGO_USE_ID_ENV, id);
        }
        if self.counters || self.profile.is_some() {
            if has_target { cmd.env(PGO_HOST_ENV, PGO_HOST_NO_TARGET); }
            else if optimized { cmd.env(PGO_HOST_ENV, PGO_HOST_NO_OPT); }
        }
        if self.counters && matches!(subcommand, Some("build" | "b" | "rustc" | "install" | "check" | "c" | "clippy" | "doc" | "d")) {
            cmd.env(PGO_GEN_OUT_ENV, PGO_NOWHERE);
        }
    }
}

fn set_config_ids(cmd: &mut Command) {
    for scope in ConfigScope::ALL {
        let id = compilation_config(scope, std::env::vars_os(), cmd.get_envs());
        cmd.env(scope.env(), id);
    }
}

#[cfg(windows)]
fn windows_session(path: &Path) -> std::io::Result<fs::File> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_FLAG_DELETE_ON_CLOSE: u32 = 0x0400_0000;
    fs::File::options().write(true).create_new(true)
        .custom_flags(FILE_FLAG_DELETE_ON_CLOSE).open(path)
        .or_else(|_| fs::File::create_new(path))
}

struct TimeLines {
    path: PathBuf,
    file: fs::File,
    partial: Vec<u8>,
}

enum TimeCopy {
    Streaming(std::sync::Arc<std::sync::atomic::AtomicBool>, std::thread::JoinHandle<()>),
    AtEnd(TimeLines),
}

impl TimeLines {
    fn create(dir: &crate::private_tmp::PrivateDir) -> Option<TimeLines> {
        dir.create_file("time.log").ok()?;
        let path = dir.path().join("time.log");
        Some(TimeLines { file: fs::File::open(&path).ok()?, path, partial: Vec::new() })
    }

    fn copy(&mut self, out: &mut impl Write, end: bool) {
        let _ = self.file.read_to_end(&mut self.partial);
        let upto = if end { self.partial.len() } else { self.partial.iter().rposition(|&b| b == b'\n').map_or(0, |at| at + 1) };
        if upto == 0 { return; }
        let mut lines: Vec<u8> = self.partial.drain(..upto).collect();
        if !lines.ends_with(b"\n") { lines.push(b'\n'); }
        let _ = out.write_all(&lines);
        let _ = out.flush();
    }

    fn copy_to_stderr(mut self, streaming: bool) -> TimeCopy {
        if !streaming { return TimeCopy::AtEnd(self); }
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stopped = stop.clone();
        let thread = std::thread::spawn(move || {
            while !stopped.load(std::sync::atomic::Ordering::Acquire) {
                self.copy(&mut io::stderr(), false);
                std::thread::park_timeout(Duration::from_millis(100));
            }
            self.copy(&mut io::stderr(), true);
        });
        TimeCopy::Streaming(stop, thread)
    }
}

impl TimeCopy {
    fn finish(self) {
        match self {
            TimeCopy::Streaming(stop, thread) => {
                stop.store(true, std::sync::atomic::Ordering::Release);
                thread.thread().unpark();
                let _ = thread.join();
            }
            TimeCopy::AtEnd(mut lines) => lines.copy(&mut io::stderr(), true),
        }
    }
}

fn private_session() -> Option<(crate::private_tmp::PrivateDir, PathBuf)> {
    let dir = crate::private_tmp::PrivateDir::new("session").ok()?;
    let log = dir.path().join("session.log");
    Some((dir, log))
}

#[derive(Debug, PartialEq, Eq)]
enum ConfigReadError { Invalid(PathBuf) }

#[derive(Debug, Default, PartialEq, Eq)]
struct BuildDirConfig {
    build_dir: Option<(String, PathBuf)>,
    target_dir: Option<(String, PathBuf)>,
    include_before_build_dir: Option<PathBuf>,
    include_before_target_dir: Option<PathBuf>,
}

impl BuildDirConfig {
    fn any_set(&self) -> bool {
        self.build_dir.is_some()
            || self.target_dir.is_some()
            || self.include_before_build_dir.is_some()
            || self.include_before_target_dir.is_some()
    }
}

/// Reads `build.build-dir` and `build.target-dir` from Cargo configs (nearest first); own key wins over `include`.
fn read_build_dir_config(dirs: impl IntoIterator<Item = PathBuf>) -> Result<BuildDirConfig, ConfigReadError> {
    let mut out = BuildDirConfig::default();
    for dir in dirs {
        let Some((path, doc)) = read_config_toml(&dir).map_err(|(p, _)| ConfigReadError::Invalid(p))? else { continue };
        let build = doc.get("build");
        let has_inc = doc.contains_key("include");
        for (key, dst, inc) in [
            ("build-dir", &mut out.build_dir, &mut out.include_before_build_dir),
            ("target-dir", &mut out.target_dir, &mut out.include_before_target_dir),
        ] {
            if dst.is_none() && inc.is_none() {
                if let Some(value) = build.and_then(|b| b.get(key)) {
                    let s = value.as_str().ok_or_else(|| ConfigReadError::Invalid(path.clone()))?;
                    *dst = Some((s.to_owned(), dir.clone()));
                } else if has_inc {
                    *inc = Some(path.clone());
                }
            }
        }
        if (out.build_dir.is_some() || out.include_before_build_dir.is_some())
            && (out.target_dir.is_some() || out.include_before_target_dir.is_some())
        {
            break;
        }
    }
    Ok(out)
}

fn config_sets_profile_dir_name(dirs: impl IntoIterator<Item = PathBuf>) -> Result<bool, ()> {
    for dir in dirs {
        let Some((_, doc)) = read_config_toml(&dir).map_err(|_| ())? else { continue };
        if doc.get("profile").and_then(|p| p.as_table_like()).is_some_and(|p| p.iter().any(|(_, v)| v.get("dir-name").is_some())) {
            return Ok(true);
        }
        if doc.contains_key("include") { return Err(()); }
    }
    Ok(false)
}

#[cfg(unix)]
pub(crate) fn cargo_config_sets_target_or_build_dir(cwd: &Path) -> bool {
    let dirs = cargo_config_dirs(cwd, &cargo_home_for(cwd, env_var_os));
    read_build_dir_config(dirs).map_or(true, |cfg| cfg.any_set())
}

fn config_or_overrides_set_target_or_build_dir(parsed: &CargoArgs, cwd: &Path) -> bool {
    let overrides = inspect_config_overrides(cwd, &parsed.config_args.overrides);
    if overrides.needs_cargo_build_dir || overrides.build_dir.is_some() || overrides.target_dir.is_some() {
        return true;
    }
    let Ok(place) = ConfigPlace::in_dir(cwd, parsed) else { return true };
    read_build_dir_config(place.dirs()).map_or(true, |cfg| cfg.any_set())
}

#[derive(Debug, Default)]
struct ConfigOverrideSummary {
    build_dir: Option<(String, bool)>,
    target_dir: Option<(String, bool)>,
    needs_cargo_build_dir: bool,
    sets_dir_name_or_unknown: bool,
}

fn inspect_config_overrides(cwd: &Path, overrides: &[String]) -> ConfigOverrideSummary {
    let mut out = ConfigOverrideSummary::default();
    for arg in overrides {
        let candidate = cwd.join(arg);
        let from_file = candidate.is_file();
        let text = if from_file { fs::read_to_string(&candidate).ok() } else { Some(arg.clone()) };
        let Some(doc) = text.and_then(|t| toml_edit::Document::parse(t).ok()) else {
            out.needs_cargo_build_dir = true;
            out.sets_dir_name_or_unknown = true;
            continue;
        };
        if doc.contains_key("include") {
            out.needs_cargo_build_dir = true;
            out.sets_dir_name_or_unknown = true;
        }
        if doc.get("profile").and_then(|p| p.as_table_like()).is_some_and(|p| p.iter().any(|(_, v)| v.get("dir-name").is_some())) {
            out.sets_dir_name_or_unknown = true;
        }
        if let Some(build) = doc.get("build") {
            if build.get("target-applies-to-host").is_some() { out.sets_dir_name_or_unknown = true; }
            for (key, dst) in [("build-dir", &mut out.build_dir), ("target-dir", &mut out.target_dir)] {
                if let Some(val) = build.get(key) {
                    match val.as_str() {
                        Some(s) => *dst = Some((s.to_owned(), from_file)),
                        None => out.needs_cargo_build_dir = true,
                    }
                }
            }
        }
    }
    out
}

/// Expands `build.build-dir` relative to `base` (`{workspace-root}` in-process; other templates return `Err`).
fn expand_build_dir_value(value: &str, base: &Path, workspace_root: impl FnOnce() -> Option<PathBuf>) -> Result<PathBuf, ()> {
    let mut value = Cow::Borrowed(value);
    if value.contains("{workspace-root}") {
        value = Cow::Owned(value.replace("{workspace-root}", &workspace_root().ok_or(())?.to_string_lossy()));
    }
    if value.contains('{') { return Err(()); }
    Ok(base.join(value.as_ref()))
}

fn config_relative_dir(value: &str, config_dir: &Path, workspace_root: impl FnOnce() -> Option<PathBuf>) -> Result<PathBuf, ()> {
    expand_build_dir_value(value, config_dir.parent().unwrap_or(config_dir), workspace_root)
}

fn query_build_dir_metadata(
    tc: &Toolchain,
    parsed: &CargoArgs,
    place: &ConfigPlace,
    project_dir: &Path,
) -> Result<(Option<PathBuf>, PathBuf), String> {
    let mut query = Command::new(&tc.cargo);
    apply_test_env_to_command(&mut query);
    query.current_dir(place.start.as_deref().unwrap_or(&place.cwd))
        .env("CARGO_HOME", &place.cargo_home)
        .env("RUSTC", &tc.rustc);
    if !parsed.config_args.unstable.is_empty() && !tc.nightly() { query.env("RUSTC_BOOTSTRAP", "1"); }
    for flag in &parsed.config_args.unstable { query.arg("-Z").arg(flag); }
    for value in &parsed.config_args.overrides {
        query.arg("--config");
        let path = place.cwd.join(value);
        if place.start.as_deref() != Some(&place.cwd) && path.is_file() { query.arg(path); } else { query.arg(value); }
    }
    query.args(["metadata", "--format-version=1", "--no-deps", "--offline"]);
    if parsed.project.is_some() { query.arg("--manifest-path").arg(project_dir.join("Cargo.toml")); }
    let output = crate::child::output(&mut query).map_err(|e| format!("cargo metadata: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(stderr.lines().find(|l| !l.trim().is_empty()).unwrap_or("cargo metadata failed").trim().to_owned());
    }
    let metadata: serde_json::Value = serde_json::from_slice(&output.stdout).map_err(|e| format!("cargo metadata JSON: {e}"))?;
    let target_dir = metadata["target_directory"].as_str().filter(|s| !s.is_empty()).map(PathBuf::from)
        .ok_or_else(|| "cargo metadata omitted target_directory".to_string())?;
    let build_dir = metadata["build_directory"].as_str().filter(|s| !s.is_empty()).map(PathBuf::from);
    Ok((build_dir, target_dir))
}

struct BuildDirTemplateSource<'a> {
    kind: &'a str,
    base_dir: &'a Path,
    raw_value: &'a str,
}

fn build_dir_cache_path(
    cache_dir: &Path,
    tc: &Toolchain,
    ws_root: &Path,
    project_dir: &Path,
    source: &BuildDirTemplateSource<'_>,
    place: &ConfigPlace,
    unstable: &[String],
) -> PathBuf {
    let canonical_project = fs::canonicalize(project_dir).unwrap_or_else(|_| project_dir.to_path_buf());
    let mut h = Hasher::derive_key("forge build-dir metadata v1");
    h.field(&tc.version);
    h.field(ws_root.as_os_str().as_encoded_bytes());
    h.field(canonical_project.as_os_str().as_encoded_bytes());
    h.field(source.kind);
    h.field(source.base_dir.as_os_str().as_encoded_bytes());
    h.field(source.raw_value);
    h.field(place.cargo_home.as_os_str().as_encoded_bytes());
    for var in ["CARGO_CACHE_HOME", "XDG_CACHE_HOME", "HOME", "USERPROFILE", "LOCALAPPDATA"] {
        match env_var_os(var) {
            Some(v) => { h.field("1"); h.field(v.as_os_str().as_encoded_bytes()); }
            None => h.field("0"),
        }
    }
    h.field(unstable.len().to_string());
    for z in unstable { h.field(z); }
    cache_dir.join(format!("build-dir-v1-{}", &h.hex()[..24]))
}

fn cached_cargo_build_dir(
    tc: &Toolchain, parsed: &CargoArgs, place: &ConfigPlace, project_dir: &Path, ws_root: Option<&Path>, source: &BuildDirTemplateSource<'_>,
) -> Result<PathBuf, String> {
    cached_cargo_build_dir_in(&env_forge_home().join("cache"), tc, parsed, place, project_dir, ws_root, source)
}

fn cached_cargo_build_dir_in(
    cache_dir: &Path, tc: &Toolchain, parsed: &CargoArgs, place: &ConfigPlace, project_dir: &Path, ws_root: Option<&Path>, source: &BuildDirTemplateSource<'_>,
) -> Result<PathBuf, String> {
    let cache_root = ws_root.map(Path::to_path_buf).unwrap_or_else(|| fs::canonicalize(project_dir).unwrap_or_else(|_| project_dir.to_path_buf()));
    let cache_path = build_dir_cache_path(cache_dir, tc, &cache_root, project_dir, source, place, &parsed.config_args.unstable);
    if let Ok(text) = fs::read_to_string(&cache_path) {
        let trimmed = text.trim_end_matches(['\r', '\n']);
        if !trimmed.is_empty() && !trimmed.contains(['\0', '\n', '\r']) && Path::new(trimmed).is_absolute() {
            return Ok(PathBuf::from(trimmed));
        }
    }
    let (build_dir, _) = query_build_dir_metadata(tc, parsed, place, project_dir)?;
    let build_dir = build_dir.ok_or_else(|| "cargo metadata did not report build_directory".to_string())?;
    if let Some(s) = build_dir.to_str() && !s.is_empty() && !s.contains(['\0', '\n', '\r']) && build_dir.is_absolute() {
        let _ = write_cache_atomic(&cache_path, s);
    }
    Ok(build_dir)
}

fn resolve_via_cargo_metadata_uncached(
    parsed: &CargoArgs, cwd: &Path, project_dir: &Path, place: &ConfigPlace, tc: Option<&Toolchain>, context: &str,
) -> Result<PathBuf, BuildDirUnresolved> {
    let Some(tc) = tc else { return Err(BuildDirUnresolved::new(format!("{context}: requires Cargo to resolve"))); };
    let (build_dir, target_dir) = query_build_dir_metadata(tc, parsed, place, project_dir)
        .map_err(|e| BuildDirUnresolved::new(format!("{context}: {e}")))?;
    if let Some(cli_target) = target_dir_arg(&parsed.cargo) {
        if let Some(bd) = build_dir {
            if bd != target_dir { return Ok(bd); }
            return match query_config(tc, &parsed.config_args, place, "build.build-dir") {
                Ok(Some(_)) => Ok(bd),
                Ok(None) => Ok(cwd.join(cli_target)),
                Err(e) => Err(BuildDirUnresolved::new(format!("{context}: {e}"))),
            };
        }
        return Ok(cwd.join(cli_target));
    }
    Ok(build_dir.unwrap_or(target_dir))
}

/// Resolves Cargo's build directory across `--config`, env, `.cargo/config[.toml]`, `$CARGO_HOME`, and `--target-dir`.
fn resolve_build_dir_exact(
    parsed: &CargoArgs, cwd: &Path, project_dir: &Path, ws_root_hint: Option<&Path>, tc: Option<&Toolchain>,
) -> Result<PathBuf, BuildDirUnresolved> {
    let var = |name: &str| env_var_os(name).filter(|v| !v.is_empty());
    let place = ConfigPlace::in_dir(cwd, parsed)
        .map_err(|e| BuildDirUnresolved::new(format!("cannot locate Cargo config: {e}")))?;
    let mut cached_ws_root: Option<Option<PathBuf>> = ws_root_hint.map(|r| Some(r.to_path_buf()));
    let mut ws_root = || cached_ws_root.get_or_insert_with(|| workspace_root(project_dir)).clone();
    let uncached = |ctx: &str| resolve_via_cargo_metadata_uncached(parsed, cwd, project_dir, &place, tc, ctx);

    let overrides = inspect_config_overrides(cwd, &parsed.config_args.overrides);
    if overrides.needs_cargo_build_dir {
        return uncached("cannot resolve --config build/target dir");
    }
    // 1. `build.build-dir`: `--config` > `CARGO_BUILD_BUILD_DIR` > config files.
    if let Some((val, from_file)) = overrides.build_dir {
        if val.is_empty() { return Err(BuildDirUnresolved::new("build.build-dir is empty in --config")); }
        if from_file && !Path::new(&val).is_absolute() && !val.starts_with("{workspace-root}") {
            return uncached("cannot resolve build.build-dir from --config file");
        }
        if let Ok(dir) = expand_build_dir_value(&val, cwd, &mut ws_root) { return Ok(dir); }
        if from_file { return uncached("cannot resolve build.build-dir from --config file"); }
        let Some(tc) = tc else { return Err(BuildDirUnresolved::new("build.build-dir template in --config requires Cargo to resolve")); };
        let root = ws_root();
        let source = BuildDirTemplateSource { kind: "cli", base_dir: cwd, raw_value: &val };
        return cached_cargo_build_dir(tc, parsed, &place, project_dir, root.as_deref(), &source)
            .map_err(|e| BuildDirUnresolved::new(format!("cannot resolve build.build-dir from --config ({e})")));
    }
    if let Some(raw) = var("CARGO_BUILD_BUILD_DIR") {
        if let Some(s) = raw.to_str() {
            if let Ok(dir) = expand_build_dir_value(s, cwd, &mut ws_root) { return Ok(dir); }
            let Some(tc) = tc else { return Err(BuildDirUnresolved::new("CARGO_BUILD_BUILD_DIR template requires Cargo to resolve")); };
            let root = ws_root();
            let source = BuildDirTemplateSource { kind: "env", base_dir: cwd, raw_value: s };
            return cached_cargo_build_dir(tc, parsed, &place, project_dir, root.as_deref(), &source)
                .map_err(|e| BuildDirUnresolved::new(format!("cannot resolve CARGO_BUILD_BUILD_DIR ({e})")));
        }
        if raw.as_encoded_bytes().contains(&b'{') { return uncached("cannot resolve CARGO_BUILD_BUILD_DIR"); }
        return Ok(cwd.join(raw));
    }
    let cfg = read_build_dir_config(place.dirs()).map_err(|ConfigReadError::Invalid(path)| {
        BuildDirUnresolved::new(format!("cannot parse Cargo config {}", path.display()))
    })?;
    if let Some((val, config_dir)) = cfg.build_dir {
        let cfg_path = config_file(&config_dir);
        if val.is_empty() { return Err(BuildDirUnresolved::new(format!("build.build-dir is empty in {}", cfg_path.display()))); }
        if let Ok(dir) = config_relative_dir(&val, &config_dir, &mut ws_root) { return Ok(dir); }
        let Some(tc) = tc else { return Err(BuildDirUnresolved::new(format!("build.build-dir in {} requires Cargo to resolve", cfg_path.display()))); };
        let root = ws_root();
        let source = BuildDirTemplateSource { kind: "config", base_dir: &config_dir, raw_value: &val };
        return cached_cargo_build_dir(tc, parsed, &place, project_dir, root.as_deref(), &source)
            .map_err(|e| BuildDirUnresolved::new(format!("build.build-dir in {} could not be resolved ({e})", cfg_path.display())));
    }
    if let Some(inc_path) = cfg.include_before_build_dir {
        return uncached(&format!("cannot resolve included Cargo config from {}", inc_path.display()));
    }
    // 2. Fallback to target-dir: `--target-dir` > `CARGO_TARGET_DIR` > `--config` > `CARGO_BUILD_TARGET_DIR` > config > `<ws>/target`.
    if let Some(dir) = target_dir_arg(&parsed.cargo) { return Ok(cwd.join(dir)); }
    if let Some(dir) = var("CARGO_TARGET_DIR") { return Ok(cwd.join(dir)); }
    if let Some((val, from_file)) = overrides.target_dir {
        if val.is_empty() { return Err(BuildDirUnresolved::new("build.target-dir is empty in --config")); }
        if from_file && !Path::new(&val).is_absolute() { return uncached("cannot resolve build.target-dir from --config file"); }
        return Ok(cwd.join(val));
    }
    if let Some(dir) = var("CARGO_BUILD_TARGET_DIR") { return Ok(cwd.join(dir)); }
    if let Some((val, config_dir)) = cfg.target_dir {
        if val.is_empty() { return Err(BuildDirUnresolved::new(format!("build.target-dir is empty in {}", config_file(&config_dir).display()))); }
        return Ok(config_dir.parent().unwrap_or(&config_dir).join(val));
    }
    if let Some(inc_path) = cfg.include_before_target_dir {
        return uncached(&format!("cannot resolve included Cargo config from {}", inc_path.display()));
    }
    ws_root().map(|root| root.join("target")).ok_or_else(BuildDirUnresolved::silent)
}

fn resolve_build_dir(parsed: &CargoArgs, cwd: &Path, project_dir: &Path, tc: &Toolchain) -> PathBuf {
    resolve_build_dir_exact(parsed, cwd, project_dir, None, Some(tc))
        .unwrap_or_else(|_| workspace_root(project_dir).unwrap_or_else(|| project_dir.to_path_buf()).join("target"))
}

fn profile_dir_name(profile: &str) -> Option<&str> {
    match profile {
        "dev" | "test" => Some("debug"),
        "bench" => Some("release"),
        name if !name.is_empty() && name.chars().all(|c| c.is_alphanumeric() || c == '_' || c == '-') => Some(name),
        _ => None,
    }
}

const FP_SCAN_CACHE_FILE: &str = ".forge-fp-scan";
const FP_SCAN_CACHE_MAGIC: &[u8; 5] = b"FFPS\x03";

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum WatchedDirKind { Root = 0, Pkg = 1, OtherHashDir = 2, FpFineGrained = 3, FpClassic = 4 }

impl WatchedDirKind {
    fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Root),
            1 => Some(Self::Pkg),
            2 => Some(Self::OtherHashDir),
            3 => Some(Self::FpFineGrained),
            4 => Some(Self::FpClassic),
            _ => None,
        }
    }
}

struct WatchedDir { kind: WatchedDirKind, rel_path: OsString, stamp: Option<store::FileIdentity> }
struct WatchedUnit { dir_idx: u32, dep_name: OsString, stamp: store::FileIdentity }
struct FpScanCache { non_forge_lib_hashes: Vec<u64>, dirs: Vec<WatchedDir>, units: Vec<WatchedUnit> }

impl FpScanCache {
    fn encode(&self) -> Option<Vec<u8>> {
        let mut out = Vec::with_capacity(self.dirs.len() * 96 + self.units.len() * 80 + 64);
        out.extend_from_slice(FP_SCAN_CACHE_MAGIC);
        out.extend_from_slice(&u32::try_from(self.non_forge_lib_hashes.len()).ok()?.to_le_bytes());
        for &h in &self.non_forge_lib_hashes { out.extend_from_slice(&h.to_le_bytes()); }
        out.extend_from_slice(&u32::try_from(self.dirs.len()).ok()?.to_le_bytes());
        for d in &self.dirs {
            out.push(d.kind as u8);
            let raw = crate::util::os_str_bytes(&d.rel_path)?;
            out.extend_from_slice(&u16::try_from(raw.len()).ok()?.to_le_bytes());
            out.extend_from_slice(raw);
            match d.stamp {
                None => out.push(0),
                Some(st) => { out.push(1); crate::util::encode_file_identity(&st, &mut out); }
            }
        }
        out.extend_from_slice(&u32::try_from(self.units.len()).ok()?.to_le_bytes());
        for u in &self.units {
            out.extend_from_slice(&u.dir_idx.to_le_bytes());
            let raw = crate::util::os_str_bytes(&u.dep_name)?;
            out.extend_from_slice(&u16::try_from(raw.len()).ok()?.to_le_bytes());
            out.extend_from_slice(raw);
            crate::util::encode_file_identity(&u.stamp, &mut out);
        }
        Some(out)
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        let mut r = crate::util::BinReader::new(bytes.strip_prefix(FP_SCAN_CACHE_MAGIC)?);
        let lib_count = r.take_u32()? as usize;
        let mut non_forge_lib_hashes = Vec::with_capacity(lib_count.min(1024));
        for _ in 0..lib_count { non_forge_lib_hashes.push(r.take_u64()?); }
        let dir_count = r.take_u32()? as usize;
        let mut dirs = Vec::with_capacity(dir_count.min(4096));
        for _ in 0..dir_count {
            let kind = WatchedDirKind::from_u8(r.take_u8()?)?;
            let path_len = r.take_u16()? as usize;
            let rel_path = crate::util::decode_os_bytes(r.take_exact(path_len)?)?;
            let stamp = match r.take_u8()? { 0 => None, 1 => Some(r.take_identity()?), _ => return None };
            dirs.push(WatchedDir { kind, rel_path, stamp });
        }
        let unit_count = r.take_u32()? as usize;
        let mut units = Vec::with_capacity(unit_count.min(4096));
        for _ in 0..unit_count {
            let dir_idx = r.take_u32()?;
            if dir_idx as usize >= dirs.len() { return None; }
            let name_len = r.take_u16()? as usize;
            let dep_name = crate::util::decode_os_bytes(r.take_exact(name_len)?)?;
            units.push(WatchedUnit { dir_idx, dep_name, stamp: r.take_identity()? });
        }
        r.is_eof().then_some(Self { non_forge_lib_hashes, dirs, units })
    }
}

fn write_fp_scan_cache(profile_dir: &Path, cache: &FpScanCache) {
    if let Some(bytes) = cache.encode() {
        let _ = store::write_file_atomic(&profile_dir.join(FP_SCAN_CACHE_FILE), &bytes);
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ScanOutcome { CacheHit, CleanWritten, NeedsPostBuildRefresh }

#[derive(Clone, Copy, PartialEq, Eq)]
enum UnitLayout { FineGrained, Classic }

#[derive(Clone, Copy, PartialEq, Eq)]
enum UnitClass { CheckOnly, BuildScript, ProcMacro, Lib, TargetCodegen }

struct DiscoveredUnit {
    out_dir: Option<PathBuf>,
    unit_hash: String,
    fp_stem: String,
    hash_file: PathBuf,
    dep_file: PathBuf,
    json_file: PathBuf,
    has_forge_dep: bool,
    layout: UnitLayout,
    dir_idx: u32,
    dep_name: OsString,
    dep_stamp: Option<store::FileIdentity>,
}

struct FingerprintMeta { profile: u64, dep_hashes: Vec<u64> }

use crate::util::is_hex16;

fn parse_fingerprint_hash(path: &Path) -> Option<u64> {
    let text = fs::read_to_string(path).ok()?;
    let hex = text.trim();
    if hex.len() != 16 { return None; }
    let mut bytes = [0u8; 8];
    for (i, slot) in bytes.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(u64::from_le_bytes(bytes))
}

fn parse_fingerprint_json(path: &Path) -> Option<FingerprintMeta> {
    let val: serde_json::Value = serde_json::from_str(&fs::read_to_string(path).ok()?).ok()?;
    let profile = val.get("profile")?.as_u64()?;
    let dep_hashes = val.get("deps").and_then(|d| d.as_array())
        .map(|arr| arr.iter().filter_map(|item| item.as_array()?.get(3)?.as_u64()).collect())
        .unwrap_or_default();
    Some(FingerprintMeta { profile, dep_hashes })
}

fn invalidate_unit(u: &DiscoveredUnit) {
    let _ = fs::remove_file(&u.hash_file);
    let _ = fs::remove_file(&u.dep_file);
}

fn proc_macro_cache_file(artifact: &Path) -> PathBuf {
    let mut name = artifact.file_name().unwrap_or_default().to_os_string();
    name.push(".proc-macro");
    artifact.parent().unwrap_or(Path::new(".")).join(".forge-ids").join(name)
}

fn is_proc_macro_dylib(path: &Path) -> bool {
    let started = SystemTime::now();
    let cache = proc_macro_cache_file(path);
    if let Ok(md) = fs::metadata(path)
        && store::settled(&md, started)
        && let Some(cur_stamp) = crate::wrapper::extern_stamp(&md)
        && let Ok(text) = fs::read_to_string(&cache)
        && let Some((flag, recorded)) = text.trim_end().strip_prefix("1\t").and_then(|r| r.split_once('\t'))
        && recorded == cur_stamp
    {
        match flag { "0" => return false, "1" => return true, _ => {} }
    }
    let Ok((data, stamp)) = crate::wrapper::read_with_stamp(path) else { return false };
    let is_pm = crate::wrapper::contains(&data, b"__rustc_proc_macro_decls_");
    if let Some(st) = stamp {
        let _ = crate::wrapper::write_artifact_record(&cache, &format!("1\t{}\t{st}\n", is_pm as u8));
    }
    is_pm
}

fn depfile_target_paths(text: &str) -> Vec<PathBuf> {
    text.lines()
        .filter_map(|line| {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') { return None; }
            let (target, deps) = line.split_once(": ")?;
            (!deps.trim().is_empty()).then(|| PathBuf::from(target.replace("\\ ", " ")))
        })
        .collect()
}

fn classify_artifact_paths(paths: impl IntoIterator<Item = PathBuf>, fp_stem: &str) -> UnitClass {
    let (mut has_codegen, mut has_rmeta, mut non_dylib_codegen, mut dylib_artifact) = (false, false, false, None);
    for path in paths {
        let Some(name) = path.file_name().and_then(OsStr::to_str) else { continue };
        if name.starts_with('.') || name.ends_with(".dll.lib") { continue; }
        match path.extension().and_then(OsStr::to_str) {
            Some("d" | "pdb" | "dwp" | "forge-lto" | "o" | "obj" | "exp") => {}
            Some("rmeta") => has_rmeta = true,
            Some("dylib" | "so" | "dll") => { has_codegen = true; dylib_artifact = Some(path); }
            _ => { has_codegen = true; non_dylib_codegen = true; }
        }
    }
    if !has_codegen { return UnitClass::CheckOnly; }
    if !has_rmeta && !non_dylib_codegen && dylib_artifact.as_deref().is_some_and(is_proc_macro_dylib) {
        return UnitClass::ProcMacro;
    }
    if fp_stem.starts_with("lib-") { UnitClass::Lib } else { UnitClass::TargetCodegen }
}

struct DiscoverState {
    scan_started: SystemTime,
    all_settled: bool,
    units: Vec<DiscoveredUnit>,
}

/// Reads a small file to EOF without `read_to_end`'s extra stat/seek syscalls.
fn read_small_file(f: &mut fs::File, out: &mut Vec<u8>) -> io::Result<()> {
    let mut chunk = [0u8; 4096];
    loop {
        match f.read(&mut chunk) {
            Ok(0) => return Ok(()),
            Ok(n) => out.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
}

fn discover_units_in_fp_dir(
    fp_dir: &Path, out_dir: Option<PathBuf>, unit_hash: &str, layout: UnitLayout, dir_idx: u32, state: &mut DiscoverState,
) {
    let Ok(entries) = fs::read_dir(fp_dir) else { return };
    let listed: Vec<(OsString, Option<fs::FileType>)> = entries.flatten().map(|e| (e.file_name(), e.file_type().ok())).collect();
    let is_file = |name: &str| {
        listed.iter().any(|(n, kind)| {
            n == name && match kind {
                Some(kind) if !kind.is_symlink() => kind.is_file(),
                _ => fp_dir.join(name).is_file(),
            }
        })
    };
    for (name, _) in &listed {
        let Some(name) = name.to_str() else { continue };
        let Some(fp_stem) = name.strip_suffix(".json") else { continue };
        if fp_stem.starts_with("run-build-script-") || fp_stem.starts_with("doc-") || !is_file(fp_stem) {
            continue;
        }
        let dep_name = OsString::from(format!("dep-{fp_stem}"));
        let dep_file = fp_dir.join(&dep_name);
        let Ok(mut f) = fs::File::open(&dep_file) else { continue };
        let mut dep_bytes = Vec::new();
        if read_small_file(&mut f, &mut dep_bytes).is_err() { continue; }
        let dep_stamp = store::FileIdentity::from_file(&f)
            .filter(|id| dep_bytes.len() as u64 == id.len && id.settled(state.scan_started));
        if dep_stamp.is_none() { state.all_settled = false; }
        state.units.push(DiscoveredUnit {
            out_dir: out_dir.clone(),
            unit_hash: unit_hash.to_owned(),
            fp_stem: fp_stem.to_owned(),
            hash_file: fp_dir.join(fp_stem),
            dep_file,
            json_file: fp_dir.join(name),
            has_forge_dep: ConfigScope::recorded_in(&dep_bytes),
            layout,
            dir_idx,
            dep_name,
            dep_stamp,
        });
    }
}

fn try_fp_scan_cache(profile_dir: &Path, scan_started: SystemTime) -> bool {
    let Ok(raw) = fs::read(profile_dir.join(FP_SCAN_CACHE_FILE)) else { return false };
    let Some(mut cache) = FpScanCache::decode(&raw) else { return false };

    let watched = cache.dirs.len();
    let parts = par_ranges(watched + cache.units.len(), |range| -> Option<Vec<usize>> {
        let mut path_buf = PathBuf::with_capacity(profile_dir.as_os_str().len() + 96);
        let mut changed = Vec::new();
        for i in range {
            path_buf.clear();
            path_buf.push(profile_dir);
            if let Some(dir) = cache.dirs.get(i) {
                path_buf.push(&dir.rel_path);
                match dir.stamp {
                    None => match fs::metadata(&path_buf) {
                        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                        _ => return None,
                    },
                    Some(expected) => {
                        if !store::FileIdentity::from_path(&path_buf).is_some_and(|id| id.settled(scan_started) && id == expected) {
                            match dir.kind {
                                WatchedDirKind::Root | WatchedDirKind::Pkg | WatchedDirKind::OtherHashDir => return None,
                                WatchedDirKind::FpFineGrained | WatchedDirKind::FpClassic => changed.push(i),
                            }
                        }
                    }
                }
            } else {
                let unit = &cache.units[i - watched];
                let dir_idx = unit.dir_idx as usize;
                path_buf.push(&cache.dirs[dir_idx].rel_path);
                path_buf.push(&unit.dep_name);
                if !store::FileIdentity::from_path(&path_buf).is_some_and(|id| id.settled(scan_started) && id == unit.stamp) {
                    changed.push(dir_idx);
                }
            }
        }
        Some(changed)
    });
    let mut changed_fp_dirs = HashSet::new();
    for part in parts {
        let Some(changed) = part else { return false };
        changed_fp_dirs.extend(changed);
    }
    if changed_fp_dirs.is_empty() { return true; }
    if changed_fp_dirs.len() > 32 { return false; }

    let non_forge_lib_set: HashSet<u64> = cache.non_forge_lib_hashes.iter().copied().collect();
    let empty_classic_depfiles = HashMap::new();
    let mut all_settled = true;
    let mut new_dir_stamps = HashMap::with_capacity(changed_fp_dirs.len());
    let mut new_units = Vec::new();

    for &dir_idx in &changed_fp_dirs {
        let dir = &cache.dirs[dir_idx];
        let fp_dir = profile_dir.join(&dir.rel_path);
        let store::DirIdentity::Dir(Some(new_stamp)) = store::FileIdentity::dir_from_path(&fp_dir) else { return false };
        all_settled &= new_stamp.settled(scan_started);
        new_dir_stamps.insert(dir_idx, new_stamp);

        let (layout, out_dir, unit_hash) = match dir.kind {
            WatchedDirKind::FpFineGrained => {
                let Some(hash_dir) = fp_dir.parent() else { return false };
                let Some(unit_hash) = hash_dir.file_name().and_then(OsStr::to_str) else { return false };
                (UnitLayout::FineGrained, Some(hash_dir.join("out")), unit_hash.to_owned())
            }
            WatchedDirKind::FpClassic => {
                let Some((_, unit_hash)) = fp_dir.file_name().and_then(OsStr::to_str).and_then(|s| s.rsplit_once('-')) else {
                    return false;
                };
                (UnitLayout::Classic, None, unit_hash.to_owned())
            }
            _ => return false,
        };
        let mut discovered = DiscoverState { scan_started, all_settled, units: Vec::new() };
        discover_units_in_fp_dir(&fp_dir, out_dir, &unit_hash, layout, dir_idx as u32, &mut discovered);
        all_settled = discovered.all_settled;

        for u in &discovered.units {
            if u.has_forge_dep {
                if !non_forge_lib_set.is_empty()
                    && parse_fingerprint_json(&u.json_file).is_none_or(|m| m.dep_hashes.iter().any(|h| non_forge_lib_set.contains(h)))
                {
                    return false;
                }
            } else if layout != UnitLayout::FineGrained || classify_unit(u, &empty_classic_depfiles) != UnitClass::CheckOnly {
                return false;
            }
            if let Some(stamp) = u.dep_stamp {
                new_units.push(WatchedUnit { dir_idx: u.dir_idx, dep_name: u.dep_name.clone(), stamp });
            }
        }
    }
    if all_settled {
        for (dir_idx, st) in new_dir_stamps { cache.dirs[dir_idx].stamp = Some(st); }
        cache.units.retain(|u| !changed_fp_dirs.contains(&(u.dir_idx as usize)));
        cache.units.extend(new_units);
        write_fp_scan_cache(profile_dir, &cache);
    }
    true
}

fn index_classic_depfiles(dir: &Path, is_example: bool, map: &mut HashMap<(bool, String), PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let name = entry.file_name();
        if let Some((_, hash)) = name.to_str().and_then(|s| s.strip_suffix(".d")).and_then(|s| s.rsplit_once('-'))
            && is_hex16(hash)
        {
            map.insert((is_example, hash.to_owned()), entry.path());
        }
    }
}

fn classify_unit(u: &DiscoveredUnit, classic_depfiles: &HashMap<(bool, String), PathBuf>) -> UnitClass {
    if u.fp_stem.starts_with("build-script-") { return UnitClass::BuildScript; }
    match u.layout {
        UnitLayout::FineGrained => {
            let Some(entries) = u.out_dir.as_deref().and_then(|d| fs::read_dir(d).ok()) else { return UnitClass::CheckOnly };
            let paths = entries.flatten().filter_map(|e| (!e.file_type().ok()?.is_dir()).then(|| e.path()));
            classify_artifact_paths(paths, &u.fp_stem)
        }
        UnitLayout::Classic => {
            let Some(dep_path) = classic_depfiles.get(&(u.fp_stem.starts_with("example-"), u.unit_hash.clone())) else {
                return UnitClass::CheckOnly;
            };
            fs::read_to_string(dep_path).map_or(UnitClass::CheckOnly, |t| classify_artifact_paths(depfile_target_paths(&t), &u.fp_stem))
        }
    }
}

const FP_SCAN_THREADS: usize = 8;
const FP_SCAN_PER_THREAD: usize = 32;

/// Runs `f` over contiguous chunks of `0..len` on scoped threads, falling back to inline on small inputs or spawn errors.
fn par_ranges<R: Send>(len: usize, f: impl Fn(std::ops::Range<usize>) -> R + Sync) -> Vec<R> {
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(FP_SCAN_THREADS)
        .min(len / FP_SCAN_PER_THREAD)
        .max(1);
    if threads == 1 { return vec![f(0..len)]; }
    let chunk = len.div_ceil(threads);
    let f = &f;
    std::thread::scope(|s| {
        let started: Vec<_> = (0..len)
            .step_by(chunk)
            .map(|start| {
                let range = start..(start + chunk).min(len);
                let thread = std::thread::Builder::new().spawn_scoped(s, { let r = range.clone(); move || f(r) });
                (range, thread.ok())
            })
            .collect();
        started
            .into_iter()
            .map(|(range, thread)| match thread {
                Some(t) => t.join().unwrap_or_else(|p| std::panic::resume_unwind(p)),
                None => f(range),
            })
            .collect()
    })
}

struct ScanPart { dirs: Vec<WatchedDir>, found: DiscoverState }

impl ScanPart {
    fn new(scan_started: SystemTime) -> ScanPart {
        ScanPart { dirs: Vec::new(), found: DiscoverState { scan_started, all_settled: cfg!(any(unix, windows)), units: Vec::new() } }
    }

    fn record(&mut self, kind: WatchedDirKind, rel_path: OsString, entry: Option<Option<store::FileIdentity>>) -> u32 {
        let stamp = entry.and_then(|id| {
            self.found.all_settled &= id.is_some_and(|id| id.settled(self.found.scan_started));
            id
        });
        let idx = self.dirs.len() as u32;
        self.dirs.push(WatchedDir { kind, rel_path, stamp });
        idx
    }

    fn append(&mut self, part: ScanPart) {
        let offset = self.dirs.len() as u32;
        self.dirs.extend(part.dirs);
        self.found.units.extend(part.found.units.into_iter().map(|mut u| { u.dir_idx += offset; u }));
        self.found.all_settled &= part.found.all_settled;
    }
}

fn dir_entries(dir: &Path) -> Vec<(PathBuf, OsString)> {
    fs::read_dir(dir).map(|rd| rd.flatten().map(|e| (e.path(), e.file_name())).collect()).unwrap_or_default()
}

fn scan_fine_grained_pkgs(pkgs: &[(PathBuf, OsString)], scan_started: SystemTime) -> ScanPart {
    let mut part = ScanPart::new(scan_started);
    for (pkg_path, pkg_name) in pkgs {
        let store::DirIdentity::Dir(pkg_id) = store::FileIdentity::dir_from_path(pkg_path) else { continue };
        let pkg_rel = Path::new("build").join(pkg_name);
        part.record(WatchedDirKind::Pkg, pkg_rel.clone().into_os_string(), Some(pkg_id));
        let Ok(hashes) = fs::read_dir(pkg_path) else { continue };
        for hash_entry in hashes.flatten() {
            let hash_name = hash_entry.file_name();
            let Some(unit_hash) = hash_name.to_str() else { continue };
            let hash_path = hash_entry.path();
            let fp_dir = hash_path.join("fingerprint");
            match store::FileIdentity::dir_from_path(&fp_dir) {
                store::DirIdentity::Dir(fp_id) => {
                    let dir_idx = part.record(WatchedDirKind::FpFineGrained, pkg_rel.join(&hash_name).join("fingerprint").into_os_string(), Some(fp_id));
                    discover_units_in_fp_dir(&fp_dir, Some(hash_path.join("out")), unit_hash, UnitLayout::FineGrained, dir_idx, &mut part.found);
                }
                _ => if let store::DirIdentity::Dir(hash_id) = store::FileIdentity::dir_from_path(&hash_path) {
                    part.record(WatchedDirKind::OtherHashDir, pkg_rel.join(&hash_name).into_os_string(), Some(hash_id));
                }
            }
        }
    }
    part
}

fn scan_classic_fp_dirs(entries: &[(PathBuf, OsString)], scan_started: SystemTime) -> ScanPart {
    let mut part = ScanPart::new(scan_started);
    for (dir_path, name) in entries {
        let Some((_, unit_hash)) = name.to_str().and_then(|s| s.rsplit_once('-')) else { continue };
        if !is_hex16(unit_hash) { continue; }
        let store::DirIdentity::Dir(dir_id) = store::FileIdentity::dir_from_path(dir_path) else { continue };
        let dir_idx = part.record(WatchedDirKind::FpClassic, Path::new(".fingerprint").join(name).into_os_string(), Some(dir_id));
        discover_units_in_fp_dir(dir_path, None, unit_hash, UnitLayout::Classic, dir_idx, &mut part.found);
    }
    part
}

fn discover_profile_units(profile_dir: &Path, scan_started: SystemTime) -> ScanPart {
    let mut scan = ScanPart::new(scan_started);
    for (root, classic) in [("build", false), (".fingerprint", true)] {
        let root_dir = profile_dir.join(root);
        match store::FileIdentity::dir_from_path(&root_dir) {
            store::DirIdentity::Dir(root_id) => {
                scan.record(WatchedDirKind::Root, OsString::from(root), Some(root_id));
                let entries = dir_entries(&root_dir);
                for part in par_ranges(entries.len(), |r| if classic { scan_classic_fp_dirs(&entries[r], scan_started) } else { scan_fine_grained_pkgs(&entries[r], scan_started) }) {
                    scan.append(part);
                }
            }
            store::DirIdentity::NotFound => { scan.record(WatchedDirKind::Root, OsString::from(root), None); }
            store::DirIdentity::NotDir | store::DirIdentity::OtherError => scan.found.all_settled = false,
        }
    }
    scan
}

/// Invalidates plain-Cargo LLVM target codegen fingerprints in `profile_dir` while preserving check-only `.rmeta` and host code.
fn invalidate_plain_cargo_units(profile_dir: &Path) -> ScanOutcome {
    scan_plain_cargo_units(profile_dir, true)
}

fn refresh_plain_cargo_scan_cache(profile_dir: &Path) {
    let _ = scan_plain_cargo_units(profile_dir, false);
}

fn scan_plain_cargo_units(profile_dir: &Path, invalidate: bool) -> ScanOutcome {
    if !profile_dir.is_dir() { return ScanOutcome::NeedsPostBuildRefresh; }
    let scan_started = SystemTime::now();
    if try_fp_scan_cache(profile_dir, scan_started) { return ScanOutcome::CacheHit; }

    let ScanPart { dirs: watched_dirs, found: DiscoverState { mut all_settled, units, .. } } = discover_profile_units(profile_dir, scan_started);
    let finish_clean = |dirs: Vec<WatchedDir>, units: &[DiscoveredUnit], non_forge_lib_hashes: Vec<u64>, settled: bool| -> ScanOutcome {
        if settled
            && let Some(watched_units) = units
                .iter()
                .map(|u| u.dep_stamp.map(|stamp| WatchedUnit { dir_idx: u.dir_idx, dep_name: u.dep_name.clone(), stamp }))
                .collect::<Option<Vec<_>>>()
        {
            write_fp_scan_cache(profile_dir, &FpScanCache { non_forge_lib_hashes, dirs, units: watched_units });
            return ScanOutcome::CleanWritten;
        }
        let _ = fs::remove_file(profile_dir.join(FP_SCAN_CACHE_FILE));
        ScanOutcome::NeedsPostBuildRefresh
    };

    if units.iter().all(|u| u.has_forge_dep) {
        return finish_clean(watched_dirs, &units, Vec::new(), all_settled);
    }
    let mut classic_depfiles = HashMap::new();
    let mut classic_indexed = false;
    let mut index_classic = |map: &mut HashMap<(bool, String), PathBuf>| {
        if !classic_indexed {
            classic_indexed = true;
            index_classic_depfiles(&profile_dir.join("deps"), false, map);
            index_classic_depfiles(&profile_dir.join("examples"), true, map);
        }
    };
    if units.iter().any(|u| !u.has_forge_dep && u.layout == UnitLayout::Classic) {
        index_classic(&mut classic_depfiles);
    }

    let mut classes = vec![None; units.len()];
    let (mut has_non_forge_lib, mut has_non_forge_candidate) = (false, false);
    for (i, u) in units.iter().enumerate().filter(|(_, u)| !u.has_forge_dep) {
        let cls = classify_unit(u, &classic_depfiles);
        classes[i] = Some(cls);
        if cls == UnitClass::Lib { has_non_forge_lib = true; has_non_forge_candidate = true; }
        else if cls == UnitClass::TargetCodegen { has_non_forge_candidate = true; }
    }
    if !has_non_forge_candidate {
        return finish_clean(watched_dirs, &units, Vec::new(), all_settled);
    }
    if !has_non_forge_lib {
        let mut invalidated_any = false;
        for (_, u) in units.iter().enumerate().filter(|(i, u)| !u.has_forge_dep && classes[*i] == Some(UnitClass::TargetCodegen)) {
            invalidated_any = true;
            if invalidate { invalidate_unit(u); }
        }
        if invalidated_any {
            if invalidate { let _ = fs::remove_file(profile_dir.join(FP_SCAN_CACHE_FILE)); }
            return ScanOutcome::NeedsPostBuildRefresh;
        }
        return finish_clean(watched_dirs, &units, Vec::new(), all_settled);
    }

    if units.iter().any(|u| u.has_forge_dep && u.layout == UnitLayout::Classic) {
        index_classic(&mut classic_depfiles);
    }
    for (i, u) in units.iter().enumerate().filter(|(_, u)| u.has_forge_dep) {
        classes[i] = Some(classify_unit(u, &classic_depfiles));
    }

    let metas: Vec<Option<FingerprintMeta>> = units.iter().enumerate()
        .map(|(i, u)| if matches!(classes[i], Some(UnitClass::CheckOnly) | None) { None } else { parse_fingerprint_json(&u.json_file) })
        .collect();
    let (mut target_profiles, mut build_script_profiles) = (HashSet::new(), HashSet::new());
    let mut libs_by_hash: HashMap<u64, Vec<usize>> = HashMap::new();
    let mut lib_hashes = vec![None; units.len()];
    for (i, u) in units.iter().enumerate() {
        let Some(meta) = metas[i].as_ref() else { continue };
        match classes[i] {
            Some(UnitClass::TargetCodegen) => { target_profiles.insert(meta.profile); }
            Some(UnitClass::BuildScript) => { build_script_profiles.insert(meta.profile); }
            Some(UnitClass::Lib) => if let Some(fp_hash) = parse_fingerprint_hash(&u.hash_file) {
                lib_hashes[i] = Some(fp_hash);
                libs_by_hash.entry(fp_hash).or_default().push(i);
            }
            _ => {}
        }
    }
    build_script_profiles.retain(|p| !target_profiles.contains(p));

    let bfs_libs = |seeds: Vec<usize>| -> HashSet<usize> {
        let (mut visited, mut queue) = (HashSet::new(), VecDeque::from(seeds));
        while let Some(cur) = queue.pop_front() {
            let Some(meta) = metas[cur].as_ref() else { continue };
            for &dep_hash in &meta.dep_hashes {
                for &idx in libs_by_hash.get(&dep_hash).into_iter().flatten() {
                    if visited.insert(idx) { queue.push_back(idx); }
                }
            }
        }
        visited
    };
    let seeds_of = |want: UnitClass| -> Vec<usize> {
        classes.iter().enumerate().filter_map(|(i, c)| (*c == Some(want)).then_some(i)).collect()
    };
    let build_script_reachable = bfs_libs(seeds_of(UnitClass::BuildScript));
    let proc_macro_reachable = bfs_libs(seeds_of(UnitClass::ProcMacro));

    let mut target_seeds = Vec::new();
    for (i, c) in classes.iter().enumerate() {
        match c {
            Some(UnitClass::TargetCodegen) => target_seeds.push(i),
            Some(UnitClass::Lib) => if let Some(meta) = metas[i].as_ref() {
                let is_host_dep = build_script_reachable.contains(&i) || proc_macro_reachable.contains(&i) || build_script_profiles.contains(&meta.profile);
                if !is_host_dep || target_profiles.contains(&meta.profile) { target_seeds.push(i); }
            }
            _ => {}
        }
    }
    let mut target_reachable = bfs_libs(target_seeds.clone());
    target_reachable.extend(target_seeds);

    let (mut invalidated_any, mut non_forge_lib_hashes) = (false, Vec::new());
    for (i, u) in units.iter().enumerate().filter(|(_, u)| !u.has_forge_dep) {
        let should_invalidate = match classes[i] {
            Some(UnitClass::CheckOnly | UnitClass::BuildScript | UnitClass::ProcMacro) | None => false,
            Some(UnitClass::TargetCodegen) => true,
            Some(UnitClass::Lib) => {
                let profile = metas[i].as_ref().map(|m| m.profile);
                let is_host_only = !target_reachable.contains(&i)
                    && !profile.is_some_and(|p| target_profiles.contains(&p))
                    && (profile.is_some_and(|p| build_script_profiles.contains(&p))
                        || build_script_reachable.contains(&i)
                        || proc_macro_reachable.contains(&i));
                !is_host_only
            }
        };
        if should_invalidate {
            invalidated_any = true;
            if invalidate { invalidate_unit(u); }
        } else if classes[i] == Some(UnitClass::Lib) {
            match lib_hashes[i] { Some(h) => non_forge_lib_hashes.push(h), None => all_settled = false }
        }
    }
    if invalidated_any {
        if invalidate { let _ = fs::remove_file(profile_dir.join(FP_SCAN_CACHE_FILE)); }
        ScanOutcome::NeedsPostBuildRefresh
    } else {
        finish_clean(watched_dirs, &units, non_forge_lib_hashes, all_settled)
    }
}

fn invalidate_plain_cargo_fingerprints(
    parsed: &CargoArgs, cwd: &Path, project_dir: &Path, tc: &Toolchain, targets: &[String],
    pre_resolved_build_dir: Option<&Result<PathBuf, BuildDirUnresolved>>,
) -> Vec<(PathBuf, ScanOutcome)> {
    let Some(prof) = profile_dir_name(&parsed.profile) else { return Vec::new() };
    let build_dir = match pre_resolved_build_dir {
        Some(Ok(dir)) => dir.clone(),
        Some(Err(_)) => workspace_root(project_dir).unwrap_or_else(|| project_dir.to_path_buf()).join("target"),
        None => resolve_build_dir(parsed, cwd, project_dir, tc),
    };
    let mut refresh = Vec::new();
    let mut run_one = |dir: PathBuf| {
        let outcome = invalidate_plain_cargo_units(&dir);
        if outcome != ScanOutcome::CacheHit { refresh.push((dir, outcome)); }
    };
    if targets.is_empty() {
        run_one(build_dir.join(prof));
        return refresh;
    }
    for t in targets {
        let triple_dir = if t.ends_with(".json") { Path::new(t).file_stem().map(OsStr::to_os_string) } else { Some(OsString::from(t)) };
        if let Some(triple_dir) = triple_dir { run_one(build_dir.join(triple_dir).join(prof)); }
    }
    refresh
}

/// Runs `parsed` with the Forge backend, store, and parallel frontend configured.
pub fn run_cargo(parsed: &CargoArgs, kind: Kind, install_bins: bool) -> CargoRun {
    run_cargo_traced(parsed, kind, install_bins, FrontTrace::from_env(), None)
}

fn emit_note(replay_notes: &mut Vec<String>, quiet: bool, msg: &str) {
    if !quiet {
        let line = format!("forge: {msg}");
        eprintln!("{line}");
        replay_notes.push(line);
    }
}

fn run_cargo_traced(
    parsed: &CargoArgs,
    kind: Kind,
    install_bins: bool,
    mut trace: FrontTrace,
    noop_state: Option<crate::noop_seal::NormalRunState>,
) -> CargoRun {
    let mut replay_notes = Vec::new();
    trace.enter(FrontSpan::StoreAndToolchain);
    let cwd = invocation_dir(parsed);
    let project_dir = parsed.project.as_ref().map_or_else(|| cwd.clone(), |p| cwd.join(p));
    let store_root = Store::resolve_root(&project_dir).path;
    let tc = match find_toolchain_in(parsed.toolchain.as_deref(), &cwd) {
        Ok(tc) => tc,
        Err(e) => {
            eprintln!("forge: {e}");
            return CargoRun { code: 101, stdout: String::new(), rustc_version: String::new() };
        }
    };
    if !parsed.quiet && let Some(notice) = cargo_notice(tc.cargo(), &pass_through_cargo()) {
        emit_note(&mut replay_notes, parsed.quiet, &notice);
    }
    trace.enter(FrontSpan::PowerAndSession);
    let (budget, jobs) = match power_plan(parsed, &tc) {
        Ok(plan) => plan,
        Err(e) => {
            eprintln!("forge: {e}");
            return CargoRun { code: 101, stdout: String::new(), rustc_version: String::new() };
        }
    };
    let session_dir = private_session();
    let session_path = session_dir.as_ref().map(|(_, log)| log.clone());
    let link_tools = if is_frontend_check(parsed.subcommand.as_deref()) {
        LinkTools(None)
    } else {
        session_path.as_deref().map_or(LinkTools(None), LinkTools::find)
    };
    #[cfg(windows)]
    let owner = session_path.as_deref().and_then(|path| windows_session(path).ok());
    #[cfg(windows)]
    let session = owner.as_ref().and(session_path.as_deref());
    #[cfg(not(windows))]
    let session = session_path.as_deref();
    let read_log = || session.and_then(|path| fs::read_to_string(path).ok()).unwrap_or_default();

    let mut cmd = Command::new(&tc.cargo);
    clear_plugin_env(&mut cmd);
    // Strip front-end-only toggles so they cannot enter `wrapper::tracks_env` and bust store keys.
    let (turbo_on, turbo_warning) = parse_turbo_var(std::env::var_os(FORGE_TURBO_ENV).as_deref());
    cmd.env_remove(FORGE_TRACE_ENV)
        .env_remove(crate::noop_seal::FORGE_FAST_NOOP_ENV)
        .env_remove(FORGE_TURBO_ENV);
    if let Some(ref warn) = turbo_warning {
        emit_note(&mut replay_notes, parsed.quiet, &format!("warning: {warn}"));
    }
    if resolve_cgu_cache_setting(std::env::var_os(FORGE_CGU_CACHE_ENV).as_deref(), turbo_on).1 == SettingSource::Turbo {
        cmd.env(FORGE_CGU_CACHE_ENV, "1");
    }
    if let Some(log) = &parsed.timings_log {
        cmd.env(crate::timings::ENV, log);
    }
    let mut cached_config_texts: Option<Vec<(PathBuf, String)>> = None;
    let time_env_enabled = forge::ir::time::enabled();
    let needs_time_log = time_env_enabled
        || parsed.config_args.overrides.iter().any(|o| !o.contains('=') || o.contains(forge::ir::time::ENV) || o.contains("include"))
        || time_log_needed(false, &parsed.config_args.overrides, get_config_texts(&mut cached_config_texts, &cwd));
    let time_lines = needs_time_log.then(|| session_dir.as_ref().and_then(|(dir, _)| TimeLines::create(dir))).flatten();
    match &time_lines {
        Some(lines) => cmd.env(forge::ir::time::LOG_ENV, &lines.path),
        None => cmd.env_remove(forge::ir::time::LOG_ENV),
    };

    let mut cargo_args = parsed.cargo.clone();
    let bin = tc.rustc.parent().unwrap_or(Path::new(""));
    cmd.env("RUSTC", &tc.rustc);
    let rustdoc = bin.join(format!("rustdoc{}", std::env::consts::EXE_SUFFIX));
    let rustdoc_exists = rustdoc.is_file();
    cmd.env_remove("__FORGE_RUSTDOC").env_remove("__FORGE_RUSTDOC_BACKEND_FLAG");
    if rustdoc_exists { cmd.env("RUSTDOC", &rustdoc); }
    let current_exe = std::env::current_exe();
    if tc.name().is_some() && let Some(name) = bin.parent().and_then(|t| t.file_name()) {
        cmd.env("RUSTUP_TOOLCHAIN", name);
    }
    if parsed.offline || offline_mode() { cmd.env("__FORGE_OFFLINE", "1"); } else { cmd.env_remove("__FORGE_OFFLINE"); }
    if offline_mode() && std::env::var_os("CARGO_NET_OFFLINE").is_none() {
        cmd.env("CARGO_NET_OFFLINE", "true");
    }
    let path = std::env::var_os("PATH").unwrap_or_default();
    let path = std::env::join_paths(std::iter::once(bin.to_path_buf()).chain(std::env::split_paths(&path))).unwrap_or(path);
    #[cfg(windows)]
    let native_cache_root: Option<PathBuf> = { cmd.env("PATH", path); None };
    #[cfg(unix)]
    let native_cache_root = crate::native_cache::configure(&mut cmd, path, parsed.no_store);
    if let Some(lib) = bin.parent().map(|t| t.join("lib")) {
        let old = std::env::var("DYLD_FALLBACK_LIBRARY_PATH").ok().filter(|v| !v.is_empty())
            .unwrap_or_else(|| format!("{}/lib:/usr/local/lib:/usr/lib", home().display()));
        cmd.env("DYLD_FALLBACK_LIBRARY_PATH", format!("{}:{old}", lib.display()));
    }

    // `install <crate>` builds in Cargo's unmarked temp dir; give it a private target dir so the store can find it.
    let elsewhere = parsed.subcommand.as_deref() == Some("install") && parsed.project.is_none();
    let mut temp_target: Option<crate::private_tmp::PrivateDir> = None;
    let has_target_dir = || ["CARGO_TARGET_DIR", "CARGO_BUILD_TARGET_DIR", "CARGO_BUILD_BUILD_DIR"].iter().any(|v| std::env::var_os(v).is_some())
        || parsed.cargo.iter().any(|a| a.starts_with("--target-dir") || a == "--list")
        || config_or_overrides_set_target_or_build_dir(parsed, &cwd);
    if elsewhere && !has_target_dir() {
        match crate::private_tmp::PrivateDir::new("install") {
            Ok(dir) => { cmd.env("CARGO_TARGET_DIR", dir.path()); temp_target = Some(dir); }
            Err(e) => emit_note(&mut replay_notes, parsed.quiet, &format!("no private temporary target directory ({e}); cargo picks its own")),
        }
    }

    let rustc_id = compute_rustc_id(&tc);
    cmd.env("__FORGE_RUSTC_ID", &rustc_id);
    if !tc.is_direct_rustc() {
        let mut vh = Hasher::derive_key("forge store v3 rustc version");
        vh.field(&tc.version);
        cmd.env("__FORGE_RUSTC_UNDIRECT_DIR", &cwd).env("__FORGE_RUSTC_VERSION_HASH", vh.hex());
    } else {
        cmd.env_remove("__FORGE_RUSTC_UNDIRECT_DIR").env_remove("__FORGE_RUSTC_VERSION_HASH");
    }
    if tc.nightly() { cmd.env("__FORGE_RUSTC_NIGHTLY", "1"); } else { cmd.env_remove("__FORGE_RUSTC_NIGHTLY"); }
    cmd.env("__FORGE_HOST", tc.host())
        .env("__FORGE_RUSTC_COMMIT", tc.version.lines().find_map(|l| l.strip_prefix("commit-hash: ")).unwrap_or(""));
    if !tc.sysroot().as_os_str().is_empty() { cmd.env("__FORGE_SYSROOT", tc.sysroot()); } else { cmd.env_remove("__FORGE_SYSROOT"); }

    let env_linker = std::env::var("FORGE_LINKER").ok();
    let no_lld = std::env::var_os("FORGE_NO_LLD").is_some_and(|v| !v.is_empty() && v != "0");
    cmd.env_remove("FORGE_NO_LLD").env_remove("__FORGE_NO_LLD").env_remove("FORGE_LINKER").env_remove("__FORGE_LINKER");
    let forge_home = store::forge_home();
    let path_env = std::env::var_os("PATH");
    let resolved_linker = resolve_build_linker_with(
        tc.host(), &tc.version, (!tc.sysroot().as_os_str().is_empty()).then(|| tc.sysroot()),
        &forge_home, path_env.as_deref(), env_linker.as_deref(), no_lld,
        store::load_trusted_build_linker(&forge_home), turbo_on, true,
    );
    if let Some(ref warn) = resolved_linker.warning { emit_note(&mut replay_notes, parsed.quiet, &format!("warning: {warn}")); }
    if let Some(mode) = resolved_linker.env_no_lld { cmd.env("__FORGE_NO_LLD", mode); }
    if let Some(ref val) = resolved_linker.env_linker { cmd.env("__FORGE_LINKER", val); }

    cmd.env_remove(crate::wrapper::HOST_LINKER_ENV).env_remove(crate::wrapper::INTERNAL_HOST_LINKER_ENV);
    let (keep_host_linker, host_linker_warning) =
        resolve_keep_host_linker(tc.host(), std::env::var(crate::wrapper::HOST_LINKER_ENV).ok().as_deref());
    if let Some(warn) = host_linker_warning { emit_note(&mut replay_notes, parsed.quiet, &format!("warning: {warn}")); }
    if keep_host_linker { cmd.env(crate::wrapper::INTERNAL_HOST_LINKER_ENV, "keep"); }

    let (host_macros, host_macros_asked) = host_macros(parsed, std::env::var("FORGE_HOST_MACROS").ok().as_deref());
    let strict = no_llvm_fallback(parsed);
    let dev_dylib = crate::dev_dylib::parse_toggle(std::env::var(crate::dev_dylib::ENV_FLAG).ok().as_deref());
    cmd.env_remove("__FORGE_CROSS")
        .env_remove("FORGE_HOST_MACROS").env_remove("__FORGE_HOST_MACROS")
        .env_remove("FORGE_NO_LLVM_FALLBACK").env_remove("__FORGE_NO_LLVM_FALLBACK")
        .env_remove(crate::dev_dylib::ENV_FLAG).env_remove(crate::dev_dylib::INTERNAL_ENV_FLAG).env_remove(crate::dev_dylib::INTERNAL_NO_RELOCATE_ENV)
        .env_remove(crate::wrapper::LLVM_CODEGEN_ENV)
        .env_remove(crate::wrapper::PGO_USE_ID_ENV).env_remove(crate::wrapper::PGO_HOST_ENV)
        .env_remove("__FORGE_LLVM_ASKED");
    if dev_dylib { cmd.env(crate::dev_dylib::INTERNAL_ENV_FLAG, "1"); }
    if strict { cmd.env("__FORGE_NO_LLVM_FALLBACK", "1"); }
    if parsed.llvm { cmd.env("__FORGE_LLVM_ASKED", "1"); }

    let (mut host_state, mut chosen_plugin, mut chosen_backend_id) = (None, None, None);
    let (mut broken, mut stable_bootstrap) = (false, false);
    let mut refresh_after_build = Vec::new();
    let mut backend_targets = None;
    let mut cached_ws_root: Option<Option<PathBuf>> = None;
    let mut cached_build_dir: Option<Result<PathBuf, BuildDirUnresolved>> = None;
    let mut profile_rustflags: Option<Vec<String>> = None;
    trace.enter(FrontSpan::ChooseBackend);
    let backend_choice = choose_backend(parsed, kind, &tc);
    trace.enter(FrontSpan::ManifestAndProfile);
    match backend_choice {
        Ok((plugin, targets)) => {
            backend_targets = Some(targets.clone());
            let pgo = match Pgo::new(std::env::var_os(crate::wrapper::PGO_GEN_ENV).as_deref(), std::env::var_os(crate::wrapper::PGO_USE_ENV).as_deref()) {
                Ok(pgo) => pgo,
                Err(why) => return refuse(vec![format!("forge: error: {why}")], link_tools, tc.version),
            };
            let generates_code = kind != Kind::Check;
            if targets.iter().any(|t| t != tc.host()) { cmd.env("__FORGE_CROSS", "1"); }

            let prefix = format!("CARGO_PROFILE_{}", parsed.profile.to_uppercase().replace('-', "_"));
            let project = (!elsewhere).then(|| read_manifest(&project_dir)).flatten();
            let manifest = (!elsewhere).then(|| workspace_manifest(&project_dir, project.as_ref())).flatten();
            let profile = profile_settings(manifest.as_deref(), &parsed.profile);
            profile_rustflags = profile.rustflags.clone();
            let configured = std::env::var(format!("{prefix}_PANIC")).ok();
            let panic_abort = crate::wrapper::is_panic_abort(configured.as_deref().or(profile.panic).unwrap_or("unwind"));
            let wasm_target = targets.iter().any(|t| crate::wrapper::is_wasm32(t));
            let doc_flags = (kind == Kind::Tests).then(|| {
                let var = |name: &str| std::env::var(name).ok().filter(|v| !v.is_empty());
                let in_config = cargo_config_mentions_from(&cwd, &["rustdocflags"]);
                doctest_flags(var("CARGO_ENCODED_RUSTDOCFLAGS").as_deref(), var("RUSTDOCFLAGS").as_deref(), in_config, &plugin.to_string_lossy())
            });
            let rustdoc_wrapper = rustdoc_exists.then(|| current_exe.as_ref().ok().cloned()).flatten();

            let mut llvm_units = Vec::new();
            let wasm_unwind = wasm_target && wasm_panic_unwind(&cwd, &parsed.config_args.overrides, &targets);
            let wasm_eh = wasm_unwind && wasm_exception_handling_possible(&cwd, &parsed.cargo);
            if generates_code && wasm_unwind && !wasm_eh {
                llvm_units.push("wasm32 units with -Cpanic=unwind without -Ctarget-feature=+exception-handling use LLVM");
            }
            if runs_doctests(parsed) {
                let forge_plugin = plugin.to_string_lossy();
                match &doc_flags {
                    Some(None) => llvm_units.push("rustdocflags are set in a cargo config: doc tests are compiled with LLVM"),
                    Some(Some((_, true))) if wasm_target && rustdoc_wrapper.is_none() => {
                        llvm_units.push("cannot wrap rustdoc: doc tests are compiled with LLVM");
                    }
                    Some(Some((flags, false))) if strict && doctest_backend(flags) != Some(forge_plugin.as_ref()) => {
                        llvm_units.push("rustdocflags select another codegen backend (-Zcodegen-backend): doc tests are compiled with it");
                    }
                    _ => {}
                }
            }
            if strict && !llvm_units.is_empty() {
                return refuse(llvm_units.into_iter().map(refused_error).collect(), link_tools, tc.version);
            }
            for why in llvm_units { emit_note(&mut replay_notes, parsed.quiet, why); }

            let lto_var = format!("{prefix}_LTO");
            let configured_lto = std::env::var(&lto_var).ok();
            let lto = configured_lto.as_deref().or(profile.lto);
            let user_forge_lto_os = std::env::var_os("FORGE_LTO");
            let user_set_lto = user_forge_lto_os.is_some();
            let lto_plan = plan_forge_lto(profile.release, generates_code, lto, user_forge_lto_os.as_deref().map(|v| v.to_str().unwrap_or("")));
            if lto_plan.warn_lto_off && let Some(warning) = lto_off_warning(&parsed.profile, lto, user_set_lto) {
                eprintln!("{warning}");
                replay_notes.push(warning);
            }
            match lto_plan.forge_lto {
                Some(Some(val)) => { cmd.env("FORGE_LTO", val); }
                Some(None) => { cmd.env_remove("FORGE_LTO"); }
                None => {}
            }
            cmd.env_remove("__FORGE_EAGER_CRATES");
            let lto_mode = effective_env(&cmd, "FORGE_LTO");
            let has_deferred_target = if targets.is_empty() { is_deferred_target(tc.host()) } else { targets.iter().any(|t| is_deferred_target(t)) };
            let user_lazy = std::env::var_os("FORGE_LAZY_LIBS");
            let auto_lto = lto_mode.as_deref() == Some(OsStr::new("auto"));
            let profile_lto = !user_set_lto && lto_mode.as_deref() == Some(OsStr::new("1"));
            if has_deferred_target && user_lazy.as_deref() != Some(OsStr::new("0")) && (auto_lto || profile_lto) {
                if profile.eager_all || (!install_bins && publishes_rlib(parsed, &tc, &project_dir, project.as_ref())) {
                    cmd.env("FORGE_LAZY_LIBS", "0");
                } else {
                    if profile_lto && user_lazy.is_none() { cmd.env("FORGE_LAZY_LIBS", "1"); }
                    if !profile.eager_crates.is_empty() { cmd.env("__FORGE_EAGER_CRATES", profile.eager_crates.join(",")); }
                }
            }
            if !panic_abort || kind == Kind::Tests || parsed.unwind { cmd.env("__FORGE_UNWIND", "1"); } else { cmd.env_remove("__FORGE_UNWIND"); }

            let backend_id = format!("forge:{}", backend_digest(&plugin).unwrap_or_default());
            chosen_plugin = Some(plugin.clone());
            chosen_backend_id = Some(backend_id.clone());
            cmd.env("__FORGE_BACKEND", &plugin).env("__FORGE_BACKEND_ID", &backend_id);
            if !tc.nightly() { cmd.env("__FORGE_RUSTC_BOOTSTRAP", "1"); stable_bootstrap = true; }
            else { cmd.env_remove("__FORGE_RUSTC_BOOTSTRAP"); }
            if host_macros && HOST_MACRO_HOST {
                let state = (store_root.clone(), rustc_id.clone(), backend_id);
                cmd.env("__FORGE_HOST_MACROS", crate::wrapper::host_generation(&state.0, &state.1, &state.2));
                host_state = Some(state);
            } else if host_macros && host_macros_asked {
                emit_note(&mut replay_notes, parsed.quiet, "--host-macros needs a macOS or Linux (glibc) Arm64/x64 host: proc-macros and host libraries are compiled with LLVM");
            }
            if generates_code && (!elsewhere || temp_target.is_none()) {
                trace.enter(FrontSpan::FpInvalidate);
                let ws_hint = cached_ws_root.get_or_insert_with(|| workspace_root(&project_dir)).clone();
                let resolved = cached_build_dir.get_or_insert_with(|| resolve_build_dir_exact(parsed, &cwd, &project_dir, ws_hint.as_deref(), Some(&tc)));
                refresh_after_build = invalidate_plain_cargo_fingerprints(parsed, &cwd, &project_dir, &tc, &targets, Some(resolved));
                trace.enter(FrontSpan::ManifestAndProfile);
            }
            if let Some(doc_flags) = doc_flags {
                let doctests = runs_doctests(parsed);
                match doc_flags {
                    Some((flags, added_backend)) => {
                        let mut forward_flags = true;
                        if added_backend && rustdoc_exists {
                            cmd.env("__FORGE_RUSTDOC_BACKEND_FLAG", format!("-Zcodegen-backend={}", plugin.display()));
                        }
                        if added_backend && wasm_target {
                            if doctests { keep_native_code(&mut cmd); }
                            match &rustdoc_wrapper {
                                Some(exe) => { cmd.env("RUSTDOC", exe).env("__FORGE_RUSTDOC", &rustdoc); }
                                None => forward_flags = false,
                            }
                        }
                        if doctests && doctest_backend(&flags) != Some(plugin.to_string_lossy().as_ref()) {
                            keep_native_code(&mut cmd);
                        }
                        if forward_flags { cmd.env("CARGO_ENCODED_RUSTDOCFLAGS", flags); }
                    }
                    None if doctests => keep_native_code(&mut cmd),
                    None => {}
                }
            }
            if generates_code && !install_bins && std::env::var("FORGE_BUILD_STD").is_ok_and(|v| !v.is_empty() && v != "0") {
                match build_std_args(parsed, &tc, &targets, wasm_eh) {
                    Ok(args) => cargo_args = args,
                    Err(why) => emit_note(&mut replay_notes, parsed.quiet, &format!("FORGE_BUILD_STD: {why}: linking the toolchain's std")),
                }
            }
            lto_plan.apply_cargo_lto(&mut cmd, &mut cargo_args, parsed, &lto_var);
            if lto_plan.force_cargo_lto_false && kind == Kind::Tests {
                cmd.env("CARGO_PROFILE_TEST_LTO", "false").env("CARGO_PROFILE_BENCH_LTO", "false");
            }
            let opt_level = std::env::var(format!("{prefix}_OPT_LEVEL")).ok();
            let optimized = opt_level.map(|v| v != "0").or(profile.optimized).unwrap_or(profile.release);
            let has_target = !targets.is_empty() || cargo_args.iter().any(|a| a.starts_with("--target="));
            pgo.set_env(&mut cmd, parsed.subcommand.as_deref(), has_target, optimized);
        }
        Err(llvm) => {
            if strict && let Some(error) = whole_build_refusal(&llvm) {
                return refuse(vec![error], link_tools, tc.version);
            }
            match &llvm {
                Llvm::NoCode => {}
                Llvm::Expected(why) => emit_note(&mut replay_notes, parsed.quiet, &format!("compiling with LLVM: {why}")),
                Llvm::Broken(why) => {
                    let msg = broken_warning(why);
                    eprintln!("{msg}");
                    replay_notes.push(msg);
                    broken = true;
                }
            }
            cmd.env_remove("__FORGE_BACKEND").env_remove("__FORGE_BACKEND_ID").env_remove("__FORGE_RUSTC_BOOTSTRAP");
            if std::env::var("FORGE_LTO").as_deref() == Ok("local") { cmd.env_remove("FORGE_LTO"); }
        }
    }

    trace.enter(FrontSpan::ColdAndFrontend);
    let inject_json = noop_state.is_some()
        && !install_bins
        && !cargo_args.iter().any(|a| a == "--message-format" || a.starts_with("--message-format="));
    if inject_json {
        let at = (parsed.subcommand_at + 1).min(cargo_args.len());
        cargo_args.insert(at, "--message-format=json-render-diagnostics".to_string());
        let term_allows_color = match std::env::var_os("TERM") {
            Some(t) if t == "dumb" => false,
            #[cfg(unix)]
            None => false,
            _ => true,
        };
        if std::io::IsTerminal::is_terminal(&io::stderr())
            && noop_state.as_ref().is_some_and(|ns| ns.inv.color.is_none())
            && std::env::var_os("CARGO_TERM_COLOR").is_none()
            && std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty())
            && std::env::var_os("CLICOLOR").is_none_or(|v| v != "0")
            && term_allows_color
        {
            let texts = get_config_texts(&mut cached_config_texts, &cwd);
            if !parsed.config_args.overrides.iter().any(|o| o.contains("color")) && !texts.iter().any(|(_, t)| t.contains("color")) {
                cmd.env("CARGO_TERM_COLOR", "always");
            }
        }
    }
    if jobs.forward {
        let at = parsed.subcommand_at + 1;
        cargo_args.splice(at..at, ["-j".to_string(), jobs.count.to_string()]);
    }
    cmd.args(&cargo_args);
    cmd.env_remove("__FORGE_WORKSPACE_ROOT")
        .env_remove("__FORGE_COLD_TARGET")
        .env_remove("__FORGE_FRESH_PROFILE")
        .env_remove("__FORGE_RELOCATE")
        .env_remove("__FORGE_ALLOW_UNSTABLE_REMAP");
    let mut resolve_ws_root = || cached_ws_root.get_or_insert_with(|| workspace_root(&project_dir)).clone();
    if cfg!(unix) && crate::store::link_mode() == crate::store::LinkMode::Hardlink {
        let resolved = if !parsed.no_store && !elsewhere {
            let ws_hint = resolve_ws_root();
            Some(&*cached_build_dir.get_or_insert_with(|| resolve_build_dir_exact(parsed, &cwd, &project_dir, ws_hint.as_deref(), Some(&tc))))
        } else {
            None
        };
        if fresh_profile_target(parsed, &cwd, &project_dir, &tc, elsewhere, temp_target.is_some(), backend_targets.as_deref(), resolved) {
            cmd.env("__FORGE_FRESH_PROFILE", "1");
        }
    }
    let relocate = !elsewhere && std::env::var("FORGE_RELOCATE_WORKSPACE").map_or(true, |v| v != "0");
    if relocate { cmd.env("__FORGE_RELOCATE", "1"); }
    let mut seeded_markers = Vec::new();
    if relocate && !parsed.no_store && let Some(root) = resolve_ws_root() {
        let builds = matches!(parsed.subcommand.as_deref(), Some("build" | "b" | "run" | "r" | "test" | "t"));
        let chosen = ["CARGO_INCREMENTAL", "CARGO_BUILD_INCREMENTAL"].iter().any(|v| std::env::var_os(v).is_some());
        if builds && !chosen {
            let resolved = cached_build_dir.get_or_insert_with(|| resolve_build_dir_exact(parsed, &cwd, &project_dir, Some(&root), Some(&tc)));
            match target_profile_dirs_with(parsed, &cwd, &project_dir, Some(&root), Some(&tc), backend_targets.as_deref(), Some(resolved)) {
                Ok(dirs) if dirs_are_cold(&dirs) => {
                    cmd.env("__FORGE_COLD_TARGET", "1");
                    seeded_markers = dirs.into_iter().map(|d| d.join(SEEDED_MARKER)).filter(|m| m.is_file()).collect();
                }
                Err(BuildDirUnresolved(why)) if !why.is_empty() => emit_note(&mut replay_notes, parsed.quiet, &format!("incremental packs off: {why}")),
                _ => {}
            }
        }
        if !crate::wrapper::rustc_bootstrap_disabled() { cmd.env("__FORGE_ALLOW_UNSTABLE_REMAP", "1"); }
        cmd.env("__FORGE_WORKSPACE_ROOT", root);
    } else if dev_dylib && let Some(root) = resolve_ws_root() {
        cmd.env("__FORGE_WORKSPACE_ROOT", root);
        if !relocate { cmd.env(crate::dev_dylib::INTERNAL_NO_RELOCATE_ENV, "1"); }
    }

    let asked = std::env::var("FORGE_THREADS").is_ok_and(|v| !v.is_empty());
    let threads = frontend_threads(budget.threads, asked, broken);
    let llvm_threads = frontend_threads(budget.llvm_threads, asked, broken);
    let (threads, llvm_threads) = match frontend_threads_scope(tc.nightly(), stable_bootstrap, crate::wrapper::rustc_bootstrap_disabled()) {
        ThreadsScope::Every => (threads, llvm_threads),
        ThreadsScope::Forge => (threads.filter(|&n| n == 1 || stable_parallel_frontend(&tc.rustc, &tc.version, &cwd)), None),
        ThreadsScope::None => (None, None),
    };
    for (name, val) in [("__FORGE_THREADS", threads), ("__FORGE_LLVM_THREADS", llvm_threads)] {
        match val {
            Some(n) => cmd.env(name, n.to_string()),
            None => cmd.env_remove(name),
        };
    }
    if asked || broken {
        cmd.env_remove("__FORGE_ADAPTIVE_THREADS");
    } else {
        let effective_cores = Host.cores().min(jobs.count);
        let packages = if effective_cores <= power::LOW_CORE_LIMIT {
            resolve_ws_root().map_or(0, |root| power::lockfile_packages(&root.join("Cargo.lock")))
        } else {
            0
        };
        let apple_release = tc.host() == "aarch64-apple-darwin" && parsed.profile == "release";
        cmd.env("__FORGE_ADAPTIVE_THREADS", power::adaptive_threads_env(effective_cores, packages, apple_release));
    }

    trace.enter(FrontSpan::SchedulerStart);
    let scheduled = if std::env::var("FORGE_SCHEDULER").is_ok_and(|v| v == "0") {
        None
    } else {
        scheduler::Build::start(&store::forge_home().join("scheduler"), budget.jobs.max(jobs.count), jobs.count)
            .map(|b| b.with_jobserver(power::inherited_jobserver(|n| std::env::var(n).ok().filter(|v| !v.is_empty()))))
            .ok()
    };
    match &scheduled {
        Some(build) => build.configure(&mut cmd),
        None => scheduler::disable(&mut cmd),
    }
    let clamp = budget.background && power::can_clamp();
    let runs_programs = matches!(parsed.subcommand.as_deref(), Some("run" | "r" | "test" | "t" | "bench"));
    cmd.env_remove("__FORGE_CLAMP");
    if clamp && runs_programs { cmd.env("__FORGE_CLAMP", "1"); }
    if std::env::var_os("FORGE_VERBOSE").is_some() {
        let explicit_rustflags = if asked {
            None
        } else {
            let texts = get_config_texts(&mut cached_config_texts, &cwd);
            if profile_rustflags.is_none()
                && !elsewhere
                && (parsed.config_args.unstable.iter().any(|z| z == "profile-rustflags")
                    || texts.iter().any(|(_, t)| t.contains("profile-rustflags")))
            {
                let project = read_manifest(&project_dir);
                let manifest = workspace_manifest(&project_dir, project.as_ref());
                profile_rustflags = profile_settings(manifest.as_deref(), &parsed.profile).rustflags;
            }
            let targets = backend_targets.as_deref().unwrap_or(&parsed.targets);
            explicit_rustflags_frontend_threads_with(
                &cwd, parsed.subcommand.as_deref(), &parsed.cargo, &parsed.config_args.overrides,
                texts, &parsed.profile, profile_rustflags.as_deref(), targets, tc.host(), |n| std::env::var(n).ok(),
            )
        };
        let label = verbose_frontend_threads_label(threads, explicit_rustflags);
        emit_note(&mut replay_notes, parsed.quiet, &format!("{} jobs, {} front-end thread(s){}", jobs.count, label, if clamp { ", utility QoS" } else { "" }));
    }

    let note_dir = if parsed.project.is_some() { fs::canonicalize(&project_dir).unwrap_or_else(|_| project_dir.clone()) } else { project_dir.clone() };
    let eager_note = eager_note_path(&cmd, &store_root, &note_dir);
    if eager_note.as_ref().is_some_and(|p| p.exists()) && std::env::var_os("FORGE_LAZY_LIBS").is_none() {
        cmd.env("FORGE_LAZY_LIBS", "0");
    }
    set_config_ids(&mut cmd);
    match &current_exe {
        Ok(exe) => {
            if !parsed.quiet && let Some(other) = configured_rustc_wrapper(parsed, &tc) {
                emit_note(&mut replay_notes, parsed.quiet, &wrapper_override_note(&other, parsed.no_store, &store_root, native_cache_root.as_deref()));
            }
            if kind == Kind::Tests && rustdoc_exists { cmd.env("RUSTDOC", exe).env("__FORGE_RUSTDOC", &rustdoc); }
            cmd.env("RUSTC_WRAPPER", exe).env("__FORGE_WRAPPER", "1").env("__FORGE_STORE", &store_root);
            match session { Some(p) => cmd.env("__FORGE_SESSION", p), None => cmd.env_remove("__FORGE_SESSION") };
            if parsed.no_store { cmd.env("__FORGE_NO_STORE", "1"); }
            cmd.env_remove("FORGE_EXPLAIN_MISSES");
            if explain_misses(parsed) {
                cmd.env("__FORGE_EXPLAIN", "1").env("__FORGE_EXPLAIN_RUSTC_VERSION", &hash::hex_of(tc.version.as_bytes())[..16]);
            } else {
                cmd.env_remove("__FORGE_EXPLAIN").env_remove("__FORGE_EXPLAIN_RUSTC_VERSION");
            }
        }
        Err(e) => emit_note(&mut replay_notes, parsed.quiet, &format!("cannot find my own path ({e}): building without the store or the Forge backend")),
    }

    let mut stdout = String::new();
    let mut json_capture = crate::noop_seal::CargoJsonCapture::default();
    let mut captured_stderr = Vec::new();
    let mut stderr_truncated = false;
    let mut spawn = |cmd: &mut Command| -> std::io::Result<std::process::ExitStatus> {
        let mut clamped = None;
        let cmd = if clamp && !runs_programs { clamped.insert(power::clamped(cmd)) } else { cmd };
        if install_bins || inject_json { cmd.stdout(Stdio::piped()); }
        if inject_json { cmd.stderr(Stdio::piped()); }
        let mut cargo = scheduler::Build::spawn(scheduled.as_ref(), cmd)?;
        // Ignore SIGPIPE while teeing under `inject_json` so a closed downstream pipe returns EPIPE instead of killing `forge`.
        #[cfg(unix)]
        struct IgnoreSigpipeGuard(Option<libc::sighandler_t>);
        #[cfg(unix)]
        impl Drop for IgnoreSigpipeGuard {
            fn drop(&mut self) {
                if let Some(prev) = self.0 {
                    // SAFETY: restoring previous SIGPIPE disposition after tee thread has joined.
                    unsafe { libc::signal(libc::SIGPIPE, prev); }
                }
            }
        }
        #[cfg(unix)]
        let _sigpipe_guard = IgnoreSigpipeGuard(if inject_json {
            // SAFETY: setting SIGPIPE to SIG_IGN before spawning the scoped tee thread.
            Some(unsafe { libc::signal(libc::SIGPIPE, libc::SIG_IGN) })
        } else {
            None
        });
        stdout.clear();
        json_capture = crate::noop_seal::CargoJsonCapture::default();
        captured_stderr.clear();
        stderr_truncated = false;
        let child_out = cargo.child.stdout.take();
        let child_err = cargo.child.stderr.take();
        let (read_out, read_err) = std::thread::scope(|s| {
            let err_handle = child_err.map(|err| {
                let (cap, trunc) = (&mut captured_stderr, &mut stderr_truncated);
                s.spawn(move || crate::noop_seal::tee_stderr(err, cap, trunc))
            });
            let read_out = child_out.map(|mut out| if inject_json { json_capture.read_stream(out) } else { out.read_to_string(&mut stdout).map(|_| ()) });
            let read_err = err_handle.map(|h| h.join().unwrap_or_else(|_| Err(io::Error::other("stderr tee thread panicked"))));
            (read_out, read_err)
        });
        let status = cargo.child.wait()?;
        read_out.transpose()?;
        read_err.transpose()?;
        Ok(status)
    };

    trace.enter(FrontSpan::CargoWait);
    let time_copy = time_lines.map(|lines| lines.copy_to_stderr(time_env_enabled));
    let mut run_started = SystemTime::now();
    let mut status = spawn(&mut cmd);
    trace.enter(FrontSpan::PostCargo);
    let (mut fallbacks, mut warned, mut log, mut eager) = (0, Vec::<String>::new(), read_log(), false);
    for _ in 0..100 {
        let new: Vec<&str> = log.lines().filter(|l| l.starts_with("fallback\t")).skip(fallbacks).collect();
        let persist_eager = log.lines().any(|l| l.starts_with("eager\t"));
        let wants_eager = !eager && (persist_eager || log.lines().any(|l| l.starts_with("repair\t")));
        if (new.is_empty() && !wants_eager) || status.as_ref().is_ok_and(|s| s.success()) { break; }
        if wants_eager {
            eager = true;
            cmd.env("FORGE_LAZY_LIBS", "0");
            if persist_eager && let Some(p) = &eager_note {
                let _ = p.parent().map(fs::create_dir_all);
                let _ = fs::write(p, b"");
            }
            set_config_ids(&mut cmd);
        }
        for line in &new {
            let f: Vec<&str> = line.split('\t').collect();
            eprintln!("{}", fallback_warning(f[1], f.get(4).unwrap_or(&""), false));
            warned.push(f[1].to_string());
        }
        fallbacks += new.len();
        if let Some((store, rustc_id, backend_id)) = &host_state {
            cmd.env("__FORGE_HOST_MACROS", crate::wrapper::host_generation(store, rustc_id, backend_id));
            set_config_ids(&mut cmd);
        }
        trace.enter(FrontSpan::CargoWait);
        run_started = SystemTime::now();
        status = spawn(&mut cmd);
        trace.enter(FrontSpan::PostCargo);
        log = read_log();
    }
    if let Some(copy) = time_copy { copy.finish(); }
    let ok = status.as_ref().is_ok_and(std::process::ExitStatus::success);
    if ok {
        for marker in seeded_markers { let _ = fs::remove_file(marker); }
    }
    for warning in retry_warnings(&log, &mut warned) { eprintln!("{warning}"); }

    let mut earlier_llvm: Vec<(String, String)> = log
        .lines()
        .filter(|l| l.starts_with("llvm\t"))
        .filter_map(|line| {
            let f: Vec<&str> = line.split('\t').collect();
            (f.len() >= 2).then(|| (f[1].to_string(), f.get(4).copied().unwrap_or("").to_string()))
        })
        .collect();
    if !strict && let Some((store_root, _, _)) = &host_state && let Some(prof) = profile_dir_name(&parsed.profile) {
        let ws_hint = cached_ws_root.get_or_insert_with(|| workspace_root(&project_dir)).clone();
        let build_dir = cached_build_dir.get_or_insert_with(|| resolve_build_dir_exact(parsed, &cwd, &project_dir, ws_hint.as_deref(), Some(&tc)));
        if let Ok(dir) = build_dir {
            earlier_llvm.extend(crate::wrapper::persisted_host_llvm_fallbacks(&dir.join(prof), store_root));
        }
    }
    let mut host_lib_earlier = Vec::new();
    let report_earlier = |warned: &mut Vec<String>, replay_notes: &mut Vec<String>, krate: String, reason: &str| {
        if !warned.iter().any(|w| w == &krate) {
            let msg = fallback_warning(&krate, reason, true);
            eprintln!("{msg}");
            replay_notes.push(msg);
            warned.push(krate);
        }
    };
    for (krate, reason) in earlier_llvm {
        if reason.starts_with(crate::wrapper::HOST_LIB_REASON) { host_lib_earlier.push((krate, reason)); }
        else { report_earlier(&mut warned, &mut replay_notes, krate, &reason); }
    }
    for (krate, reason) in host_lib_earlier {
        let owner = reason.strip_prefix(crate::wrapper::HOST_LIB_REASON).and_then(|r| r.strip_prefix('`')).and_then(|r| r.strip_suffix('`'));
        if !owner.is_some_and(|mac| warned.iter().any(|w| w == mac)) {
            report_earlier(&mut warned, &mut replay_notes, krate, &reason);
        }
    }

    let mut errors = Vec::new();
    for line in log.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let why = match f[0] {
            "refused" => {
                let reason = f.get(4).unwrap_or(&"");
                match reason.strip_prefix(crate::wrapper::HOST_REASON) {
                    Some(what) => format!("the proc-macro `{}`, compiled by the Forge backend, {what}: LLVM would compile it and the host libraries it links", f[1]),
                    None => format!("{}: LLVM would compile it", backend_failure(f[1], reason)),
                }
            }
            crate::wrapper::REFUSED_UNIT => format!("`{}` {}", f[1], f.get(4).unwrap_or(&"")),
            _ => continue,
        };
        let error = refused_error(&why);
        if !errors.contains(&error) { eprintln!("{error}"); errors.push(error); }
    }
    let mut crashed = Vec::new();
    for line in log.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let then = match f[0] {
            crate::wrapper::RESTORED_CRASH => "the next build compiles it without that session",
            crate::wrapper::RESTORED_KEPT => "that session could not be removed from this target directory, and the next build may crash on it again: check the directory's permissions",
            crate::wrapper::RESTORED_RETRY => "rustc was run again without that session",
            _ => continue,
        };
        if f.len() > 4 && !crashed.contains(&f[1]) && let Some(what) = restored_crash(f[1], f[4]) {
            eprintln!("forge: note: {what}: {then}");
            crashed.push(f[1]);
        }
    }
    if host_state.is_some() {
        let mut noted = Vec::new();
        for line in log.lines().filter(|l| l.starts_with("host")) {
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() != 5 || noted.iter().any(|n| n == line) { continue; }
            match f[0] {
                "hostretry" => eprintln!("forge: note: rustc {} while compiling `{}`, and compiled it when run again: nothing is blamed", f[4], f[1]),
                "hostclear" => eprintln!("forge: note: `{}` fails the same way with proc-macros compiled by LLVM: the Forge backend was not to blame, and the fallback is not remembered", f[1]),
                "hostnote" if !ok => eprintln!("forge: note: a proc-macro panicked while compiling `{}`; the Forge backend compiled the proc-macros it can load ({}). If the panic is not the macro's own, build with --no-host-macros to compare.", f[1], f[4]),
                _ => continue,
            }
            noted.push(line.to_string());
        }
    }
    if ok {
        for (profile_dir, outcome) in refresh_after_build {
            if outcome == ScanOutcome::CleanWritten && session.is_some() && log.is_empty() { continue; }
            refresh_plain_cargo_scan_cache(&profile_dir);
        }
    }

    let show_summary = show_build_summary(parsed);
    if std::env::var_os("FORGE_VERBOSE").is_some() {
        let impure_prefix = format!("{}\t", crate::wrapper::IMPURE_EVENT);
        for line in log.lines() {
            let line = if line.starts_with("explain\t") || line.starts_with(&impure_prefix) { crate::explain::readable(line) } else { line.to_owned() };
            eprintln!("forge:   {}", line.replace('\t', " "));
        }
    }
    if show_summary && let Some(s) = summarize(&log) { eprintln!("{s}"); }
    if explain_misses(parsed) && let Some(why) = crate::explain::summary(&log) { eprintln!("{why}"); }
    if (std::env::var_os("FORGE_VERBOSE").is_some() || parsed.timings_log.is_some()) && let Some(packs) = crate::explain::pack_summary(&log) {
        eprintln!("{packs}");
    }
    if show_summary {
        if let Some(note) = exdev_note(&log) { eprintln!("{note}"); }
        if let Some(note) = s3_note(&log) { eprintln!("{note}"); }
        for note in memory_notes(&log) { eprintln!("{note}"); }
    }
    if let Some(ref ns) = noop_state && inject_json {
        let ws_hint = cached_ws_root.get_or_insert_with(|| workspace_root(&project_dir)).clone();
        let build_dir_res = cached_build_dir.get_or_insert_with(|| resolve_build_dir_exact(parsed, &cwd, &project_dir, ws_hint.as_deref(), Some(&tc)));
        let project_doc = read_manifest(&project_dir);
        let ws_doc = workspace_manifest(&project_dir, project_doc.as_ref());
        let seal_ctx = crate::noop_seal::SealContext {
            state: ns,
            run_started,
            cargo_success: ok,
            capture: &json_capture,
            captured_stderr: &captured_stderr,
            stderr_truncated,
            session_log: &log,
            cwd: &cwd,
            project_dir: &project_dir,
            ws_root: ws_hint.as_deref(),
            build_dir: build_dir_res.as_ref().ok().map(PathBuf::as_path),
            profile_name: &parsed.profile,
            profile_dir_name: profile_dir_name(&parsed.profile).unwrap_or(parsed.profile.as_str()),
            profile_desc: crate::noop_seal::resolve_profile_description(ws_doc.as_deref(), &parsed.profile, &parsed.config_args.overrides),
            targets: backend_targets.as_deref().unwrap_or(&parsed.targets),
            config_overrides: &parsed.config_args.overrides,
            rustc_path: &tc.rustc,
            cargo_path: tc.cargo(),
            rustdoc_path: &rustdoc,
            sysroot: tc.sysroot(),
            host_target: tc.host(),
            plugin_path: chosen_plugin.as_deref(),
            store_root: &store_root,
            rustc_id: &rustc_id,
            backend_id: chosen_backend_id.as_deref(),
            eager_note: eager_note.as_deref(),
            linker_env: resolved_linker.env_linker.as_deref(),
            replay_notes,
        };
        crate::noop_seal::finalize_after_cargo(&seal_ctx);
    }
    if !parsed.no_store && compiled_anything(&log) { collect_after_build(&store_root); }
    if let Some(path) = session {
        let _ = fs::remove_file(path);
        let _ = fs::remove_file(crate::s3::breaker_file(path));
        let _ = fs::remove_dir_all(crate::wrapper::memo_dir(path));
    }
    link_tools.remove();
    drop(scheduled);
    drop(temp_target);
    trace.finish();
    CargoRun { code: finish(status), stdout, rustc_version: tc.version }
}

fn finish(status: std::io::Result<std::process::ExitStatus>) -> i32 {
    match status {
        #[cfg(unix)]
        Ok(s) => s.code().unwrap_or_else(|| 128 + std::os::unix::process::ExitStatusExt::signal(&s).unwrap_or(1)),
        #[cfg(not(unix))]
        Ok(s) => s.code().unwrap_or(1),
        Err(e) => { eprintln!("forge: cannot run cargo: {e}"); 127 }
    }
}

/// `N[h|d|w]` (hours, days, weeks; bare number = days, fractions allowed).
fn parse_age(s: &str) -> Option<Duration> {
    let s = s.trim();
    let (num, secs) = match s.chars().last()? {
        'h' => (&s[..s.len() - 1], 3600.0),
        'd' => (&s[..s.len() - 1], 86400.0),
        'w' => (&s[..s.len() - 1], 7.0 * 86400.0),
        _ => (s, 86400.0),
    };
    let n: f64 = num.parse().ok()?;
    (!n.is_sign_negative()).then(|| Duration::try_from_secs_f64(n * secs).ok()).flatten()
}

fn store_config_usage(to_stderr: bool) {
    let text = "usage:\n  \
        forge store config                                show active store and config file\n  \
        forge store config set <PATH>                     set global store path\n  \
        forge store config set --project [DIR] <PATH>     set store path for a project directory (default: .)\n  \
        forge store config unset [--project [DIR]]        remove global or per-project store override\n  \
        forge store config set --max-size <N[K|M|G]>      after a build, collect a store above this size\n  \
        \x20                                                 in the background to 90% of it (store.max_size)\n  \
        forge store config unset --max-size               stop collecting the store after builds\n  \
        forge store config set incr-max-size <N[K|M|G]>   set incremental session pack LRU budget\n  \
        \x20                                                 (store.incr_max_size; default: 384 MiB, 0 disables)\n  \
        forge store config get incr-max-size              show active incremental session pack LRU budget\n  \
        forge store config unset incr-max-size            reset incremental pack budget to default (384 MiB)";
    if to_stderr { eprintln!("{text}"); } else { println!("{text}"); }
}

fn is_incr_max_size_key(key: &str) -> bool {
    matches!(key, "incr-max-size" | "--incr-max-size" | "incr_max_size")
}

/// Refuses to rewrite `config.toml` while `[store.s3]` or `[build]` has a parse error.
fn check_s3_preservable(cfg: &store::StoreConfig, cfg_file: &Path) -> Result<(), ()> {
    for (section, err) in [("[store.s3]", &cfg.s3_error), ("[build]", &cfg.build_error)] {
        if let Some(why) = err {
            eprintln!("forge: cannot update {}: invalid {section} ({why}); fix or remove {section} first", cfg_file.display());
            return Err(());
        }
    }
    Ok(())
}

fn load_store_config_for_write(home: &Path, cfg_file: &Path) -> Result<store::StoreConfig, i32> {
    if !home.is_absolute() {
        eprintln!("forge: cannot update {}: FORGE_HOME ({}) must be an absolute path", cfg_file.display(), home.display());
        return Err(1);
    }
    match store::load_trusted_config_strict(home) {
        Ok(Some((_, cfg))) => Ok(cfg),
        Ok(None) => Ok(store::StoreConfig::default()),
        Err(why) => {
            eprintln!("forge: cannot update {}: {why}", cfg_file.display());
            Err(1)
        }
    }
}

fn save_checked_store_config(home: &Path, cfg_file: &Path, cfg: &store::StoreConfig) -> Result<(), i32> {
    if check_s3_preservable(cfg, cfg_file).is_err() { return Err(1); }
    store::save_store_config(home, cfg).map_err(|e| { eprintln!("forge: cannot write {}: {e}", cfg_file.display()); 1 })
}

fn update_max_size(home: &Path, cfg_file: &Path, max_size: Option<u64>) -> i32 {
    let Ok(mut cfg) = load_store_config_for_write(home, cfg_file) else { return 1 };
    if max_size.is_none() && cfg.max_size.is_none() {
        println!("no store max_size configured");
        return 0;
    }
    cfg.max_size = max_size;
    if save_checked_store_config(home, cfg_file, &cfg).is_err() { return 1; }
    match max_size {
        Some(bytes) => println!("store max_size set to {} ({}): builds collect the store in the background above it", store::format_size(bytes), human(bytes)),
        None => println!("removed store max_size"),
    }
    0
}

fn update_incr_max_size(home: &Path, cfg_file: &Path, incr_max_size: Option<u64>) -> i32 {
    let Ok(mut cfg) = load_store_config_for_write(home, cfg_file) else { return 1 };
    if incr_max_size.is_none() && cfg.incr_max_size.is_none() {
        println!("no store incr_max_size configured (default: {})", human(store::DEFAULT_INCR_MAX_BYTES));
        return 0;
    }
    cfg.incr_max_size = incr_max_size;
    if save_checked_store_config(home, cfg_file, &cfg).is_err() { return 1; }
    match incr_max_size {
        Some(0) => println!("store incr_max_size set to 0 (0 B): incremental pack caching disabled"),
        Some(bytes) => println!("store incr_max_size set to {} ({}): incremental packs are LRU-evicted above this budget", store::format_size(bytes), human(bytes)),
        None => println!("removed store incr_max_size (default: {})", human(store::DEFAULT_INCR_MAX_BYTES)),
    }
    if std::env::var_os("FORGE_STORE_INCR_MAX_SIZE").is_some_and(|v| !v.is_empty()) {
        eprintln!("forge: note: FORGE_STORE_INCR_MAX_SIZE is set in the environment and overrides {}", cfg_file.display());
    }
    0
}

fn store_config_cmd(args: &[String]) -> i32 {
    let home = store::forge_home();
    let cwd = std::env::current_dir().unwrap_or_default();
    let cfg_file = store::config_path(&home);
    match args.first().map(String::as_str) {
        None => {
            let env_store = std::env::var_os("FORGE_STORE").filter(|s| !s.is_empty());
            let loaded = store::load_trusted_config_strict(&home);
            if let Err(ref why) = loaded {
                eprintln!("forge: warning: {why}");
            } else if let Ok(Some((_, ref cfg))) = loaded && let Some(ref why) = cfg.s3_error {
                eprintln!("forge: warning: invalid [store.s3] in {}: {why}", cfg_file.display());
            }
            let resolved = if let Some(s) = env_store {
                store::ResolvedStore { path: PathBuf::from(s), source: store::StoreSource::Env }
            } else if let Ok(Some((_, ref cfg))) = loaded {
                store::resolve_from_config(&home, &cwd, cfg)
            } else {
                store::ResolvedStore { path: home.join("store"), source: store::StoreSource::Default }
            };
            println!("store            {}", resolved.path.display());
            println!("source           {}", resolved.source.label());
            match loaded {
                Ok(Some((raw, _))) if raw.trim().is_empty() => println!("config           {} (empty)", cfg_file.display()),
                Ok(Some((raw, _))) => { println!("config           {}", cfg_file.display()); println!("\n{}", raw.trim_end()); }
                Ok(None) => println!("config           {} (not set)", cfg_file.display()),
                Err(_) => println!("config           {} (ignored)", cfg_file.display()),
            }
            0
        }
        Some("-h" | "--help") => { store_config_usage(false); 0 }
        Some("get") => {
            let rest = &args[1..];
            if rest.iter().any(|a| a == "-h" || a == "--help") { store_config_usage(false); return 0; }
            match rest {
                [key] if is_incr_max_size_key(key) => {
                    let (bytes, source) = store::resolve_incr_max_size_with_source(&home);
                    if bytes == 0 { println!("0 (0 B; {}, disabled)", source.label()); }
                    else { println!("{} ({}; {})", store::format_size(bytes), human(bytes), source.label()); }
                    0
                }
                _ => { store_config_usage(true); 2 }
            }
        }
        Some("set") => {
            let rest = &args[1..];
            if rest.iter().any(|a| a == "-h" || a == "--help") { store_config_usage(false); return 0; }
            let incr_max_size = match rest {
                [key, size] if is_incr_max_size_key(key) => Some(size.as_str()),
                [flag] if flag.starts_with("--incr-max-size=") => Some(&flag["--incr-max-size=".len()..]),
                [key, ..] if is_incr_max_size_key(key) => { store_config_usage(true); return 2; }
                _ => None,
            };
            if let Some(size) = incr_max_size {
                let Some(bytes) = parse_size(size) else {
                    eprintln!("forge: invalid size `{size}`: expected N[K|M|G] or 0, such as 384M");
                    return 2;
                };
                return update_incr_max_size(&home, &cfg_file, Some(bytes));
            }
            let max_size = match rest {
                [flag, size] if flag == "--max-size" => Some(size.as_str()),
                [flag] if flag.starts_with("--max-size=") => Some(&flag["--max-size=".len()..]),
                _ => None,
            };
            if let Some(size) = max_size {
                let Some(bytes) = parse_size(size).filter(|&b| b > 0) else {
                    eprintln!("forge: invalid size `{size}`: expected N[K|M|G] above 0, such as 8G");
                    return 2;
                };
                return update_max_size(&home, &cfg_file, Some(bytes));
            }
            let (project_dir, store_arg) = match rest {
                [path] if !path.starts_with('-') => (None, path.as_str()),
                [flag, path] if flag == "--project" && !path.starts_with('-') => (Some("."), path.as_str()),
                [flag, dir, path] if flag == "--project" && !dir.starts_with('-') && !path.starts_with('-') => (Some(dir.as_str()), path.as_str()),
                [flag, path] if flag.starts_with("--project=") && !path.starts_with('-') => (Some(&flag["--project=".len()..]), path.as_str()),
                [path, flag] if !path.starts_with('-') && flag == "--project" => (Some("."), path.as_str()),
                [path, flag] if !path.starts_with('-') && flag.starts_with("--project=") => (Some(&flag["--project=".len()..]), path.as_str()),
                _ => { store_config_usage(true); return 2; }
            };
            if store_arg.trim().is_empty() || project_dir.is_some_and(|d| d.trim().is_empty()) {
                store_config_usage(true);
                return 2;
            }
            let Ok(mut cfg) = load_store_config_for_write(&home, &cfg_file) else { return 1 };
            let resolved_store = store::resolve_cli_path(store_arg, &cwd);
            let Some(store_str) = resolved_store.to_str() else {
                eprintln!("forge: store path is not valid UTF-8: {}", resolved_store.display());
                return 1;
            };
            if check_s3_preservable(&cfg, &cfg_file).is_err() { return 1; }
            if let Some(dir_arg) = project_dir {
                let resolved_dir = store::resolve_cli_path(dir_arg, &cwd);
                let Some(dir_str) = resolved_dir.to_str() else {
                    eprintln!("forge: project path is not valid UTF-8: {}", resolved_dir.display());
                    return 1;
                };
                cfg.projects.retain(|k, _| store::canonicalize_project_key(k, &home) != resolved_dir);
                cfg.projects.insert(dir_str.to_owned(), store_str.to_owned());
                if let Err(e) = store::save_store_config(&home, &cfg) {
                    eprintln!("forge: cannot write {}: {e}", cfg_file.display());
                    return 1;
                }
                println!("store for {} set to {}", resolved_dir.display(), resolved_store.display());
            } else {
                cfg.path = Some(store_str.to_owned());
                if let Err(e) = store::save_store_config(&home, &cfg) {
                    eprintln!("forge: cannot write {}: {e}", cfg_file.display());
                    return 1;
                }
                println!("global store set to {}", resolved_store.display());
            }
            if std::env::var_os("FORGE_STORE").is_some_and(|v| !v.is_empty()) {
                eprintln!("forge: note: FORGE_STORE is set in the environment and overrides {}", cfg_file.display());
            }
            0
        }
        Some("unset") => {
            let rest = &args[1..];
            if rest.iter().any(|a| a == "-h" || a == "--help") { store_config_usage(false); return 0; }
            if let [flag] = rest && flag == "--max-size" { return update_max_size(&home, &cfg_file, None); }
            if let [key] = rest && is_incr_max_size_key(key) { return update_incr_max_size(&home, &cfg_file, None); }
            let project_dir = match rest {
                [] => None,
                [flag] if flag == "--project" => Some("."),
                [flag, dir] if flag == "--project" && !dir.starts_with('-') => Some(dir.as_str()),
                [flag] if flag.starts_with("--project=") => Some(&flag["--project=".len()..]),
                _ => { store_config_usage(true); return 2; }
            };
            if project_dir.is_some_and(|d| d.trim().is_empty()) { store_config_usage(true); return 2; }
            let mut cfg = match store::load_trusted_config_strict(&home) {
                Ok(Some((_, cfg))) => cfg,
                Ok(None) => { println!("no store override configured"); return 0; }
                Err(why) => { eprintln!("forge: cannot update {}: {why}", cfg_file.display()); return 1; }
            };
            if let Some(dir_arg) = project_dir {
                let resolved_dir = store::resolve_cli_path(dir_arg, &cwd);
                let before = cfg.projects.len();
                cfg.projects.retain(|k, _| store::canonicalize_project_key(k, &home) != resolved_dir);
                if cfg.projects.len() == before {
                    println!("no project store override configured for {}", resolved_dir.display());
                    return 0;
                }
                if save_checked_store_config(&home, &cfg_file, &cfg).is_err() { return 1; }
                println!("removed project store override for {}", resolved_dir.display());
            } else {
                if cfg.path.take().is_none() { println!("no global store override configured"); return 0; }
                if save_checked_store_config(&home, &cfg_file, &cfg).is_err() { return 1; }
                println!("removed global store override");
            }
            0
        }
        Some(_) => { store_config_usage(true); 2 }
    }
}

fn store_s3_cmd(args: &[String]) -> i32 {
    match args.first().map(String::as_str) {
        Some("-h" | "--help") => { println!("usage: forge store s3 check"); return 0; }
        Some("check") if args.len() == 1 => {}
        Some("check") if args[1..].iter().any(|a| a == "-h" || a == "--help") => { println!("usage: forge store s3 check"); return 0; }
        _ => { eprintln!("usage: forge store s3 check"); return 2; }
    }
    let home = store::forge_home();
    let cfg = match crate::s3::resolve_active_config(&home) {
        Ok(Some(cfg)) => cfg,
        Ok(None) => {
            eprintln!("forge: no S3 remote cache configured (set `[store.s3]` in {} or FORGE_STORE_S3_BUCKET)", store::config_path(&home).display());
            return 1;
        }
        Err(e) => { eprintln!("forge: invalid S3 remote cache config: {e}"); return 1; }
    };
    let mode = if !cfg.is_read_only() { "read-write" } else if cfg.read_only_configured { "read-only (configured)" } else { "read-only (no credentials)" };
    println!("bucket           {}", cfg.bucket);
    println!("region           {}", cfg.region);
    println!("endpoint         {}", cfg.endpoint_raw.as_deref().unwrap_or("AWS S3 (default)"));
    println!("style            {}", if cfg.path_style { "path-style" } else { "virtual-hosted" });
    println!("prefix           {}", cfg.prefix.as_deref().unwrap_or("(none)"));
    println!("mode             {mode}");
    println!("credentials      {}", cfg.auth.describe());
    println!("timeout          {}s", cfg.timeout_secs);

    let client = crate::s3::S3Client::new(cfg);
    match client.check_bucket() {
        Ok(code @ 200..=299) => {
            let readiness = if !client.is_read_only() { "read-write ready" } else { "read-only ready (writes disabled)" };
            println!("connection       ok (HTTP {code}; {readiness})");
            match client.head_missing_probe() {
                Ok(404) => { println!("missing-key      ok (HTTP 404; s3:ListBucket confirmed)"); 0 }
                Ok(403) => { eprintln!("forge: warning: S3 HEAD on missing key returned HTTP 403 instead of 404 (grant `s3:ListBucket` on this bucket/prefix so cache misses return 404 rather than 403)"); 1 }
                Ok(c @ 200..=299) => { eprintln!("forge: warning: S3 HEAD on missing key returned HTTP {c} instead of 404 (the probe key exists, so cache misses cannot be told from hits)"); 1 }
                Ok(c) => { eprintln!("forge: warning: S3 HEAD on missing key returned unexpected HTTP {c}"); 1 }
                Err(e) => { eprintln!("forge: warning: S3 missing-key probe failed: {e}"); 1 }
            }
        }
        Ok(401) => { eprintln!("forge: S3 bucket check returned HTTP 401 Unauthorized (check credentials)"); 1 }
        Ok(403) => { eprintln!("forge: S3 bucket check returned HTTP 403 Forbidden (check credentials, region, or s3:ListBucket permission)"); 1 }
        Ok(404) => { eprintln!("forge: S3 bucket check returned HTTP 404 Not Found (bucket does not exist)"); 1 }
        Ok(code @ (301 | 307)) => { eprintln!("forge: S3 bucket check returned HTTP {code} redirect (check region or custom endpoint)"); 1 }
        Ok(code) => { eprintln!("forge: S3 bucket check returned HTTP {code}"); 1 }
        Err(e) => { eprintln!("forge: S3 connectivity check failed: {e}"); 1 }
    }
}

fn store_usage(cmd: &str) -> &'static str {
    match cmd {
        "gc" => "usage: forge store gc [--older-than AGE] [--max-size N[K|M|G]] [--all] [--lock-timeout SECS]\n       AGE: a number of days, or 12h / 2w / 1.5d (default: 30 days)\n       --lock-timeout SECS: wait up to this many whole seconds for each store's gc.lock (0: fail if busy; default: wait indefinitely). Does not limit collection time.",
        "verify" => "usage: forge store verify [--dry-run]",
        "path" => "usage: forge store path",
        _ => "usage: forge store status",
    }
}

fn gc_options(args: &[String]) -> Option<(GcOpts, Option<Duration>)> {
    let mut lock_timeout = None;
    let mut opts = GcOpts { older_than: Some(Duration::from_secs(30 * 86400)), max_bytes: None, all: false };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let (flag, val) = a.split_once('=').map_or((a.as_str(), None), |(k, v)| (k, Some(v)));
        let mut next_val = || val.or_else(|| it.next().map(String::as_str));
        match flag {
            "--all" if val.is_none() => opts.all = true,
            "--older-than" => opts.older_than = Some(parse_age(next_val()?)?),
            "--max-size" => opts.max_bytes = Some(parse_size(next_val()?)?),
            "--lock-timeout" => lock_timeout = Some(Duration::from_secs(next_val()?.parse().ok()?)),
            _ => return None,
        }
    }
    Some((opts, lock_timeout))
}

fn counted(n: u64, one: &str, many: &str) -> String {
    format!("{n} {}", if n == 1 { one } else { many })
}

/// `forge store status | gc | verify | explain | path | config | s3 check`.
pub fn store_cmd(args: &[String]) -> i32 {
    match args.first().map(String::as_str) {
        Some("-h" | "--help") => {
            println!("usage: forge store status | gc [--older-than AGE] [--max-size N[K|M|G]] [--all] [--lock-timeout SECS] | verify [--dry-run] | path | config [set [--project [DIR]] PATH | unset [--project [DIR]] | set --max-size N[K|M|G] | unset --max-size | set|get|unset incr-max-size [N[K|M|G]]] | s3 check");
            println!("       AGE: a number of days, or 12h / 2w / 1.5d (default: 30 days)");
            println!("       forge store explain PACKAGE[@VERSION]   {}", crate::explain::STORE_EXPLAIN_HELP);
            return 0;
        }
        Some("config") => return store_config_cmd(&args[1..]),
        Some("s3") => return store_s3_cmd(&args[1..]),
        Some(cmd @ ("status" | "path" | "gc" | "verify")) if args[1..].iter().any(|a| a == "-h" || a == "--help") => {
            println!("{}", store_usage(cmd));
            return 0;
        }
        Some(cmd @ ("status" | "path")) if args.len() > 1 => { eprintln!("{}", store_usage(cmd)); return 2; }
        _ => {}
    }
    let cwd = std::env::current_dir().unwrap_or_default();
    let resolved = Store::resolve_root(&cwd);
    let root = resolved.path;
    let open = || Store::open(&root).map_err(|e| eprintln!("forge: cannot open the store at {}: {e}", root.display()));
    match args.first().map(String::as_str) {
        Some("path") => println!("{}", root.display()),
        Some("explain") => {
            let usage = format!("usage: forge store explain PACKAGE[@VERSION]   {}", crate::explain::STORE_EXPLAIN_HELP);
            let spec = match &args[1..] {
                [flag] if flag == "-h" || flag == "--help" => { println!("{usage}"); return 0; }
                [spec] if !spec.starts_with('-') => spec,
                _ => { eprintln!("{usage}"); return 2; }
            };
            let (package, version) = spec.split_once('@').map_or((spec.as_str(), None), |(p, v)| (p, Some(v)));
            if package.is_empty() || version == Some("") { eprintln!("{usage}"); return 2; }
            let records: Vec<_> = Store::new(&root).key_records(package, usize::MAX).into_iter()
                .filter_map(|(_, time, text)| Some((time, crate::explain::KeyRecord::parse(&text)?)))
                .collect();
            print!("{}", crate::explain::report(package, version, &records));
        }
        Some("status") | None => {
            let Ok(store) = open() else { return 1 };
            let st = store.status();
            println!("store            {} ({})", root.display(), resolved.source.label());
            println!("compiled units   {} ({} of manifests)", st.units, human(st.manifest_bytes));
            let comp = (st.compressed_blobs > 0).then(|| format!("; {} compressed, {}", st.compressed_blobs, human(st.compressed_blob_bytes))).unwrap_or_default();
            println!("files            {} ({}{comp})", st.blobs, human(st.blob_bytes));
            let incr_budget = store::resolve_incr_max_size(&store::forge_home());
            if incr_budget == 0 {
                println!("incremental      {} / 0 B ({}, disabled)", human(st.incr_bytes), counted(st.incr_sessions, "session", "sessions"));
            } else {
                println!("incremental      {} / {} ({})", human(st.incr_bytes), human(incr_budget), counted(st.incr_sessions, "session", "sessions"));
            }
            if st.quarantine_bytes > 0 {
                println!("quarantined      {} (failed verification; collected with units as old)", human(st.quarantine_bytes));
            }
            if let Ok(Some((_, cfg))) = store::load_trusted_config_strict(&store::forge_home()) && let Some(max) = cfg.max_size {
                println!("max size         {} (store.max_size: collected in the background after builds)", human(max));
            }
            println!("reused           {}, {:.1} s of rustc skipped", counted(st.hits, "time", "times"), st.hit_ms as f64 / 1000.0);
            if st.backend_reuses > 0 {
                println!("backend reuse    {} rustc ran, then took the optimized code from the backend's records", counted(st.backend_reuses, "time", "times"));
            }
            println!("space saved      {} cloned into target dirs instead of rebuilt and stored again", human(st.hit_bytes_cloned));
            if st.hit_bytes_hardlinked > 0 {
                println!("                 {} hardlinked (read-only) into target dirs", human(st.hit_bytes_hardlinked));
            }
            if st.hit_bytes_copied > 0 {
                println!("                 {} copied (the filesystem cannot clone, or the store is on another volume)", human(st.hit_bytes_copied));
            }
            println!("                 {} of the store shares its blocks with the target dir that built it", human(st.put_bytes_cloned));
            #[cfg(unix)]
            {
                let native = Store::new(&crate::native_objects::default_root()).status();
                println!("C/C++ objects    {} ({}), reused {}, {:.1} s of compilation skipped", native.units, human(native.bytes()), counted(native.hits, "time", "times"), native.hit_ms as f64 / 1000.0);
            }
            match crate::s3::resolve_active_config(&store::forge_home()) {
                Ok(Some(s3)) => println!(
                    "remote S3        {} (region {}, {}, {}, credentials: {})",
                    s3.display_uri(), s3.region, s3.endpoint_raw.as_deref().unwrap_or("AWS S3"),
                    if s3.is_read_only() { "read-only" } else { "read-write" },
                    if s3.has_credentials() { "yes" } else { "no" },
                ),
                Ok(None) => {}
                Err(why) => println!("remote S3        invalid config ({why})"),
            }
            if st.s3_hits + st.s3_misses + st.s3_puts + st.s3_errors > 0 {
                println!(
                    "remote stats     {} ({}), {}, {} uploaded ({}), {}",
                    counted(st.s3_hits, "hit", "hits"), human(st.s3_hit_bytes), counted(st.s3_misses, "miss", "misses"),
                    st.s3_puts, human(st.s3_put_bytes), counted(st.s3_errors, "error", "errors"),
                );
            }
            let target = project_target_dir(&cwd);
            if store::link_mode() != store::LinkMode::Copy && store::different_filesystems(&root, &target) {
                println!("note             store and {} are on different filesystems; reflinks disabled", target.display());
                println!("                 move the store with `forge store config set --project <path>`");
            }
        }
        Some("gc") if args[1..] == ["--auto"] => {
            let home = store::forge_home();
            let incr_max = store::resolve_incr_max_size(&home);
            let Ok(Some((_, cfg))) = store::load_trusted_config_strict(&home) else { return 0 };
            let Some(max) = cfg.max_size else { return 0 };
            for root in auto_gc_roots(&root) {
                if let Err(e) = Store::new(&root).auto_gc_with_incr(max, Some(incr_max)) {
                    eprintln!("forge: cannot collect the store at {}: {e}", root.display());
                    return 1;
                }
            }
        }
        Some("gc") => {
            let Some((mut opts, lock_timeout)) = gc_options(&args[1..]) else { eprintln!("{}", store_usage("gc")); return 2; };
            let home = store::forge_home();
            let incr_max = store::resolve_incr_max_size(&home);
            if opts.max_bytes.is_none() && let Ok(Some((_, cfg))) = store::load_trusted_config_strict(&home) {
                opts.max_bytes = cfg.max_size;
            }
            let Ok(store) = open() else { return 1 };
            let collect = |s: &Store| match lock_timeout {
                Some(t) => s.gc_with_lock_timeout_and_incr(&opts, Some(incr_max), t),
                None => s.gc_with_incr_budget(&opts, incr_max),
            };
            let r = match collect(&store) {
                Ok(r) => r,
                Err(e) => { eprintln!("forge: cannot collect the store at {}: {e}", root.display()); return 1; }
            };
            let comp = (r.blobs_compressed > 0).then(|| format!("; compressed {} cold files ({} saved)", r.blobs_compressed, human(r.bytes_compressed_saved))).unwrap_or_default();
            println!("removed {} units and {} files ({}){comp}; {} units left ({})", r.units_removed, r.blobs_removed, human(r.bytes_freed), r.units_kept, human(r.bytes_left));
            #[cfg(unix)]
            {
                let native = crate::native_objects::default_root();
                let r = match collect(&Store::new(&native)) {
                    Ok(r) => r,
                    Err(e) => { eprintln!("forge: cannot collect the C/C++ object cache at {}: {e}", native.display()); return 1; }
                };
                let comp = (r.blobs_compressed > 0).then(|| format!("; compressed {} cold ({} saved)", r.blobs_compressed, human(r.bytes_compressed_saved))).unwrap_or_default();
                println!("removed {} C/C++ objects ({}){comp}; {} left ({})", r.units_removed, human(r.bytes_freed), r.units_kept, human(r.bytes_left));
            }
        }
        Some("verify") => {
            let dry_run = match &args[1..] {
                [] => false,
                [flag] if flag == "--dry-run" => true,
                _ => { eprintln!("{}", store_usage("verify")); return 2; }
            };
            #[cfg(unix)]
            let stores = [("store", root.clone()), ("C/C++ objects", crate::native_objects::default_root())];
            #[cfg(not(unix))]
            let stores = [("store", root.clone())];
            let (mut problems, mut moved, mut gone, mut left) = (0, 0, 0, 0);
            for (what, root) in stores {
                let version_dir = root.join(store::STORE_VERSION);
                match fs::symlink_metadata(&version_dir) {
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                    Err(e) => { eprintln!("forge: cannot inspect {}: {e}", version_dir.display()); problems += 1; continue; }
                    Ok(_) => {}
                }
                let r = Store::new(&root).verify(dry_run);
                for line in &r.problems { eprintln!("forge: {line}"); }
                problems += r.problems.len();
                moved += r.quarantined;
                gone += r.vanished;
                left += r.not_moved;
                println!("{what:<16} {}: {} files verified, {} damaged; {} units verified, {} damaged; {} quarantined",
                    root.display(), r.blobs_ok, r.blobs_bad, r.units_ok, r.units_bad, r.quarantined);
            }
            if problems > 0 {
                if dry_run {
                    eprintln!("forge: {problems} problem(s) found; run `forge store verify` to quarantine them");
                } else {
                    let mut summary = format!("forge: {problems} problem(s) found: {moved} moved to the quarantine");
                    if gone > 0 { summary += &format!(", {gone} already gone"); }
                    if left > 0 { summary += &format!(", {left} left in place (see above)"); }
                    eprintln!("{summary}; affected units will be rebuilt");
                }
                return 1;
            }
        }
        Some(other) => { eprintln!("forge store: unknown command `{other}` (status, gc, verify, explain, path, config, s3)"); return 2; }
    }
    0
}

#[cfg_attr(not(unix), allow(dead_code))]
#[derive(Clone, Copy)]
struct DuInode { owner: usize, private: u64, links_in_owner: u64, exclusive: bool }

/// Walks regular files under `dir`, deduplicating hard links across operands and counting clone-exclusive blocks.
#[cfg(unix)]
fn du_walk(dir: &Path, op: usize, inodes: &mut HashMap<(u64, u64), DuInode>, total: &mut (u64, u64, bool)) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let Ok(md) = fs::symlink_metadata(e.path()) else { continue };
        if md.is_dir() {
            du_walk(&e.path(), op, inodes, total);
        } else if md.is_file() {
            let allocated = md.blocks() * 512;
            let entry = inodes.entry((md.dev(), md.ino())).or_insert_with(|| {
                total.0 += allocated;
                let private = store::private_size(&e.path()).map_or_else(|| { total.2 = true; allocated }, |p| p.min(allocated));
                DuInode { owner: op, private, links_in_owner: 0, exclusive: false }
            });
            if entry.owner != op { continue; }
            entry.links_in_owner += 1;
            if !entry.exclusive && entry.links_in_owner >= md.nlink() {
                entry.exclusive = true;
                total.1 += entry.private;
            }
        }
    }
}

#[cfg(not(unix))]
fn du_walk(dir: &Path, _op: usize, _inodes: &mut HashMap<(u64, u64), DuInode>, total: &mut (u64, u64, bool)) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let Ok(md) = fs::symlink_metadata(e.path()) else { continue };
        if md.is_dir() { du_walk(&e.path(), _op, _inodes, total); } else if md.is_file() { total.0 += md.len(); }
    }
}

/// `forge du [DIR]`: reports actual disk usage accounting for cloned/hardlinked files.
pub fn du_cmd(args: &[String]) -> i32 {
    if args.iter().any(|a| a == "-h" || a == "--help") { println!("usage: forge du [DIR]"); return 0; }
    if let Some(opt) = args.iter().find(|a| a.starts_with('-')) { eprintln!("forge du: unknown option {opt}\nusage: forge du [DIR]"); return 2; }
    let dirs: Vec<PathBuf> = if args.is_empty() { vec![PathBuf::from("target")] } else { args.iter().map(PathBuf::from).collect() };
    if let Some(dir) = dirs.iter().find(|d| !d.is_dir()) { eprintln!("forge du: {} is not a directory", dir.display()); return 1; }
    let mut inodes = HashMap::new();
    for (op, dir) in dirs.iter().enumerate() {
        let mut total = (0, 0, false);
        du_walk(dir, op, &mut inodes, &mut total);
        #[cfg(windows)]
        println!("{}: {} across files", dir.display(), human(total.0));
        #[cfg(unix)]
        {
            println!("{}: {} allocated across files, {} shared with clones, {} exclusive to individual files", dir.display(), human(total.0), human(total.0.saturating_sub(total.1)), human(total.1));
            if total.2 { println!("  (this filesystem does not report shared blocks)"); }
        }
    }
    0
}

fn sanitize_slot(name: &str) -> Option<String> {
    (!name.is_empty() && !name.starts_with(['-', '.']) && name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '+')))
        .then(|| name.to_owned())
}

fn plugin_dest(backend_dir: &Path, source: &Path, tc: &Toolchain) -> PathBuf {
    if source.starts_with(backend_dir) { return source.to_path_buf(); }
    let top = backend_dir.join(PLUGIN);
    let top_is_other = top.is_file()
        && !Marker::read(&top).is_some_and(|m| m.built_for(tc) || m.foreign())
        && plugin_driver(&top).is_some_and(|d| !tc.has_driver(&d));
    if !top_is_other { return top; }
    for existing in installed_plugins(backend_dir).into_iter().skip(1) {
        if plugin_mismatch(&existing, tc).is_none() || Marker::read(&existing).is_some_and(|m| m.built_for(tc)) {
            return existing;
        }
    }
    let slot = tc.pinned_name().or_else(|| tc.name()).or_else(|| tc.release().map(str::to_owned))
        .and_then(|s| sanitize_slot(&s)).unwrap_or_else(|| "extra".to_owned());
    backend_dir.join(slot).join(PLUGIN)
}

#[derive(Debug, Clone, PartialEq)]
enum Download {
    IfMissing,
    Never,
    Always(Option<crate::self_update::Request>),
}

fn setup_usage() -> String {
    format!(
        "usage: forge setup [--backend PATH/{PLUGIN}]... [--download | --version TAG | --no-download]\n\
         installs the Forge backend plugin and this forge under ~/.forge (FORGE_HOME)\n\
         \x20 (no flag)        the plugin next to forge, in its release's backend/, or already installed;\n\
         \x20                  with none (a tool manager such as mise or ubi installs forge alone), download\n\
         \x20                  this forge's release backend from GitHub, check the release's signature and\n\
         \x20                  SHA-256, and install it\n\
         \x20 --backend PATH   install that plugin (repeatable); never downloads\n\
         \x20 --download       download this forge's release backend even if a plugin is installed\n\
         \x20 --version TAG    download the backend of that release instead (v0.2.0, nightly)\n\
         \x20 --no-download    never download (also --offline, FORGE_OFFLINE=1)"
    )
}

fn parse_setup_args(args: &[String]) -> Result<(Vec<PathBuf>, Download), String> {
    use crate::self_update::{Request, normalize_tag};
    let release = |tag: &str| match normalize_tag(tag)? {
        Request::Latest => Err(format!("--version names a release (vX.Y.Z or nightly), not {tag}")),
        request => Ok(request),
    };
    let (mut explicit, mut version, mut never, mut always) = (Vec::new(), None, false, false);
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--backend" => explicit.push(PathBuf::from(it.next().filter(|v| !v.starts_with('-') || v.as_str() == "-").ok_or("--backend needs a path")?)),
            "--version" => version = Some(release(it.next().filter(|v| !v.starts_with('-')).ok_or("--version needs a release tag")?)?),
            "--download" => always = true,
            "--no-download" | "--offline" => never = true,
            "-h" | "--help" => return Err(String::new()),
            _ => match (arg.strip_prefix("--backend="), arg.strip_prefix("--version=")) {
                (Some(path), _) => explicit.push(PathBuf::from(path)),
                (_, Some(tag)) => version = Some(release(tag)?),
                _ => return Err(format!("unknown argument: {arg}")),
            },
        }
    }
    let download = match (never, always || version.is_some()) {
        (true, true) => return Err("--no-download contradicts --download and --version".into()),
        (true, false) => Download::Never,
        (false, true) => Download::Always(version),
        (false, false) => Download::IfMissing,
    };
    if !explicit.is_empty() && matches!(download, Download::Always(_)) {
        return Err("--backend installs that plugin: it does not go with --download or --version".into());
    }
    Ok((explicit, download))
}

fn no_plugin_hints() -> String {
    format!(
        "  build it in Forge's checkout:       cargo build --release -p rustc_codegen_forge\n\
         \x20 then install it:                    forge setup --backend target/release/{PLUGIN}\n\
         \x20 or install Forge with its backend:  https://github.com/0xtlt/forge#install"
    )
}

fn download_release(home: &Path, download: &Download) -> Result<crate::self_update::Downloaded, String> {
    use crate::self_update as release;
    let requested = match download {
        Download::Never => return Err(format!("no {PLUGIN} to install, and --no-download is set:\n{}", no_plugin_hints())),
        Download::Always(requested) => requested.as_ref(),
        Download::IfMissing => match std::env::var_os("FORGE_BACKEND") {
            Some(p) => return Err(forge_backend_error(Path::new(&p))),
            None => None,
        },
    };
    let none = |why: &str| match download {
        Download::Always(_) => format!("not downloading a backend: {why}:\n{}", no_plugin_hints()),
        _ => format!("no {PLUGIN} to install, and {why}:\n{}", no_plugin_hints()),
    };
    if offline_mode() { return Err(none("FORGE_OFFLINE is set")); }
    let build = release::BuildInfo::current();
    let request = release::setup_release(&build, requested)
        .map_err(|why| format!("{}\n  or download a release's backend:    forge setup --version vX.Y.Z", none(&why)))?;
    let repo = release::release_repo()?;
    let tag = request.resolve(&repo)?;
    store::create_private_dir_all(home).map_err(|e| format!("setup failed: {}: {e}", home.display()))?;
    trusted_dir(home).map_err(|why| {
        let dir = home.display();
        format!("{dir} is untrusted: {why}: not installing there (make it private to you, e.g. `chmod 700 {dir}`, or choose another FORGE_HOME)")
    })?;
    let same_commit = matches!((requested, build.channel.as_str()), (None, release::NIGHTLY)).then_some(build.git_sha.as_deref()).flatten();
    release::download_backend(home, &repo, &tag, same_commit, &release::fetch, &release::Trust::for_tag(&tag))
        .map_err(|e| format!("could not get the backend of the {tag} release: {e}\nNothing was installed. Instead:\n{}", no_plugin_hints()))
}

fn install_release_toolchain(tc: &str) {
    let rustup_home = rustup_home();
    if toolchain_dirs(&rustup_home, tc).iter().any(|dir| dir.is_dir()) { return; }
    let Some(rustup) = resolve_rustup(&rustup_home) else {
        eprintln!("forge: warning: rustup not found; the backend needs the {tc} toolchain (https://rustup.rs)");
        return;
    };
    eprintln!("forge: installing the {tc} toolchain the backend needs (rustup)");
    let mut cmd = Command::new(rustup);
    cmd.args(crate::self_update::rustup_install_args(tc)).stdout(std::process::Stdio::from(std::io::stderr()));
    if !crate::child::status(&mut cmd).is_ok_and(|s| s.success()) {
        eprintln!("forge: warning: rustup could not install the {tc} toolchain");
    }
}

pub fn setup_cmd_with_toolchain(explicit_toolchain: Option<&str>, args: &[String]) -> i32 {
    if args == ["--supports-bin-name"] { return 0; }
    let (explicit, download) = match parse_setup_args(args) {
        Ok(parsed) => parsed,
        Err(e) if e.is_empty() => { println!("{}", setup_usage()); return 0; }
        Err(e) => { eprintln!("forge setup: {e}\n{}", setup_usage()); return 2; }
    };
    let is_explicit = !explicit.is_empty();
    let home = store::forge_home();
    let mut downloaded = None;
    let plugins = if is_explicit {
        explicit
    } else {
        let found = if matches!(download, Download::Always(_)) { Vec::new() } else { find_plugins() };
        if found.is_empty() {
            match download_release(&home, &download) {
                Ok(release) => downloaded.insert(release).plugins.clone(),
                Err(e) => { eprintln!("forge: {e}"); return 1; }
            }
        } else {
            found
        }
    };
    let shown = |p: &Path| match downloaded.as_ref().and_then(|d| Some((d, p.strip_prefix(&d.unpacked).ok()?))) {
        Some((d, rel)) => format!("{} of {}", rel.display(), d.asset),
        None => p.display().to_string(),
    };
    let fix = |p: &Path| -> String {
        downloaded.as_ref().and_then(|d| {
            let dir = p.strip_prefix(&d.unpacked).ok()?.parent()?.file_name()?.to_str()?;
            let tc = if dir == "backend" { d.toolchain.clone()? } else { dir.to_owned() };
            Some(format!("Install it ({}), then run `forge setup --version {}`.", crate::doctor::install_hint(&tc), d.tag))
        }).unwrap_or_else(|| "Install its toolchain, or build the plugin again.".into())
    };
    let mut sources = Vec::with_capacity(plugins.len());
    for plugin in &plugins {
        let checked = match trusted_plugin(plugin) {
            Ok(checked) => checked,
            Err(why) => {
                if !allow_untrusted_plugin() {
                    eprintln!("forge: {why}: not installing it (set FORGE_ALLOW_UNTRUSTED_BACKEND=1 to install it anyway)");
                    return 1;
                }
                eprintln!("forge: warning: {why}; installing it because FORGE_ALLOW_UNTRUSTED_BACKEND is set");
                plugin.clone()
            }
        };
        sources.push((plugin.clone(), checked));
    }
    let check_dest = |dir: PathBuf| -> Result<PathBuf, i32> {
        if let Err(e) = store::create_private_dir_all(&dir) {
            eprintln!("forge: setup failed: {}: {e}", dir.display());
            return Err(1);
        }
        trusted_dir(&dir).map_err(|why| {
            eprintln!("forge: {} is untrusted: {why}: not installing there (make it private to you, e.g. `chmod 700 {}`, or choose another FORGE_HOME)", dir.display(), dir.display());
            1
        })
    };
    let Ok(backend_dir) = check_dest(home.join("backend")) else { return 1 };
    let Ok(bin_dir) = check_dest(home.join("bin")) else { return 1 };
    if let Some(tc) = downloaded.as_ref().and_then(|d| d.toolchain.as_deref()) {
        install_release_toolchain(tc);
    }

    let (mut resolved, mut skipped, mut foreign) = (Vec::new(), Vec::new(), Vec::new());
    for (plugin, source) in sources {
        if !is_explicit && Marker::read(&plugin).is_some_and(|m| m.foreign()) {
            foreign.push(plugin);
            continue;
        }
        let mut tc = find_toolchain_for(explicit_toolchain, std::slice::from_ref(&plugin), None, None);
        if let Some(driver) = plugin_driver(&plugin) {
            let matches_driver = tc.as_ref().is_ok_and(|tc| tc.has_driver(&driver));
            let floating = tc.as_ref().ok().and_then(Toolchain::name).is_some_and(|n| matches!(n.as_str(), "stable" | "nightly" | "beta"));
            if !matches_driver || floating {
                match toolchain_with_driver(&rustup_home(), &driver) {
                    Some(found) => tc = Ok(found),
                    None if !matches_driver => {
                        if is_explicit || plugins.len() == 1 {
                            eprintln!("forge: {} was built for a rustc that is not installed ({driver}). {}", shown(&plugin), fix(&plugin));
                            return 1;
                        }
                        skipped.push((plugin, driver));
                        continue;
                    }
                    None => {}
                }
            }
        }
        match tc {
            Ok(tc) => resolved.push((source, tc)),
            Err(e) => {
                if is_explicit || plugins.len() == 1 { eprintln!("forge: {e}"); return 1; }
                skipped.push((plugin, e));
            }
        }
    }
    if resolved.is_empty() {
        for plugin in &foreign {
            eprintln!("forge: {} was built for another machine. Build the plugin on this one and pass --backend <path>.", plugin.display());
        }
        if let Some((plugin, driver)) = skipped.first() {
            eprintln!("forge: {} was built for a rustc that is not installed ({driver}). {}", shown(plugin), fix(plugin));
        } else if foreign.is_empty() {
            eprintln!("forge: no Rust toolchain found (install rustup, or ensure rustc and cargo are on PATH)");
        }
        return 1;
    }

    let bin_name = crate::self_update::installed_bin_name(&home);
    let bin = bin_dir.join(crate::self_update::bin_file_name(&bin_name));
    let mut installed: Vec<(PathBuf, Toolchain, Marker, bool)> = Vec::with_capacity(resolved.len());
    let mut shadowed = Vec::new();
    let same = |a: &Path, b: &Path| a == b || a.canonicalize().is_ok_and(|a| b.canonicalize().is_ok_and(|b| a == b));
    for (source, tc) in resolved {
        let marker = Marker { version: tc.version.clone(), toolchain: tc.pinned_name() };
        let dest = plugin_dest(&backend_dir, &source, &tc);
        let new = !same(&source, &dest);
        let slot = installed.iter().position(|(d, ..)| same(d, &dest));
        match slot {
            Some(_) if !new => continue,
            Some(i) if installed[i].3 => { shadowed.push((source, dest)); continue; }
            _ => {}
        }
        let step = || -> std::io::Result<()> {
            if let Some(parent) = dest.parent() { store::create_private_dir_all(parent)?; }
            install_binary(&source, &dest)?;
            let tmp = store::temp_sibling(&version_marker(&dest));
            let res = store::create_private_file(&tmp)
                .and_then(|mut f| std::io::Write::write_all(&mut f, marker.to_text().as_bytes()))
                .and_then(|()| fs::rename(&tmp, version_marker(&dest)));
            if res.is_err() { let _ = fs::remove_file(&tmp); }
            res
        };
        if let Err(e) = step() { eprintln!("forge: setup failed: {e}"); return 1; }
        match slot {
            Some(i) => installed[i] = (dest, tc, marker, new),
            None => installed.push((dest, tc, marker, new)),
        }
    }
    let bin_step = || -> std::io::Result<()> {
        store::create_private_dir_all(&bin_dir)?;
        let exe = std::env::current_exe()?;
        install_binary(&exe, &bin)?;
        if bin_name == crate::self_update::DEFAULT_BIN_NAME {
            ensure_rforge_alias(&bin_dir, &bin, &exe)?;
            let bin_name_file = home.join(crate::self_update::BIN_NAME_FILE);
            if fs::symlink_metadata(&bin_name_file).is_ok_and(|m| m.file_type().is_file()) {
                let _ = fs::remove_file(&bin_name_file);
            }
        } else if crate::self_update::read_recorded_bin_name(&home).as_deref() != Some(bin_name.as_str()) {
            crate::self_update::write_recorded_bin_name(&home, &bin_name)?;
        }
        Ok(())
    };
    if let Err(e) = bin_step() { eprintln!("forge: setup failed: {e}"); return 1; }
    if let Some(release) = &downloaded {
        if let Some(manifest) = &release.manifest {
            let dest = home.join("manifest.json");
            if let Err(e) = fs::rename(manifest, &dest) { eprintln!("forge: setup failed: {}: {e}", dest.display()); return 1; }
        }
        let checked = if release.signed { "signature and SHA-256 checked" } else { "SHA-256 checked; nightly releases are not signed" };
        println!("release    {} ({checked})", release.asset);
    }
    for (dest, tc, marker, _) in &installed {
        println!("backend    {}\n           for {}", dest.display(), tc.version.lines().next().unwrap_or(""));
        match &marker.toolchain {
            Some(name) if tc.name().as_ref() == Some(name) => println!("toolchain  {name}"),
            Some(name) => println!("toolchain  {name}, not installed under that name: `rustup update` would replace it\n           {}", crate::doctor::install_hint(name)),
            None => println!("toolchain  {} (not rustup's)", tc.rustc.display()),
        }
    }
    for (plugin, driver) in &skipped {
        println!("backend    {} (skipped: matching rustc not installed, {driver})", shown(plugin));
        if downloaded.is_some() { println!("           {}", fix(plugin)); }
    }
    for (plugin, dest) in &shadowed {
        println!("backend    {} (skipped: {} has the plugin found before it)", shown(plugin), dest.display());
    }
    for plugin in foreign.iter().filter(|p| !installed.iter().any(|(d, ..)| same(d, p))) {
        println!("backend    {} (skipped: built for another machine)", plugin.display());
    }
    println!("forge      {}", bin.display());
    for check in [crate::doctor::forge_on_path(), crate::doctor::ccache()].into_iter().flatten() {
        println!("{check}");
    }
    println!("store      {}", Store::default_root().display());
    0
}

fn ensure_rforge_alias(bin_dir: &Path, #[allow(unused_variables)] bin: &Path, #[allow(unused_variables)] current_exe: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        let alias = bin_dir.join(crate::self_update::ALIAS_BIN_NAME);
        if let Ok(md) = fs::symlink_metadata(&alias) {
            if md.file_type().is_symlink() && fs::read_link(&alias).ok().as_deref() == Some(Path::new(crate::self_update::DEFAULT_BIN_NAME)) {
                return Ok(());
            }
            if md.file_type().is_dir() {
                return Err(std::io::Error::new(std::io::ErrorKind::IsADirectory, format!("{} is a directory", alias.display())));
            }
        }
        let tmp = store::temp_sibling(&alias);
        std::os::unix::fs::symlink(crate::self_update::DEFAULT_BIN_NAME, &tmp)?;
        if let Err(e) = fs::rename(&tmp, &alias) { let _ = fs::remove_file(&tmp); return Err(e); }
        Ok(())
    }
    #[cfg(windows)]
    {
        let alias = bin_dir.join(crate::self_update::bin_file_name(crate::self_update::ALIAS_BIN_NAME));
        if current_exe.canonicalize().is_ok_and(|a| alias.canonicalize().is_ok_and(|b| a == b)) { return Ok(()); }
        install_binary(bin, &alias)
    }
}

fn install_binary(source: &Path, dest: &Path) -> std::io::Result<()> {
    if source.canonicalize()? == dest.canonicalize().unwrap_or_default() { return Ok(()); }
    let copy = |from: &Path, to: &Path| -> std::io::Result<()> {
        let tmp = store::temp_sibling(to);
        let result = store::copy_new(from, &tmp).and_then(|_| {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = fs::metadata(&tmp)?.permissions().mode();
                fs::set_permissions(&tmp, fs::Permissions::from_mode(mode & 0o755))?;
            }
            fs::rename(&tmp, to)
        });
        if result.is_err() { let _ = fs::remove_file(&tmp); }
        result
    };
    copy(source, dest)?;
    #[cfg(windows)]
    {
        let debug = source.with_added_extension("debug");
        if debug.is_file() { copy(&debug, &dest.with_added_extension("debug"))?; }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;

    fn argv(items: &[&str]) -> Vec<String> { items.iter().map(|s| (*s).to_string()).collect() }
    fn parse(s: &str) -> CargoArgs { parse_cargo_args(&s.split_whitespace().map(str::to_string).collect::<Vec<_>>()) }
    fn fake_tc(cargo: impl Into<PathBuf>, rustc: impl Into<PathBuf>, version: impl Into<String>, source: Source) -> Toolchain {
        Toolchain { cargo: cargo.into(), rustc: rustc.into(), version: version.into(), source, dir: None, direct_rustc: None }
    }
    #[cfg(unix)]
    fn write_exec(path: &Path, body: &str) {
        fs::write(path, body).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
    }
    fn profile_dirs(target: &Path, name: &str, triples: &[String]) -> Option<Vec<PathBuf>> {
        profile_dirs_with_host(target, name, triples, None)
    }
    fn configured_targets(parsed: &CargoArgs) -> Option<Vec<String>> {
        configured_targets_in(parsed, &invocation_dir(parsed), None)
    }
    fn target_profile_dirs(parsed: &CargoArgs, cwd: &Path, root: &Path) -> Option<Vec<PathBuf>> {
        target_profile_dirs_with(parsed, cwd, root, Some(root), None, None, None).ok()
    }
    fn cold_target(parsed: &CargoArgs, cwd: &Path, root: &Path) -> bool {
        target_profile_dirs(parsed, cwd, root).is_some_and(|dirs| dirs_are_cold(&dirs))
    }
    fn seeded_markers_to_clear(parsed: &CargoArgs, cwd: &Path, root: &Path) -> Vec<PathBuf> {
        target_profile_dirs(parsed, cwd, root).unwrap_or_default().into_iter()
            .map(|dir| dir.join(SEEDED_MARKER)).filter(|m| m.is_file()).collect()
    }
    fn expand_alias_with(args: &[String], lookup: impl FnMut(&str) -> Option<Vec<String>>) -> Option<CargoArgs> {
        match expand_alias_outcome_with(args, lookup) {
            AliasExpansion::Build(parsed) => Some(*parsed),
            _ => None,
        }
    }

    #[derive(Clone)]
    struct TestEnvOverride { cargo_home: PathBuf, forge_home: PathBuf }

    thread_local! {
        static TEST_ENV: std::cell::RefCell<Option<TestEnvOverride>> = const { std::cell::RefCell::new(None) };
    }

    pub(super) fn test_env_var_os(name: &str) -> Option<OsString> {
        TEST_ENV.with(|cell| {
            let guard = cell.borrow();
            let Some(env) = guard.as_ref() else { return std::env::var_os(name); };
            match name {
                "CARGO_HOME" => Some(env.cargo_home.as_os_str().to_os_string()),
                "FORGE_HOME" => Some(env.forge_home.as_os_str().to_os_string()),
                "CARGO_TARGET_DIR" | "CARGO_BUILD_TARGET_DIR" | "CARGO_BUILD_BUILD_DIR" | "CARGO_BUILD_TARGET" => None,
                _ => std::env::var_os(name),
            }
        })
    }

    pub(super) fn test_env_forge_home() -> PathBuf {
        TEST_ENV.with(|c| c.borrow().as_ref().map(|e| e.forge_home.clone()).unwrap_or_else(store::forge_home))
    }

    pub(super) fn test_env_has_profile_dir_name() -> bool {
        TEST_ENV.with(|c| {
            c.borrow().is_none() && std::env::vars_os().any(|(k, v)| !v.is_empty() && k.to_str().is_some_and(|s| s.starts_with("CARGO_PROFILE_") && s.ends_with("_DIR_NAME")))
        })
    }

    pub(super) fn apply_test_env_to_command(cmd: &mut Command) {
        TEST_ENV.with(|c| {
            let Some(env) = c.borrow().clone() else { return };
            for var in ["CARGO_TARGET_DIR", "CARGO_BUILD_TARGET_DIR", "CARGO_BUILD_BUILD_DIR", "CARGO_BUILD_TARGET"] { cmd.env_remove(var); }
            for (k, _) in std::env::vars_os() {
                if k.to_str().is_some_and(|s| s.starts_with("CARGO_PROFILE_") && s.ends_with("_DIR_NAME")) { cmd.env_remove(k); }
            }
            cmd.env("CARGO_HOME", &env.cargo_home).env("FORGE_HOME", &env.forge_home);
        });
    }

    struct TestEnvGuard { prev: Option<TestEnvOverride> }
    impl TestEnvGuard {
        fn isolated(cargo_home: PathBuf, forge_home: PathBuf) -> Self {
            fs::create_dir_all(&cargo_home).unwrap();
            fs::create_dir_all(&forge_home).unwrap();
            Self { prev: TEST_ENV.with(|c| c.borrow_mut().replace(TestEnvOverride { cargo_home, forge_home })) }
        }
    }
    impl Drop for TestEnvGuard {
        fn drop(&mut self) { let prev = self.prev.take(); TEST_ENV.with(|c| *c.borrow_mut() = prev); }
    }

    /// Minimal 64-bit LE ELF shared object with DT_NEEDED entries at a non-zero vaddr.
    fn fake_elf(needed: &[&str], padding: usize) -> Vec<u8> {
        const VADDR: u64 = 0x10000;
        let (phoff, strtab) = (64usize, 64 + 2 * 56 + padding);
        let (mut strings, mut offsets) = (vec![0u8], Vec::new());
        for (i, name) in needed.iter().enumerate() {
            strings.extend_from_slice(format!("_ZN4sym{i}rustc_driver-zz\0").as_bytes());
            offsets.push(strings.len() as u64);
            strings.extend_from_slice(name.as_bytes());
            strings.push(0);
        }
        let dynamic = (strtab + strings.len()).next_multiple_of(8);
        let mut entries: Vec<(u64, u64)> = offsets.iter().map(|&o| (1, o)).collect();
        entries.extend([(14, 0), (5, VADDR + strtab as u64), (0, 0)]);
        let end = dynamic + entries.len() * 16;
        let mut data = vec![0u8; end];
        data[..6].copy_from_slice(b"\x7fELF\x02\x01");
        data[0x10..0x12].copy_from_slice(&3u16.to_le_bytes());
        data[0x20..0x28].copy_from_slice(&(phoff as u64).to_le_bytes());
        data[0x36..0x38].copy_from_slice(&56u16.to_le_bytes());
        data[0x38..0x3a].copy_from_slice(&2u16.to_le_bytes());
        let ph = |d: &mut [u8], at: usize, kind: u32, off: u64, va: u64, sz: u64| {
            d[at..at + 4].copy_from_slice(&kind.to_le_bytes());
            d[at + 0x08..at + 0x10].copy_from_slice(&off.to_le_bytes());
            d[at + 0x10..at + 0x18].copy_from_slice(&va.to_le_bytes());
            d[at + 0x20..at + 0x28].copy_from_slice(&sz.to_le_bytes());
        };
        ph(&mut data, phoff, 1, 0, VADDR, end as u64);
        ph(&mut data, phoff + 56, 2, dynamic as u64, VADDR + dynamic as u64, (entries.len() * 16) as u64);
        data[strtab..strtab + strings.len()].copy_from_slice(&strings);
        for (i, (tag, value)) in entries.iter().enumerate() {
            let at = dynamic + i * 16;
            data[at..at + 8].copy_from_slice(&tag.to_le_bytes());
            data[at + 8..at + 16].copy_from_slice(&value.to_le_bytes());
        }
        data
    }

    #[test]
    fn setup_args_and_help() {
        use crate::self_update::Request;
        let help_cases: &[(&[&str], i32)] = &[
            (&["--help"], 0), (&["-h"], 0), (&["--supports-bin-name"], 0), (&["--supports-bin-name", "--bogus"], 2),
            (&["--bogus"], 2), (&["--backend", "--help"], 2), (&["--backend", "-h"], 2), (&["--backend", "--force"], 2),
        ];
        for (args, code) in help_cases { assert_eq!(setup_cmd_with_toolchain(None, &argv(args)), *code, "{args:?}"); }
        let ok_cases: [(&[&str], Vec<PathBuf>, Download); 7] = [
            (&[], vec![], Download::IfMissing), (&["--no-download"], vec![], Download::Never),
            (&["--offline"], vec![], Download::Never), (&["--download"], vec![], Download::Always(None)),
            (&["--version", "0.2.0"], vec![], Download::Always(Some(Request::Tag("v0.2.0".into())))),
            (&["--download", "--version=nightly"], vec![], Download::Always(Some(Request::Nightly))),
            (&["--backend", "p", "--no-download"], vec![PathBuf::from("p")], Download::Never),
        ];
        for (args, paths, dl) in ok_cases {
            assert_eq!(parse_setup_args(&argv(args)), Ok((paths, dl)), "{args:?}");
        }
        assert_eq!(parse_setup_args(&argv(&["-h"])), Err(String::new()));
        for bad in [
            &["--version", "latest"][..], &["--version"], &["--version", "--download"], &["--no-download", "--download"],
            &["--offline", "--version", "v1.0.0"], &["--backend", "p", "--download"], &["--backend=p", "--version", "v1.0.0"],
        ] {
            assert!(parse_setup_args(&argv(bad)).is_err_and(|e| !e.is_empty()), "{bad:?}");
        }
    }

    #[test]
    fn a_missing_object_cache_starts_no_collection_on_the_next_build() {
        let dir = store::test_dir("auto-gc-no-object-cache");
        let (store_root, cache) = (dir.join("store"), dir.join("native-cache"));
        Store::open(&store_root).unwrap();
        let roots = [store_root, cache.clone()];
        assert!(auto_gc_due(&roots));
        for root in &roots {
            assert_eq!(Store::new(root).auto_gc_with_incr(u64::MAX, None).unwrap(), store::AutoGc::WithinBudget);
        }
        assert!(!cache.exists() && !auto_gc_due(&roots));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn du_hardlinks_and_operands() {
        let dir = store::test_dir("du-hardlinks");
        let allocated = |p: &Path| fs::symlink_metadata(p).unwrap().blocks() * 512;
        let mk = |name: &str, file: &str, byte: u8| {
            let d = dir.join(name);
            fs::create_dir_all(&d).unwrap();
            fs::write(d.join(file), vec![byte; 256 * 1024]).unwrap();
            (d.clone(), allocated(&d.join(file)))
        };
        let walk = |root: &Path, op: usize, inodes: &mut HashMap<(u64, u64), DuInode>| {
            let mut total = (0, 0, false);
            du_walk(root, op, inodes, &mut total);
            (total.0, total.1)
        };
        // All links inside -> exclusive; link outside -> shared; restored inside -> exclusive.
        let (inside, b) = mk("inside", "a", 11);
        fs::hard_link(inside.join("a"), inside.join("b")).unwrap();
        assert_eq!(walk(&inside, 0, &mut HashMap::new()), (b, b));

        let (outside, b) = mk("outside", "a", 12);
        fs::hard_link(outside.join("a"), dir.join("kept")).unwrap();
        assert_eq!(walk(&outside, 0, &mut HashMap::new()), (b, 0));
        fs::remove_file(dir.join("kept")).unwrap();
        fs::hard_link(outside.join("a"), outside.join("b")).unwrap();
        assert_eq!(walk(&outside, 0, &mut HashMap::new()), (b, b));

        // Mid-walk link does not double-count exclusive blocks.
        let (first, b) = mk("first", "a", 13);
        let second = dir.join("second");
        fs::create_dir(&second).unwrap();
        let (mut inodes, mut total) = (HashMap::new(), (0, 0, false));
        du_walk(&first, 0, &mut inodes, &mut total);
        fs::hard_link(first.join("a"), second.join("a")).unwrap();
        du_walk(&second, 0, &mut inodes, &mut total);
        assert_eq!((total.0, total.1), (b, b));

        // Link across two operands counts only in the first (non-exclusive).
        let (op_a, b) = mk("op-a", "f", 14);
        let op_b = dir.join("op-b");
        fs::create_dir(&op_b).unwrap();
        fs::hard_link(op_a.join("f"), op_b.join("f")).unwrap();
        let mut shared = HashMap::new();
        assert_eq!(walk(&op_a, 0, &mut shared), (b, 0));
        assert_eq!(walk(&op_b, 1, &mut shared), (0, 0));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn du_rejects_missing_directories_and_options() {
        let dir = store::test_dir("du-cli");
        fs::write(dir.join("a"), b"bytes").unwrap();
        let s = |p: PathBuf| p.display().to_string();
        assert_eq!(du_cmd(&[s(dir.clone())]), 0);
        assert_eq!(du_cmd(&[s(dir.join("missing"))]), 1);
        assert_eq!(du_cmd(&[s(dir.clone()), s(dir.join("missing"))]), 1);
        assert_eq!(du_cmd(&[s(dir.join("a"))]), 1);
        assert_eq!(du_cmd(&["--bogus".into()]), 2);
        assert_eq!(du_cmd(&["--help".into()]), 0);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn gc_limits_and_options() {
        for (raw, want) in [
            ("0", Some(0)), ("1024", Some(1024)), ("1.25M", Some(1_250_000)), ("500M", Some(500_000_000)),
            ("2g", Some(2_000_000_000)), ("18446744073709551615", Some(u64::MAX)),
            ("18446744073709551K", Some(18_446_744_073_709_551_000)),
            ("x", None), ("-1", None), ("-1e-999", None), ("NaN", None), ("inf", None),
            ("1e99G", None), ("18446744073709551616", None), ("18446744073709552K", None),
        ] { assert_eq!(parse_size(raw), want, "{raw}"); }
        let days = |n: u64| Some(Duration::from_secs(n * 86400));
        for (raw, want) in [
            ("0", Some(Duration::ZERO)), ("0.5d", Some(Duration::from_secs(43200))), ("7", days(7)),
            ("12h", Some(Duration::from_secs(12 * 3600))), ("2w", days(14)), ("-1", None), ("-1e-999", None),
            ("NaN", None), ("inf", None), ("1e99", None), ("1dd", None), ("1hd", None), ("h", None), ("-2h", None), ("1e99w", None), ("3m", None),
        ] { assert_eq!(parse_age(raw), want, "{raw}"); }
        let gc = |items: &[&str]| gc_options(&argv(items)).map(|(o, _)| (o.older_than, o.max_bytes, o.all));
        assert_eq!(gc(&[]), Some((days(30), None, false)));
        let gc_cases: &[(&[&str], &str, Option<Duration>)] = &[
            (&["--older-than", "7d"], "--older-than=7d", days(7)),
            (&["--older-than", "12h"], "--older-than=12h", Some(Duration::from_secs(12 * 3600))),
            (&["--older-than", "0"], "--older-than=0", Some(Duration::ZERO)),
        ];
        for (spaced, joined, older) in gc_cases {
            assert_eq!((gc(spaced), gc(&[joined])), (Some((*older, None, false)), Some((*older, None, false))));
        }
        assert_eq!(gc(&["--max-size=1K", "--older-than=2w", "--all"]), Some((days(14), Some(1000), true)));
        assert_eq!(gc(&["--older-than", "1d", "--max-size", "2M"]), Some((days(1), Some(2_000_000), false)));
        for bad in [
            &["--older-than="][..], &["--older-than=bogus"], &["--older-than=-1d"], &["--older-than"],
            &["--older-than", "bogus"], &["--max-size="], &["--max-size=lots"], &["--max-size"],
            &["--older-than-7d"], &["--all=yes"], &["7d"],
        ] { assert_eq!(gc(bad), None, "{bad:?}"); }
    }

    #[test]
    fn plugin_naming_driver_and_host() {
        assert_eq!(plugin_file_name("linux"), "librustc_codegen_forge.so");
        assert_eq!(plugin_file_name("macos"), "librustc_codegen_forge.dylib");
        assert_eq!(plugin_file_name("windows"), "rustc_codegen_forge.dll");
        assert_eq!(PLUGIN, plugin_file_name(std::env::consts::OS));
        #[cfg(target_os = "linux")]
        assert!(PLUGIN.ends_with(".so"));

        const DRIVER: &str = "rustc_driver-0123456789abcdef";
        let libs = ["libstd-fedcba9876543210.so", &format!("lib{DRIVER}.so"), "libc.so.6"];
        for padding in [0, 128 << 10] {
            let elf = fake_elf(&libs, padding);
            assert_eq!(crate::binfmt::elf_needed(&elf), Some(libs.to_vec()));
            assert_eq!(elf_plugin_driver(&elf).as_deref(), Some(DRIVER));
            assert_eq!(scan_plugin_driver(&elf).as_deref(), Some(DRIVER));
        }
        assert_eq!(elf_plugin_driver(&fake_elf(&["libstd-fedcba9876543210.so", "librustc_driver-xyz.so"], 0)), None);
        let full = fake_elf(&libs, 0);
        for cut in [3, 16, 64, 100, full.len() - 20] { assert_eq!(elf_plugin_driver(&full[..cut]), None, "cut {cut}"); }
        let mut be = full.clone();
        be[5] = 2;
        assert_eq!(crate::binfmt::elf_needed(&be), None);
        let macho = b"\xcf\xfa\xed\xfe....@rpath/librustc_driver-0123456789abcdef.dylib\0";
        assert_eq!(crate::binfmt::elf_needed(macho), None);
        assert_eq!(scan_plugin_driver(macho).as_deref(), Some(DRIVER));
        // Driver hash crossing 64 KiB prefix boundary.
        let mut boundary = vec![0; (64 << 10) - "rustc_driver-0123456789".len()];
        boundary.extend_from_slice(DRIVER.as_bytes());
        boundary.push(0);
        assert_eq!(scan_plugin_driver(&boundary).as_deref(), Some(DRIVER));

        // Sysroot driver match + host mismatch.
        let home = store::test_dir("elf-driver");
        let lib = home.join("toolchains/nightly-2026-11-13-x86_64-unknown-linux-gnu/lib");
        fs::create_dir_all(&lib).unwrap();
        fs::write(lib.join(format!("lib{DRIVER}.so")), "").unwrap();
        let sysroot = lib.parent().unwrap();
        assert!(has_driver(sysroot, DRIVER) && !has_driver(sysroot, "rustc_driver-fedcba9876543210"));
        assert!(has_driver(sysroot, &elf_plugin_driver(&fake_elf(&[&format!("lib{DRIVER}.so")], 0)).unwrap()));

        let plugin = home.join(PLUGIN);
        fs::write(&plugin, "plugin").unwrap();
        let ver = |host: &str| format!("rustc 1.102.0-nightly (8eb778d04 2026-11-12)\nhost: {host}\nrelease: 1.102.0-nightly\n");
        fs::write(version_marker(&plugin), Marker { version: ver("x86_64-apple-darwin"), toolchain: None }.to_text()).unwrap();
        assert_eq!(plugin_mismatch(&plugin, &fake_tc("/tc/bin/cargo", "/tc/bin/rustc", ver("x86_64-apple-darwin"), Source::Nightly)), None);
        let why = plugin_mismatch(&plugin, &fake_tc("/tc/bin/cargo", "/tc/bin/rustc", ver("aarch64-apple-darwin"), Source::Nightly)).unwrap();
        assert!(why.ends_with("on x86_64-apple-darwin, not on aarch64-apple-darwin"), "{why}");
        fs::remove_dir_all(home).unwrap();

        assert_eq!(host_mismatch(HOST_TARGET), None);
        let other = if HOST_TARGET == "x86_64-unknown-linux-gnu" { "aarch64-unknown-linux-gnu" } else { "x86_64-unknown-linux-gnu" };
        assert!(host_mismatch(other).unwrap().contains(&format!("requires a {HOST_TARGET} host (host is {other})")));
        for host in ["aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu", "aarch64-apple-darwin", "x86_64-apple-darwin"] {
            assert!(crate::wrapper::host_supported(host) && crate::wrapper::supported_target(host), "{host}");
        }
        for host in ["aarch64-unknown-linux-musl", "riscv64gc-unknown-linux-gnu", "i686-unknown-linux-gnu"] {
            assert!(!crate::wrapper::host_supported(host), "{host}");
        }
        #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
        assert_eq!(HOST_TARGET, "x86_64-apple-darwin");
        #[cfg(all(target_os = "linux", target_env = "gnu", target_arch = "aarch64"))]
        assert_eq!(HOST_TARGET, "aarch64-unknown-linux-gnu");
        #[cfg(all(target_os = "linux", target_env = "gnu", target_arch = "x86_64"))]
        assert_eq!(HOST_TARGET, "x86_64-unknown-linux-gnu");
    }

    #[cfg(unix)]
    #[test]
    fn plugins_other_users_could_replace_are_untrusted() {
        let dir = store::test_dir("plugin-trust").canonicalize().unwrap();
        let chmod = |p: &Path, m| fs::set_permissions(p, fs::Permissions::from_mode(m)).unwrap();
        chmod(&dir, 0o755);
        // SAFETY: `getegid` cannot fail.
        std::os::unix::fs::chown(&dir, None, Some(unsafe { libc::getegid() })).unwrap();
        let md = fs::metadata(&dir).unwrap();
        let (uid, gid) = (md.uid(), md.gid());
        let own_group = crate::trust::Writers { euid: uid, groups: vec![0, gid], unmapped: None };
        let check = |p: &Path| resolve_trusted(p, false, &own_group).err();
        let plugin = dir.join(PLUGIN);
        fs::write(&plugin, "plugin").unwrap();
        chmod(&plugin, 0o644);
        assert_eq!(resolve_trusted(&plugin, false, &own_group), Ok(plugin.clone()));
        if uid != 0 {
            let other = crate::trust::Writers { euid: uid + 1, ..own_group.clone() };
            assert!(resolve_trusted(&plugin, false, &other).unwrap_err().contains("belongs to another user"));
        }
        chmod(&plugin, 0o666);
        assert!(check(&plugin).unwrap().contains("writable by every user"));
        chmod(&plugin, 0o664);
        assert_eq!(check(&plugin), None);
        assert!(resolve_trusted(&plugin, false, &crate::trust::Writers::strict(uid)).unwrap_err().contains("writable by group"));
        chmod(&plugin, 0o644);
        chmod(&dir, 0o775);
        assert_eq!(check(&plugin), None);
        if gid != 0 {
            assert_eq!(
                resolve_trusted(&plugin, false, &crate::trust::Writers::strict(uid)),
                Err(format!("the directory {} is writable by group {gid}, which other users can be in (mode 775)", dir.display()))
            );
        }
        chmod(&dir, 0o777);
        assert!(check(&plugin).unwrap().contains("the directory"));
        chmod(&dir, 0o1777);
        assert_eq!(check(&plugin), None);
        chmod(&dir, 0o755);

        let open = dir.join("open");
        fs::create_dir(&open).unwrap();
        chmod(&open, 0o777);
        let elsewhere = open.join(PLUGIN);
        fs::write(&elsewhere, "plugin").unwrap();
        chmod(&elsewhere, 0o644);
        let link = dir.join("link");
        std::os::unix::fs::symlink(&elsewhere, &link).unwrap();
        assert!(check(&link).unwrap().contains("open"));
        fs::remove_file(&elsewhere).unwrap();
        std::os::unix::fs::symlink(&plugin, &elsewhere).unwrap();
        assert!(check(&elsewhere).unwrap().contains("open"));
        let sub = open.join("sub");
        fs::create_dir(&sub).unwrap();
        fs::write(sub.join(PLUGIN), "plugin").unwrap();
        std::os::unix::fs::symlink(&sub, dir.join("via")).unwrap();
        assert!(check(&dir.join("via").join(PLUGIN)).unwrap().contains("open"));
        chmod(&open, 0o755);
        std::os::unix::fs::symlink(format!("open/../open/sub/{PLUGIN}"), dir.join("relative")).unwrap();
        assert_eq!(resolve_trusted(&dir.join("relative"), false, &own_group), Ok(sub.join(PLUGIN)));
        assert!(check(&dir.join("missing")).unwrap().contains("cannot inspect"));
        std::os::unix::fs::symlink("loop", dir.join("loop")).unwrap();
        assert!(check(&dir.join("loop")).unwrap().contains("too many symbolic links"));
        assert!(check(&dir).unwrap().contains("not a regular file"));
        assert_eq!(resolve_trusted(&dir, true, &own_group), Ok(dir.clone()));
        if uid != 0 {
            let above_home = dir.ancestors().skip(1).map(Path::to_path_buf).collect();
            let sandbox = crate::trust::Writers { euid: uid + 1, unmapped: Some(crate::trust::Unmapped { uid, above_home }), ..own_group.clone() };
            assert!(resolve_trusted(&plugin, false, &sandbox).unwrap_err().contains(&format!("the directory {} belongs to another user outside this user namespace", dir.display())));
            let above_dir = crate::trust::Writers { unmapped: Some(crate::trust::Unmapped { uid, above_home: dir.ancestors().map(Path::to_path_buf).collect() }), ..sandbox.clone() };
            assert!(resolve_trusted(&plugin, false, &above_dir).unwrap_err().contains(&format!("{} belongs to another user", plugin.display())));
            assert_eq!(resolve_trusted(&dir, true, &above_dir), Ok(dir.clone()));
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn standard_directories_are_trusted() {
        let temp = std::env::temp_dir();
        for dir in [Path::new("/"), Path::new("/tmp"), temp.as_path()] {
            assert_eq!(untrusted_dir(dir), None, "{}", dir.display());
        }
        let dir = store::test_dir("plugin-trust-standard");
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).unwrap();
        let plugin = dir.join(PLUGIN);
        fs::write(&plugin, "plugin").unwrap();
        fs::set_permissions(&plugin, fs::Permissions::from_mode(0o644)).unwrap();
        assert_eq!(trusted_plugin(&plugin), Ok(plugin.canonicalize().unwrap()));
        fs::remove_dir_all(dir).unwrap();
        if let Some(home) = std::env::home_dir() {
            let writers = crate::trust::Writers::current();
            if fs::metadata(&home).is_ok_and(|md| md.uid() == writers.euid && !writers.others_can_write(md.mode(), md.gid())) {
                assert_eq!(untrusted_dir(&home), None);
            }
        }
    }

    #[test]
    fn session_files_live_in_a_fresh_private_directory() {
        let (dir, log) = private_session().unwrap();
        assert_ne!(log.parent(), Some(std::env::temp_dir().as_path()));
        assert_eq!(log.parent(), Some(dir.path()));
        for sibling in [crate::wrapper::link_tools_file(&log), crate::wrapper::memo_dir(&log)] {
            assert_eq!(sibling.parent(), Some(dir.path()), "{}", sibling.display());
        }
        #[cfg(unix)]
        assert_eq!(fs::metadata(dir.path()).unwrap().mode() & 0o777, 0o700);
        let (other, _) = private_session().unwrap();
        assert_ne!(other.path(), dir.path());
        let path = dir.path().to_path_buf();
        drop(dir);
        assert!(!path.exists());
    }

    #[cfg(windows)]
    #[test]
    fn session_handle_removes_log_without_frontend_cleanup() {
        let dir = store::test_dir("session-owner");
        let path = dir.join("session");
        let owner = windows_session(&path).unwrap();
        fs::File::options().append(true).open(&path).unwrap().write_all(b"unit").unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"unit");
        drop(owner);
        assert!(!path.exists());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn same_program_and_plugin_meta_key() {
        let dir = store::test_dir("same-program-and-meta");
        let write = |name: &str, bytes: &[u8]| { let p = dir.join(name); fs::write(&p, bytes).unwrap(); p };
        let (program, copy, same_len, longer) = (
            write("program", b"program-one"), write("copy", b"program-one"),
            write("same-len", b"program-two"), write("longer", b"program-three"),
        );
        let link = dir.join("link");
        fs::hard_link(&program, &link).unwrap();
        assert!(same_program(&program, &program) && same_program(&program, &link) && same_program(&link, &program) && same_program(&program, &copy));
        assert!(!same_program(&program, &same_len) && !same_program(&program, &longer) && !same_program(&program, &dir.join("missing")));
        fs::write(&program, b"program-new").unwrap();
        assert!(same_program(&program, &link) && !same_program(&program, &copy));
        fs::remove_file(&program).unwrap();
        fs::write(&program, b"program-old").unwrap();
        assert!(!same_program(&program, &link));

        let plugin = write("plugin.dll", b"fake-plugin-v1-rustc_driver-0123456789abcdef.dll").canonicalize().unwrap();
        let key1 = plugin_meta_key(&plugin, &store::FileIdentity::from_path(&plugin).unwrap());
        assert_eq!(key1.len(), 64);
        let old_mtime = fs::metadata(&plugin).unwrap().modified().unwrap();
        std::thread::sleep(Duration::from_millis(25));
        let mut f = fs::File::options().write(true).truncate(true).open(&plugin).unwrap();
        f.write_all(b"fake-plugin-v2-rustc_driver-fedcba9876543210.dll").unwrap();
        f.set_modified(old_mtime).unwrap();
        drop(f);
        assert_ne!(key1, plugin_meta_key(&plugin, &store::FileIdentity::from_path(&plugin).unwrap()));
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn selected_rustup_toolchain_and_driver_preference() {
        let home = store::test_dir("rustup-selection");
        let add_tc = |dir_name: &str, release: &str, driver: Option<&str>| {
            let tc_dir = home.join("toolchains").join(format!("{dir_name}-{HOST_TARGET}"));
            let (bin, lib) = (tc_dir.join("bin"), tc_dir.join("lib"));
            fs::create_dir_all(&bin).unwrap();
            fs::create_dir_all(&lib).unwrap();
            write_exec(&bin.join("rustc"), &format!("#!/bin/sh\nprintf 'rustc {release}\\nhost: {HOST_TARGET}\\nrelease: {release}\\n'\n"));
            write_exec(&bin.join("cargo"), &format!("#!/bin/sh\necho 'cargo {release}'\n"));
            if let Some(d) = driver { fs::write(lib.join(format!("lib{d}.dylib")), "").unwrap(); }
            tc_dir
        };
        add_tc("nightly", "1.102.0-nightly", None);
        let pinned_dir = add_tc("nightly-2026-11-13", "1.101.0-nightly", None);
        let select = |name| find_rustup_toolchain(&home, Some((name, Source::Argument)), &[], None, None).unwrap();
        let pinned = select("nightly-2026-11-13");
        let full = format!("nightly-2026-11-13-{HOST_TARGET}");
        assert!(pinned.version.contains("release: 1.101.0-nightly"));
        assert!(select(&full).version.contains("1.101.0"));
        assert!(find_rustup_toolchain(&home, None, &[], None, None).unwrap().version.contains("1.102.0"));

        let plugin = home.join(PLUGIN);
        fs::write(&plugin, "plugin").unwrap();
        let mark = |tc: Option<&str>| fs::write(version_marker(&plugin), Marker { version: pinned.version.clone(), toolchain: tc.map(str::to_owned) }.to_text()).unwrap();
        let default = || find_rustup_toolchain(&home, None, std::slice::from_ref(&plugin), None, None).unwrap();
        for name in ["nightly-2026-11-13", &full] {
            mark(Some(name));
            let tc = default();
            assert_eq!((tc.source, tc.name().as_deref()), (Source::Marker, Some("nightly-2026-11-13")));
            assert_eq!(plugin_mismatch(&plugin, &tc), None);
        }
        let nightly = find_rustup_toolchain(&home, Some(("nightly", Source::Env)), std::slice::from_ref(&plugin), None, None).unwrap();
        assert_eq!(nightly.source, Source::Env);
        assert!(plugin_mismatch(&plugin, &nightly).unwrap().contains("built for `rustc 1.101.0-nightly`, not `rustc 1.102.0-nightly`"));
        for name in [Some("nightly-2026-11-01"), None] { mark(name); assert_eq!(default().source, Source::Nightly); }

        fs::write(pinned_dir.join("lib/librustc_driver-0123456789abcdef.dylib"), "").unwrap();
        fs::write(&plugin, b"rustc_driver-x \0@rpath/librustc_driver-0123456789abcdef.dylib\0").unwrap();
        assert_eq!((default().source, default().name().as_deref()), (Source::Plugin, Some("nightly-2026-11-13")));
        fs::remove_file(version_marker(&plugin)).unwrap();
        assert_eq!(default().source, Source::Plugin);
        assert!(plugin_mismatch(&plugin, &nightly).unwrap().contains("rustc_driver-0123456789abcdef"));

        // Patch pin preferred over minor/floating channels sharing the same driver.
        let driver = "rustc_driver-fedcba9876543210";
        for channel in ["1.99", "1.99.1", "stable"] { add_tc(channel, "1.99.1", Some(driver)); }
        assert_eq!(toolchain_with_driver(&home, driver).unwrap().name().as_deref(), Some("1.99.1"));
        fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn markers_and_floating_nightly_date() {
        let version = "rustc 1.102.0-nightly (8eb778d04 2026-11-12)\ncommit-hash: 8eb778d04094\nhost: h\n";
        let marker = Marker { version: version.into(), toolchain: Some("nightly-2026-11-13".into()) };
        assert_eq!(marker.to_text(), format!("{version}toolchain: nightly-2026-11-13\n"));
        assert_eq!(Marker::parse(&marker.to_text()), marker);
        assert_eq!(Marker::parse(version), Marker { version: version.into(), toolchain: None });
        assert_eq!(Marker::parse(&format!("{version}toolchain:\n")).toolchain, None);
        assert!(marker.built_for(&fake_tc("", "", version, Source::Nightly)));
        assert!(!marker.built_for(&fake_tc("", "", version.replace("8eb778d04094", "6181cc4f077f"), Source::Nightly)));

        let home = store::test_dir("nightly-date");
        let dir = home.join("toolchains").join(format!("nightly-{HOST_TARGET}"));
        fs::create_dir_all(dir.join("lib/rustlib")).unwrap();
        let tc = fake_tc("", dir.join("bin/rustc"), "", Source::Nightly);
        assert_eq!(tc.pinned_name().as_deref(), Some("nightly"));
        fs::write(dir.join("lib/rustlib/multirust-channel-manifest.toml"), "manifest-version = \"2\"\ndate = \"2026-11-29\"\n").unwrap();
        assert_eq!((tc.pinned_name().as_deref(), tc.name().as_deref()), (Some("nightly-2026-11-29"), Some("nightly")));
        fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn forge_backend_resolves_file_or_directory_layouts() {
        let dir = store::test_dir("backend-dir-resolve");
        let direct_dir = dir.join("direct");
        fs::create_dir_all(&direct_dir).unwrap();
        let direct_plugin = direct_dir.join(PLUGIN);
        fs::write(&direct_plugin, b"\0@rpath/librustc_driver-1111111111111111.dylib\0").unwrap();
        assert_eq!(plugins_from_backend_path(&direct_plugin), [direct_plugin.clone()]);
        assert_eq!(plugins_from_backend_path(&direct_dir), [direct_plugin]);

        let root_backend = dir.join("backend");
        let (stable_slot, nightly_slot) = (root_backend.join("1.100.1"), root_backend.join("nightly-2026-11-13"));
        for d in [&stable_slot, &nightly_slot] { fs::create_dir_all(d).unwrap(); }
        let (sp, np) = (stable_slot.join(PLUGIN), nightly_slot.join(PLUGIN));
        fs::write(&sp, b"\0@rpath/librustc_driver-aaaaaaaaaaaaaaaa.dylib\0").unwrap();
        fs::write(&np, b"\0@rpath/librustc_driver-bbbbbbbbbbbbbbbb.dylib\0").unwrap();
        let from_root = plugins_from_backend_path(&root_backend);
        assert_eq!(from_root, [sp.clone(), np.clone()]);

        let (ext, pfx) = (if cfg!(target_os = "macos") { "dylib" } else if cfg!(windows) { "dll" } else { "so" }, if cfg!(windows) { "" } else { "lib" });
        let make_tc = |folder: &str, rel: &str, hex: &str| {
            let sys = dir.join("rustup/toolchains").join(format!("{folder}-{HOST_TARGET}"));
            fs::create_dir_all(sys.join("lib")).unwrap();
            fs::write(sys.join("lib").join(format!("{pfx}rustc_driver-{hex}.{ext}")), "").unwrap();
            fake_tc(sys.join("bin/cargo"), sys.join("bin/rustc"), format!("rustc {rel}\nhost: {HOST_TARGET}\nrelease: {rel}\n"), Source::Default)
        };
        let (stc, ntc) = (make_tc("1.100.1", "1.100.1", "aaaaaaaaaaaaaaaa"), make_tc("nightly-2026-11-13", "1.102.0-nightly", "bbbbbbbbbbbbbbbb"));
        assert_eq!((select_plugin_for(&from_root, &stc), select_plugin_for(&from_root, &ntc)), (Some(sp.clone()), Some(np)));
        assert_eq!(select_plugin_for(&plugins_from_backend_path(&stable_slot), &stc), Some(sp));

        // Untyped plugins tie-break by directory name; empty/missing/dir-named-PLUGIN return empty + actionable errors.
        let (us, un) = (dir.join("untyped/1.100.1").join(PLUGIN), dir.join("untyped/nightly-2026-11-13").join(PLUGIN));
        for p in [&us, &un] { fs::create_dir_all(p.parent().unwrap()).unwrap(); fs::write(p, "plain").unwrap(); }
        let untyped = plugins_from_backend_path(&dir.join("untyped"));
        assert_eq!((select_plugin_for(&untyped, &stc), select_plugin_for(&untyped, &ntc)), (Some(us), Some(un)));

        let empty = dir.join("empty");
        fs::create_dir_all(empty.join("other")).unwrap();
        fs::create_dir_all(dir.join("bogus").join(PLUGIN)).unwrap();
        assert!(plugins_from_backend_path(&empty).is_empty() && plugins_from_backend_path(&dir.join("bogus")).is_empty() && plugins_from_backend_path(&dir.join("missing")).is_empty());
        let dir_err = forge_backend_error(&empty);
        assert!(dir_err.contains("FORGE_BACKEND:") && dir_err.contains(&format!("<toolchain>/{PLUGIN}")));
        assert_eq!(missing_plugin_reason_with(Some(&empty), true), dir_err);
        assert!(forge_backend_error(&dir.join("missing")).contains("is not a file or backend directory"));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn build_std_adds_the_flag_and_a_target() {
        let base_ver = "host: aarch64-apple-darwin\nrelease: 1.102.0-nightly\n";
        assert!(build_std_args(&parse("build --release"), &fake_tc("/tc/bin/cargo", "/tc/bin/rustc", base_ver, Source::Nightly), &[], false).is_err());
        let dir = store::test_dir("build-std");
        fs::create_dir_all(dir.join("lib/rustlib/src/rust/library/std")).unwrap();
        fs::write(dir.join("lib/rustlib/src/rust/library/std/Cargo.toml"), "").unwrap();
        let tc = fake_tc(dir.join("bin/cargo"), dir.join("bin/rustc"), base_ver, Source::Nightly);
        let run = |cmd: &str, targets: &[&str], wasm_eh: bool| {
            let p = parse(cmd);
            let t = if targets.is_empty() { p.targets.clone() } else { argv(targets) };
            build_std_args(&p, &tc, &t, wasm_eh).map(|a| a.join(" "))
        };
        assert!(!run("build --release", &["aarch64-apple-ios-sim"], false).unwrap().contains("--target"));
        let std_cases: &[(&str, &[&str], bool, &str)] = &[
            ("build --release", &[], false, "build --release -Zbuild-std=std,panic_unwind,panic_abort --target=aarch64-apple-darwin"),
            ("run --target aarch64-apple-darwin -- --flag x", &[], false, "run --target aarch64-apple-darwin -Zbuild-std=std,panic_unwind,panic_abort -- --flag x"),
            ("build -Zbuild-std=core --target x", &[], false, "build -Zbuild-std=core --target x"),
            ("build --release", &["wasm32-wasip1"], false, "build --release -Zbuild-std=std,panic_abort"),
            ("build --release", &["wasm32-wasip1"], true, "build --release -Zbuild-std=std,panic_unwind,panic_abort"),
            ("build", &["wasm32-unknown-unknown", "wasm32-wasip1"], false, "build -Zbuild-std=std,panic_abort"),
        ];
        for (cmd, targets, eh, want) in std_cases { assert_eq!(run(cmd, targets, *eh).unwrap(), *want, "{cmd}"); }
        assert!(run("build", &["wasm32-unknown-unknown", "aarch64-apple-darwin"], false).unwrap_err().contains("wasm32 and native"));
        assert!(run("test", &[], false).is_err() && run("install --path .", &[], false).is_err());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn cargo_args_parsing_and_kinds() {
        assert_eq!((parse("+nightly-2026-11-13 build").toolchain.as_deref(), parse("+nightly-2026-11-13 build").subcommand.as_deref()), (Some("nightly-2026-11-13"), Some("build")));
        assert_eq!((parse("+ build").toolchain, parse("+ build").subcommand.as_deref()), (None, Some("+")));
        let after = parse("-- +nightly build");
        assert_eq!((after.toolchain, after.subcommand, after.cargo), (None, None, argv(&["--", "+nightly", "build"])));

        let a = parse("build --release --llvm -p foo --features a,b");
        assert!(a.cargo == ["build", "--release", "-p", "foo", "--features", "a,b"] && a.llvm && !a.unwind && a.host_macros.is_none() && a.profile == "release");
        let a = parse("build --host-macros --release -- --host-macros");
        assert_eq!((a.cargo, a.host_macros, a.no_llvm_fallback), (argv(&["build", "--release", "--", "--host-macros"]), Some(true), false));
        assert_eq!(parse("build --no-host-macros --release -- --host-macros").host_macros, Some(false));
        assert_eq!(parse("build --no-host-macros --host-macros").host_macros, Some(true));
        assert_eq!(parse("build --host-macros -p foo --no-host-macros").host_macros, Some(false));
        assert_eq!(parse("test -p foo -- --no-host-macros").host_macros, None);
        let a = parse("test --no-llvm-fallback -p foo -- --no-llvm-fallback");
        assert_eq!((a.cargo, a.no_llvm_fallback), (argv(&["test", "-p", "foo", "--", "--no-llvm-fallback"]), true));

        let a = parse("+stable -Z unstable-options --config x=1 test --profile=ci --target wasm32-wasip1 -q -- --llvm --nocapture");
        assert_eq!((a.toolchain.as_deref(), a.subcommand.as_deref(), a.llvm, a.profile.as_str(), a.targets.as_slice(), a.quiet),
            (Some("stable"), Some("test"), false, "ci", &["wasm32-wasip1".to_string()][..], true));
        assert_eq!(a.cargo.join(" "), "-Z unstable-options --config x=1 test --profile=ci --target wasm32-wasip1 -q -- --llvm --nocapture");
        let a = parse("run --profile bench-fast --target=aarch64-apple-darwin");
        assert_eq!((a.profile.as_str(), a.targets[0].as_str()), ("bench-fast", "aarch64-apple-darwin"));
        assert!(parse("--version").subcommand.is_none() && parse("install ripgrep").profile == "release" && parse("install ripgrep").project.is_none());
        let a = parse("install --path app --debug");
        assert_eq!((a.profile.as_str(), a.project.as_deref()), ("dev", Some(Path::new("app"))));
        assert_eq!(parse("install --path=app --profile fast").profile, "fast");
        for flag in ["--manifest-path sub/Cargo.toml", "-m sub/Cargo.toml", "-msub/Cargo.toml", "-m=sub/Cargo.toml"] {
            assert_eq!(parse(&format!("build {flag}")).project.as_deref(), Some(Path::new("sub")));
        }
        assert_eq!(parse("build --path x").project, None);

        for cmd in ["build -qr", "build -rq", "-q build -r"] { let a = parse(cmd); assert_eq!((a.profile.as_str(), a.quiet), ("release", true)); }
        for cmd in ["build -qj4", "build -qj 4", "build -qj=4"] { let a = parse(cmd); assert_eq!((a.jobs.as_deref(), a.quiet), (Some("4"), true)); }
        assert_eq!(parse("build -j4q").jobs.as_deref(), Some("4q"));
        assert_eq!(parse("build -qC=dir").config_args.directory.as_deref(), Some(Path::new("dir")));
        assert_eq!(parse("build -qZ=unstable-options").config_args.unstable, ["unstable-options"]);
        assert_eq!((parse("build -pfoo").profile.as_str(), parse("build -pfoo").cargo.join(" ").as_str()), ("dev", "build -pfoo"));

        for (cmd, env, want) in [
            ("build", None, (true, false)), ("build", Some(""), (true, false)), ("build", Some("  "), (true, false)),
            ("build", Some("0"), (false, true)), ("build", Some("FALSE"), (false, true)), ("build", Some("No"), (false, true)),
            ("build", Some("off"), (false, true)), ("build", Some(" 0 "), (false, true)), ("build", Some("1"), (true, true)),
            ("build", Some("yes"), (true, true)), ("build", Some("ON"), (true, true)), ("build --no-host-macros", None, (false, true)),
            ("build --no-host-macros", Some("1"), (false, true)), ("build --host-macros", Some("0"), (true, true)),
            ("build --no-host-macros --host-macros", Some("off"), (true, true)), ("build --host-macros --no-host-macros", Some("on"), (false, true)),
        ] { assert_eq!(host_macros(&parse(cmd), env), want, "{cmd} {env:?}"); }

        for (sub, kind) in [
            ("build", Kind::Codegen), ("r", Kind::Codegen), ("test", Kind::Tests), ("clippy", Kind::Check),
            ("package", Kind::Check), ("publish", Kind::Check), ("fmt", Kind::Plain), ("metadata", Kind::Plain),
            ("add", Kind::Plain), ("nextest", Kind::Plain), ("clean", Kind::Plain), ("publish-something", Kind::Plain),
        ] { assert_eq!(kind_of(sub), kind, "{sub}"); }
        for sub in ["check", "c", "clippy", "doc", "d", "rustdoc", "fix"] { assert!(is_frontend_check(Some(sub))); }
        for sub in ["package", "publish", "build", "b", "run", "r", "test", "t", "bench", "install"] { assert!(!is_frontend_check(Some(sub))); }
        assert!(!is_frontend_check(None));
    }

    #[test]
    fn doctests_and_backend_gate() {
        assert_eq!(doctest_flags(None, None, false, "/p/lib f.dylib"), Some(("-Zcodegen-backend=/p/lib f.dylib".into(), true)));
        assert_eq!(doctest_flags(None, Some("--cfg docsrs  -Dwarnings"), true, "/p"), Some(("--cfg\x1fdocsrs\x1f-Dwarnings\x1f-Zcodegen-backend=/p".into(), true)));
        assert_eq!(doctest_flags(Some("--cfg\x1fa b"), Some("-Dwarnings"), false, "/p"), Some(("--cfg\x1fa b\x1f-Zcodegen-backend=/p".into(), true)));
        assert_eq!(doctest_flags(None, None, true, "/p"), None);
        for chosen in ["-Zcodegen-backend=cranelift", "-Zcodegen_backend=cranelift", "-Z codegen-backend=cranelift", "-Z codegen_backend=cranelift"] {
            assert!(doctest_flags(None, Some(chosen), false, "/p").is_some_and(|(_, added)| !added));
        }
        for (flags, want) in [
            ("--cfg\x1fdocsrs", None), ("-Zcodegen-backend=/p\x1f-Zcodegen-backend=cranelift", Some("cranelift")),
            ("-Z\x1fcodegen-backend=cranelift\x1f-Zcodegen-backend=/p", Some("/p")),
            ("-Zcodegen-backend=/p\x1f-Zcodegen_backend=cranelift", Some("cranelift")),
            ("-Zcodegen-backend=/p\x1f-Z\x1fcodegen_backend=cranelift", Some("cranelift")),
        ] { assert_eq!(doctest_backend(flags), want); }
        for runs in ["test", "t -p foo --release", "test --doc", "test --lib --doc", "test -- --bins --no-run", "+stable test --features=x"] {
            assert!(runs_doctests(&parse(runs)), "{runs}");
        }
        for skips in [
            "bench", "build", "test --no-run", "test --doc --no-run", "test --lib", "test --bins", "test --bin app",
            "test --bin=app", "test --tests", "test --test it", "test --examples", "test --example=x", "test --benches", "test --bench b", "test --all-targets",
        ] { assert!(!runs_doctests(&parse(skips)), "{skips}"); }

        let flag = "-Zcodegen-backend=/forge/plugin";
        let keeps = |host, flags: &[&str]| {
            let mut args: Vec<OsString> = ["--test", "src/lib.rs"].into_iter().chain(flags.iter().copied()).chain([flag]).map(OsString::from).collect();
            gate_doctest_backend(&mut args, OsStr::new(flag), host);
            assert_eq!(args[1], "src/lib.rs");
            args.iter().any(|a| a == flag)
        };
        let (msvc, gnu) = (crate::wrapper::WINDOWS_MSVC, crate::wrapper::WINDOWS_GNU);
        let wasm = |flags: &[&str]| keeps(gnu, &[&["--target=wasm32-wasip1"], flags].concat());
        let gate_cases: &[(&str, &[&str], bool)] = &[
            (gnu, &["--target", msvc], true), (msvc, &[], true), (msvc, &["-C", "panic=abort"], true),
            (msvc, &["-Cpanic=abort", "--codegen=panic=unwind"], true), (gnu, &["--target=wasm32-unknown-unknown"], true),
            (gnu, &["--target=wasm32-wasip1"], true), (gnu, &["--target=wasm32-wasip1-threads"], true), (gnu, &["--target=wasm32-wasip2"], true),
            (gnu, &["--target=wasm32-unknown-unknown", "-Cpanic=unwind"], false), (gnu, &["--target=wasm32-wasip1", "-C", "panic=unwind"], false),
            (gnu, &["--target=wasm32-unknown-unknown", "-Cpanic=unwind", "-Ctarget-feature=+exception-handling"], true),
            (gnu, &["--target=wasm32-wasip1", "-Cpanic=unwind", "-C", "target-cpu=bleeding-edge"], true),
            (gnu, &["--target=wasm32-wasip1", "-Cpanic=unwind", "-Ctarget-feature=+exception-handling", "-Ctarget-feature=-exception-handling"], false),
            (gnu, &["--target=wasm32-wasip1", "-Cpanic=unwind", "-Cpanic=abort"], true),
            (gnu, &["--target=wasm32-wasip1", "-Cpanic=unwind", "-Cpanic=immediate-abort"], true),
            (gnu, &["--target=wasm32-wasip1", "-Cpanic=immediate-abort", "--codegen=panic=unwind"], false),
            (msvc, &["-Ctarget-cpu=mvp", "-Ctarget-feature=-sign-ext"], true),
        ];
        for (host, flags, expect) in gate_cases { assert_eq!(keeps(host, flags), *expect, "{host} {flags:?}"); }
        assert!(mentions_wasm_exception_handling("-Cpanic=unwind -Ctarget-feature=+simd128,+exception-handling")
            && mentions_wasm_exception_handling("rustflags = [\"-Ctarget-cpu=bleeding-edge\"]")
            && !mentions_wasm_exception_handling("-Cpanic=unwind -Ctarget-feature=-exception-handling"));
        let wasm_cases: &[(&[&str], bool)] = &[
            (&["-Ctarget-cpu=generic", "-Ctarget-feature=+simd128"], true), (&["-C", "target-feature=-simd128"], true),
            (&["-Ctarget-cpu=mvp"], false), (&["-C", "target-cpu=mvp"], false), (&["--codegen=target_cpu=mvp"], false),
            (&["-Ctarget-cpu=mvp", "-C", "target-cpu=generic"], true), (&["-Ctarget-cpu=lime1"], false),
            (&["-Ctarget-cpu=lime1", "-Ctarget-feature=+bulk-memory,+reference-types"], true), (&["-C", "target-cpu=native"], false),
            (&["-Ctarget-feature=-bulk-memory,+bulk-memory"], true), (&["-Ctarget-feature=+bulk-memory,-bulk-memory"], false),
        ];
        for (flags, expect) in wasm_cases { assert_eq!(wasm(flags), *expect, "{flags:?}"); }
        for f in ["bulk-memory", "bulk-memory-opt", "sign-ext", "nontrapping-fptoint", "mutable-globals", "multivalue"] {
            let (off, mid, on) = (format!("-Ctarget-feature=-{f}"), format!("target-feature=+simd128,-{f}"), format!("target_feature=+{f}"));
            assert!(!wasm(&[&off]) && !wasm(&["-C", &mid]) && wasm(&[&off, "--codegen", &on]), "{f}");
        }
    }

    #[test]
    fn wasm_panic_unwind_detection_matches_cargo_rustflags_precedence() {
        let tok_cases: &[(&[&str], bool)] = &[
            (&[""], false), (&["-C", "panic=abort"], false), (&["-Cpanic=immediate-abort"], false),
            (&["-C", "panic=unwind"], true), (&["-Cpanic=unwind"], true), (&["--codegen", "panic=unwind"], true),
            (&["--codegen=panic=unwind"], true), (&["-Cpanic=unwind", "-Cpanic=abort"], false),
            (&["-Cpanic=unwind", "-Cpanic=immediate-abort"], false), (&["-Cpanic=abort", "-Cpanic=unwind"], true),
        ];
        for (toks, expect) in tok_cases { assert_eq!(flags_select_panic_unwind(toks.iter().copied()), *expect); }
        let dir = store::test_dir("wasm-panic-unwind");
        let (cargo_home, proj) = (dir.join("cargo-home"), dir.join("proj"));
        fs::create_dir_all(&cargo_home).unwrap();
        fs::create_dir_all(proj.join(".cargo")).unwrap();
        let (wasm, native) = (argv(&["wasm32-unknown-unknown"]), argv(&["aarch64-apple-darwin"]));
        let check = |overrides: &[&str], targets: &[String], vars: &[(&str, &str)]| {
            let home_s = cargo_home.to_string_lossy().into_owned();
            wasm_panic_unwind_with(&proj, &argv(overrides), targets, |n| {
                if n == "CARGO_HOME" { Some(home_s.clone()) } else { vars.iter().find(|(k, _)| *k == n).map(|(_, v)| (*v).to_string()) }
            })
        };
        assert!(!check(&[], &wasm, &[]) && !check(&[], &native, &[("RUSTFLAGS", "-Cpanic=unwind")]));
        let cases: &[(&[&str], &[(&str, &str)], bool)] = &[
            (&[], &[("RUSTFLAGS", "-C panic=unwind")], true), (&[], &[("RUSTFLAGS", "-C panic=unwind -C panic=abort")], false),
            (&[], &[("CARGO_ENCODED_RUSTFLAGS", "-C\x1fpanic=unwind")], true),
            (&[], &[("CARGO_ENCODED_RUSTFLAGS", ""), ("RUSTFLAGS", "-Cpanic=unwind")], false),
            (&[], &[("CARGO_BUILD_RUSTFLAGS", "-Cpanic=unwind")], true),
            (&[], &[("CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS", "-Cpanic=unwind")], true),
            (&[], &[("CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS", "-Cpanic=unwind")], false),
            (&[], &[("CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS", "-Ctarget-feature=+simd128"), ("CARGO_BUILD_RUSTFLAGS", "-Cpanic=unwind")], false),
            (&["build.rustflags=[\"-C\", \"panic=unwind\"]"], &[], true),
            (&["target.wasm32-unknown-unknown.rustflags=\"-C panic=unwind\""], &[], true),
            (&["target.aarch64-apple-darwin.rustflags=[\"-Cpanic=unwind\"]"], &[], false),
        ];
        for (ov, vars, expect) in cases { assert_eq!(check(ov, &wasm, vars), *expect, "{ov:?} {vars:?}"); }
        fs::write(proj.join(".cargo/config.toml"), "[target.aarch64-apple-darwin]\nrustflags = [\"-Cpanic=unwind\"]\n").unwrap();
        assert!(!check(&[], &wasm, &[]));
        fs::write(proj.join(".cargo/config.toml"), "[target.wasm32-unknown-unknown]\nrustflags = [\"-C\", \"panic=unwind\"]\n").unwrap();
        assert!(check(&[], &wasm, &[]) && !check(&[], &wasm, &[("RUSTFLAGS", "")]) && !check(&["target.wasm32-unknown-unknown.rustflags=[\"-Cpanic=abort\"]"], &wasm, &[]));
        fs::write(proj.join(".cargo/config.toml"), "[target.'cfg(target_arch = \"wasm32\")']\nrustflags = [\"-Cpanic=unwind\"]\n").unwrap();
        assert!(check(&[], &wasm, &[]));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn frontend_threads_and_scope() {
        for (threads, asked, broken, want) in [
            (4, false, false, Some(4)), (4, false, true, Some(1)), (1, false, true, Some(1)),
            (6, true, true, Some(6)), (1, true, true, None), (1, true, false, None), (1, false, false, None),
        ] {
            assert_eq!(frontend_threads(threads, asked, broken), want);
        }
        let warning = broken_warning("the Forge plugin is missing");
        assert!(warning.contains("forge doctor") && warning.contains("forge setup") && !warning.contains('\n'));
        let home_reason = missing_plugin_reason_with(None, true);
        assert!(home_reason.contains("the Forge plugin is missing") && home_reason.contains("FORGE_HOME") && home_reason.contains("FORGE_STORE"));
        assert_eq!(missing_plugin_reason_with(None, false), "the Forge plugin is missing");
        assert_eq!(missing_plugin_reason_with(Some(Path::new("/nowhere")), true), "the Forge plugin is missing");

        assert_eq!(frontend_threads_scope(true, false, false), ThreadsScope::Every);
        assert_eq!(frontend_threads_scope(false, true, false), ThreadsScope::Forge);
        assert_eq!(frontend_threads_scope(false, false, false), ThreadsScope::None);
        for nightly in [false, true] {
            for boot in [false, true] {
                assert_eq!(frontend_threads_scope(nightly, boot, true), ThreadsScope::None);
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_rustc_without_the_parallel_frontend_keeps_one_thread() {
        let dir = store::test_dir("threads-probe");
        let rustc = |name: &str, body: &str| { let p = dir.join(name); write_exec(&p, &format!("#!/bin/sh\n{body}\n")); p };
        let quiet = rustc("quiet", r#"[ "$RUSTC_BOOTSTRAP" = 1 ] && [ "$1" = -Zthreads=2 ] && [ "$(cat)" = "" ] && [ -z "${MAKEFLAGS:-}${MFLAGS:-}${CARGO_MAKEFLAGS:-}${RUSTC_LOG:-}" ] || exit 1"#);
        let refuses = rustc("refuses", "echo 'error: the option `Z` is only accepted on the nightly compiler' >&2; exit 1");
        let warns = rustc("warns", "echo 'warning: -Zthreads has no effect: this rustc has no parallel frontend' >&2");
        let transient = rustc("transient", "echo 'warning: failed to connect to jobserver: bad file descriptor' >&2");
        let killed = rustc("killed", "kill -9 $$");
        let hangs = rustc("hangs", "exec sleep 30");
        let missing = dir.join("missing");
        let second = Duration::from_secs(10);
        for (path, want) in [(&quiet, Some(true)), (&refuses, Some(false)), (&warns, Some(false)), (&transient, None), (&killed, None), (&missing, None)] {
            assert_eq!(probe_parallel_frontend(path, second), want, "{}", path.display());
        }
        let started = Instant::now();
        assert!(probe_parallel_frontend(&hangs, Duration::from_millis(200)).is_none() && started.elapsed() < Duration::from_secs(10));

        let cache = dir.join("cache/rustc-threads-x");
        assert!(!remembered_answer(&cache, || None) && !cache.exists());
        assert!(remembered_answer(&cache, || Some(true)) && fs::read_to_string(&cache).unwrap() == "1");
        assert!(remembered_answer(&cache, || panic!("asked again")));
        fs::write(&cache, "0").unwrap();
        assert!(!remembered_answer(&cache, || panic!("asked again")));
        fs::write(&cache, "").unwrap();
        assert!(!remembered_answer(&cache, || Some(false)) && fs::read_to_string(&cache).unwrap() == "0");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn explicit_rustflags_frontend_threads_and_label() {
        for (s, want) in [
            ("-C opt-level=1 -Zunstable-options", None), ("-Zunstable-options --jobs-frontend=16", Some(ExplicitFrontendThreads::Count(16))),
            ("-Zunstable-options --jobs-frontend 12", Some(ExplicitFrontendThreads::Count(12))), ("-Zthreads=8", Some(ExplicitFrontendThreads::Count(8))),
            ("-Z threads=6", Some(ExplicitFrontendThreads::Count(6))), ("--jobs-frontend=1", Some(ExplicitFrontendThreads::Count(1))),
            ("-Zthreads=0", Some(ExplicitFrontendThreads::Passthrough)), ("--jobs-frontend=0", Some(ExplicitFrontendThreads::Passthrough)),
            ("-Zthreads=4 --jobs-frontend=16", Some(ExplicitFrontendThreads::Count(16))), ("--jobs-frontend=16 -Zthreads=2", Some(ExplicitFrontendThreads::Count(2))),
        ] { assert_eq!(rustflags_frontend_threads(s.split_whitespace()), want, "{s}"); }
        for (b, e, l) in [
            (Some(2), None, "2"), (None, None, "1"), (Some(2), Some(ExplicitFrontendThreads::Count(16)), "16"),
            (Some(2), Some(ExplicitFrontendThreads::Count(1)), "1"), (Some(2), Some(ExplicitFrontendThreads::Passthrough), "user"),
        ] { assert_eq!(verbose_frontend_threads_label(b, e), l); }

        let dir = store::test_dir("explicit-frontend-threads");
        let proj = dir.join("proj");
        fs::create_dir_all(proj.join(".cargo")).unwrap();
        let (host, none_env, cfg_path) = ("x86_64-pc-windows-msvc", |_: &str| None, proj.join(".cargo/config.toml"));
        let dev_cfg = vec![(cfg_path.clone(), "[profile.dev]\nrustflags = [\"-Zunstable-options\", \"--jobs-frontend=16\"]\n".to_string())];
        let target_cfg = vec![(cfg_path, "[target.x86_64-pc-windows-msvc]\nrustflags = [\"-Zunstable-options\", \"--jobs-frontend=16\"]\n[target.aarch64-apple-darwin]\nrustflags = [\"-Zthreads=4\"]\n".to_string())];
        assert_eq!(explicit_rustflags_frontend_threads_with(&proj, Some("build"), &[], &[], &dev_cfg, "dev", None, &[], host, none_env), Some(ExplicitFrontendThreads::Count(16)));
        assert_eq!(explicit_rustflags_frontend_threads_with(&proj, Some("build"), &[], &[], &dev_cfg, "release", None, &[], host, none_env), None);
        assert_eq!(explicit_rustflags_frontend_threads_with(&proj, Some("build"), &[], &[], &target_cfg, "dev", None, &[], host, none_env), Some(ExplicitFrontendThreads::Count(16)));
        assert_eq!(explicit_rustflags_frontend_threads_with(&proj, Some("build"), &[], &[], &target_cfg, "dev", None, &[], "x86_64-unknown-linux-gnu", none_env), None);
        let env = |n: &str| match n { "CARGO_ENCODED_RUSTFLAGS" => Some("-Zunstable-options\x1f--jobs-frontend=10".into()), "RUSTFLAGS" => Some("-Zthreads=3".into()), _ => None };
        assert_eq!(explicit_rustflags_frontend_threads_with(&proj, Some("build"), &[], &[], &target_cfg, "dev", None, &[], host, env), Some(ExplicitFrontendThreads::Count(10)));
        let manifest_flags = argv(&["-Zunstable-options", "--jobs-frontend=14"]);
        assert_eq!(explicit_rustflags_frontend_threads_with(&proj, Some("build"), &[], &[], &[], "dev", Some(&manifest_flags), &[], host, |n| (n == "RUSTFLAGS").then(|| "-Zthreads=2".into())), Some(ExplicitFrontendThreads::Count(14)));
        assert_eq!(explicit_rustflags_frontend_threads_with(&proj, Some("rustc"), &argv(&["rustc", "--", "--jobs-frontend=12"]), &[], &dev_cfg, "dev", None, &[], host, none_env), Some(ExplicitFrontendThreads::Count(12)));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn forge_trace_turbo_and_lazy_time_log() {
        let os = |s: &'static str| Some(OsStr::new(s));
        assert!(!trace_enables(None, "front"));
        for off in ["", "0", "false", "wrapper", "front_extra", "none"] { assert!(!trace_enables(os(off), "front")); }
        for on in ["front", "FRONT", "all", "ALL", "1", "wrapper,front", "wrapper, front ,other"] { assert!(trace_enables(os(on), "front")); }
        let mut disabled = FrontTrace::from_var(os("wrapper"));
        disabled.enter(FrontSpan::ArgsAndAlias);
        assert!(disabled.0.is_none() && disabled.format_summary().is_none());

        let mut enabled = FrontTrace::from_var(os("front"));
        for span in [
            FrontSpan::ArgsAndAlias, FrontSpan::StoreAndToolchain, FrontSpan::PowerAndSession, FrontSpan::ChooseBackend,
            FrontSpan::ManifestAndProfile, FrontSpan::FpInvalidate, FrontSpan::ColdAndFrontend, FrontSpan::SchedulerStart,
            FrontSpan::CargoWait, FrontSpan::PostCargo,
        ] { enabled.enter(span); }
        let summary = enabled.format_summary().unwrap();
        enabled.disarm();
        assert!(summary.starts_with("forge: trace front (ms):\n"));
        for name in ["args_and_alias", "store_and_toolchain", "power_and_session", "choose_backend", "manifest_and_profile", "fp_invalidate", "cold_and_frontend", "scheduler_start", "cargo_wait", "post_cargo", "total"] {
            let line = summary.lines().find(|l| l.trim_start().starts_with(name)).unwrap();
            assert_eq!(line.strip_suffix(" ms").unwrap().rsplit_once(' ').unwrap().1.split_once('.').unwrap().1.len(), 2, "{line}");
        }
        for scope in ConfigScope::ALL {
            let base = compilation_config(scope, std::iter::empty(), std::iter::empty());
            for (var, val) in [
                (FORGE_TRACE_ENV, "front,wrapper"), (crate::noop_seal::FORGE_FAST_NOOP_ENV, "1"), (crate::noop_seal::FORGE_FAST_NOOP_ENV, "shadow"),
                (FORGE_TURBO_ENV, "true"), (FORGE_CGU_CACHE_ENV, "1"), (FORGE_CGU_CACHE_ENV, "verify"),
            ] {
                assert_eq!(base, compilation_config(scope, [(OsString::from(var), OsString::from(val))].into_iter(), std::iter::empty()));
            }
        }
        for truthy in ["1", "true", "TRUE", " True ", "yes", "on"] { assert_eq!(parse_turbo_var(os(truthy)), (true, None)); }
        for falsy in ["0", "false", "FALSE", "no", "off", "", "   "] { assert_eq!(parse_turbo_var(os(falsy)), (false, None)); }
        assert_eq!(parse_turbo_var(None), (false, None));
        let (on, warn) = parse_turbo_var(os("ludicrous"));
        assert!(!on && warn.as_deref().is_some_and(|w| w.contains("ludicrous") && w.contains("FORGE_TURBO")));
        for (raw, turbo, want) in [
            (None, false, (CguCacheSetting::Off, SettingSource::Default)), (None, true, (CguCacheSetting::On, SettingSource::Turbo)),
            (os(""), true, (CguCacheSetting::On, SettingSource::Turbo)), (os("0"), true, (CguCacheSetting::Off, SettingSource::ExplicitEnv)),
            (os("false"), true, (CguCacheSetting::Off, SettingSource::ExplicitEnv)), (os("verify"), true, (CguCacheSetting::Verify, SettingSource::ExplicitEnv)),
            (os("1"), false, (CguCacheSetting::On, SettingSource::ExplicitEnv)),
        ] { assert_eq!(resolve_cgu_cache_setting(raw, turbo), want); }
        let s_on = resolve_turbo_status(os("true"), None, None);
        assert!(s_on.enabled && s_on.warning.is_none() && s_on.fast_noop == crate::noop_seal::Mode::Enforce && !s_on.fast_noop_explicit && s_on.cgu_cache == CguCacheSetting::On && !s_on.cgu_cache_explicit);
        let s_ov = resolve_turbo_status(os("1"), os("0"), os("verify"));
        assert!(s_ov.enabled && s_ov.fast_noop == crate::noop_seal::Mode::Off && s_ov.fast_noop_explicit && s_ov.cgu_cache == CguCacheSetting::Verify && s_ov.cgu_cache_explicit);

        let plain = vec![(PathBuf::from(".cargo/config.toml"), "[build]\njobs = 8\n".to_string())];
        assert!(!time_log_needed(false, &[], &plain) && time_log_needed(true, &[], &plain));
        assert!(time_log_needed(false, &["env.FORGE_TIME=\"1\"".into()], &plain) && time_log_needed(false, &["extra.toml".into()], &plain));
        assert!(time_log_needed(false, &[], &[(PathBuf::from(".cargo/config.toml"), "[env]\nFORGE_TIME = \"1\"\n".into())]));
        assert!(time_log_needed(false, &[], &[(PathBuf::from(".cargo/config.toml"), "include = \"other.toml\"\n".into())]));
    }

    #[test]
    fn linker_settings_and_sanitization() {
        use crate::wrapper::LinkerPreference;
        for host in ["x86_64-pc-windows-msvc", "aarch64-pc-windows-msvc"] {
            assert_eq!((resolve_keep_host_linker(host, None), resolve_keep_host_linker(host, Some("auto")), resolve_keep_host_linker(host, Some("keep"))),
                ((false, None), (false, None), (true, None)));
            let (keep, warn) = resolve_keep_host_linker(host, Some("radlink"));
            assert!(!keep && warn.is_some_and(|w| w.contains("FORGE_HOST_LINKER value `radlink`")));
        }
        for host in ["x86_64-pc-windows-gnu", "x86_64-unknown-linux-gnu", "aarch64-apple-darwin"] {
            for raw in ["keep", "radlink"] { assert_eq!(resolve_keep_host_linker(host, Some(raw)), (false, None)); }
        }
        let (v1_89, v1_90, v1_90b, v1_100, v2_0) = (
            "rustc 1.89.0\nrelease: 1.89.0\n", "rustc 1.90.0\nrelease: 1.90.0\n",
            "rustc 1.90.0-beta.1\nrelease: 1.90.0-beta.1\n", "rustc 1.100.1\nrelease: 1.100.1\n", "rustc 2.0.0\nrelease: 2.0.0\n",
        );
        for host in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu", "aarch64-apple-darwin"] { assert_eq!(linux_gnu_no_lld_env(host, v1_100, false), None); }
        for host in ["aarch64-apple-darwin", "x86_64-apple-darwin", "x86_64-pc-windows-msvc", "x86_64-unknown-linux-musl", "aarch64-unknown-linux-musl"] { assert_eq!(linux_gnu_no_lld_env(host, v1_100, true), None); }
        assert_eq!((linux_gnu_no_lld_env("aarch64-unknown-linux-gnu", v1_100, true), linux_gnu_no_lld_env("x86_64-unknown-linux-gnu", v1_89, true), linux_gnu_no_lld_env("x86_64-unknown-linux-gnu", "rustc unknown\n", true)),
            (Some("1"), Some("1"), Some("1")));
        for v in [v1_90, v1_90b, v1_100, v2_0] { assert_eq!(linux_gnu_no_lld_env("x86_64-unknown-linux-gnu", v, true), Some("disable-rustc")); }

        for (raw, want) in [("auto", Some(LinkerPreference::Auto)), ("WILD", Some(LinkerPreference::Wild)), (" Mold ", Some(LinkerPreference::Mold)), ("lld", Some(LinkerPreference::Lld)), ("SYSTEM", Some(LinkerPreference::System)), ("gold", None)] {
            assert_eq!(LinkerPreference::parse(raw), want);
        }
        for (env, no_lld, cfg, turbo, want_pref, want_src, expect_warn) in [
            (Some("wild"), true, Some("mold"), true, Some(LinkerPreference::Wild), LinkerSource::EnvForgeLinker, false),
            (None, true, Some("auto"), true, Some(LinkerPreference::System), LinkerSource::EnvForgeNoLld, false),
            (None, false, Some("mold"), true, Some(LinkerPreference::Mold), LinkerSource::Config, false),
            (None, false, None, true, Some(LinkerPreference::Auto), LinkerSource::Turbo, false),
            (None, false, None, false, None, LinkerSource::Default, false),
            (Some("bogus"), true, Some("wild"), false, Some(LinkerPreference::System), LinkerSource::EnvForgeNoLld, true),
            (Some("bogus"), false, Some("wild"), false, Some(LinkerPreference::Wild), LinkerSource::Config, true),
            (Some("bogus"), false, None, true, Some(LinkerPreference::Auto), LinkerSource::Turbo, true),
            (Some("bogus"), false, None, false, None, LinkerSource::Default, true),
        ] {
            let (pref, warn, src) = resolve_linker_setting(env, no_lld, Ok(cfg.map(str::to_owned)), turbo);
            assert_eq!((pref, src, warn.as_deref().is_some_and(|w| w.contains("bogus"))), (want_pref, want_src, expect_warn));
        }
        assert_eq!((sanitize_linker_version("\n  Wild\tversion   0.4.0\r\nextra line\n"), sanitize_linker_version("   \n\t  "), sanitize_linker_version(&"a".repeat(200)).unwrap().len()),
            (Some("Wild version 0.4.0".into()), None, 128));
    }

    #[cfg(unix)]
    #[test]
    fn resolve_build_linker_creates_atomic_shims_and_handles_hosts() {
        let dir = store::test_dir("front-linker-shim");
        let (home, bin_dir, empty_bin, sysroot) = (dir.join("forge-home"), dir.join("bin"), dir.join("empty-bin"), dir.join("sysroot"));
        for d in [&bin_dir, &empty_bin] { fs::create_dir_all(d).unwrap(); }
        let make_script = |name: &str, out: &str| { let p = bin_dir.join(name); write_exec(&p, &format!("#!/bin/sh\necho '{out}'\n")); fs::canonicalize(&p).unwrap() };
        let mold_bin = make_script("mold", "mold 2.34.1 (compatible with GNU ld)");
        let (v1_90, v1_89) = ("rustc 1.90.0\nrelease: 1.90.0\n", "rustc 1.89.0\nrelease: 1.89.0\n");
        let run = |host, ver, path: &Path, env, no_lld, cfg: Option<&str>, turbo| {
            resolve_build_linker_with(host, ver, Some(&sysroot), &home, Some(path.as_os_str()), env, no_lld, Ok(cfg.map(str::to_owned)), turbo, true)
        };

        let r = run("x86_64-unknown-linux-gnu", v1_90, &bin_dir, Some("auto"), false, None, false);
        assert_eq!((r.active_kind, r.warning.as_deref(), r.version.as_deref(), r.path.as_deref()),
            ("mold", None, Some("mold 2.34.1 (compatible with GNU ld)"), Some(mold_bin.as_path())));
        match crate::wrapper::ForgeLinker::parse_env(r.env_linker.as_deref().unwrap()).unwrap() {
            crate::wrapper::ForgeLinker::External { kind, shim_dir, version, disable_rustc_lld } => {
                assert!(kind == crate::wrapper::ExternalLinkerKind::Mold && disable_rustc_lld && fs::read_link(shim_dir.join("ld")).unwrap() == mold_bin);
                let _ = fs::remove_file(shim_dir.join("ld"));
                std::os::unix::fs::symlink("/nonexistent/old-ld", shim_dir.join("ld")).unwrap();
                assert!(ensure_linker_shim(&home, kind, &mold_bin, &version).unwrap() == shim_dir && fs::read_link(shim_dir.join("ld")).unwrap() == mold_bin);
            }
            other => panic!("expected External mold, got {other:?}"),
        }
        let wild_bin = make_script("wild", "Wild version 0.4.0");
        let r_wild = run("x86_64-unknown-linux-gnu", v1_89, &bin_dir, Some("auto"), false, None, false);
        assert_eq!((r_wild.active_kind, r_wild.path.as_deref()), ("wild", Some(wild_bin.as_path())));
        assert!(matches!(crate::wrapper::ForgeLinker::parse_env(r_wild.env_linker.as_deref().unwrap()).unwrap(),
            crate::wrapper::ForgeLinker::External { kind: crate::wrapper::ExternalLinkerKind::Wild, disable_rustc_lld: false, .. }));

        for (path, env, no_lld, cfg, turbo, kind, src, no_lld_env, warn_sub) in [
            (&empty_bin, Some("auto"), false, None, false, "lld", LinkerSource::EnvForgeLinker, None, None),
            (&bin_dir, None, false, None, true, "wild", LinkerSource::Turbo, None, None),
            (&bin_dir, None, false, Some("lld"), true, "lld", LinkerSource::Config, None, None),
            (&bin_dir, None, true, None, true, "system", LinkerSource::EnvForgeNoLld, Some("disable-rustc"), None),
            (&empty_bin, Some("wild"), false, None, false, "lld", LinkerSource::EnvForgeLinker, None, Some("falling back to rust-lld")),
            (&bin_dir, Some("system"), false, None, false, "system", LinkerSource::EnvForgeLinker, Some("disable-rustc"), None),
        ] {
            let r = run("x86_64-unknown-linux-gnu", v1_90, path, env, no_lld, cfg, turbo);
            assert_eq!((r.active_kind, r.source, r.env_no_lld), (kind, src, no_lld_env));
            assert_eq!(r.warning.as_deref().map(|w| warn_sub.is_some_and(|s| w.contains(s))), warn_sub.map(|_| true));
        }

        assert_eq!(crate::wrapper::ForgeLinker::parse_env("system"), Some(crate::wrapper::ForgeLinker::System { disable_rustc_lld: false }));
        for turbo in [false, true] {
            for (env, no_lld, cfg, want_env, want_kind) in [
                (Some("system"), false, Some("lld"), Some("system"), "link.exe"), (None, true, None, Some("system"), "link.exe"),
                (None, false, Some("system"), Some("system"), "link.exe"), (None, false, None, None, "link.exe"),
                (Some("auto"), true, Some("system"), None, "link.exe"), (Some("lld"), true, Some("system"), Some("lld"), "lld"),
            ] {
                let r = run("x86_64-pc-windows-msvc", v1_90, &bin_dir, env, no_lld, cfg, turbo);
                assert_eq!((r.env_no_lld, r.warning, r.env_linker.as_deref(), r.active_kind), (None, None, want_env, want_kind));
            }
        }
        for (env, turbo, warn_sub) in [(Some("auto"), false, None), (None, true, None), (Some("wild"), false, Some("only supported on Linux GNU"))] {
            let r = run("aarch64-apple-darwin", v1_90, &bin_dir, env, false, None, turbo);
            assert_eq!((r.active_kind, r.env_linker, r.warning.as_deref().map(|w| warn_sub.is_some_and(|s| w.contains(s)))), ("ld-prime", None, warn_sub.map(|_| true)));
        }
        let rel = std::env::join_paths([Path::new("."), Path::new("relative-bin"), Path::new("")]).unwrap();
        let mixed = std::env::join_paths([Path::new("."), bin_dir.as_path()]).unwrap();
        assert_eq!((find_executable_on_path(Some(rel.as_os_str()), "wild"), find_executable_on_path(Some(mixed.as_os_str()), "wild")), (None, Some(wild_bin)));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn compilation_config_scopes_overrides_and_cross_moves() {
        let key = |scope, pairs: &[(&str, &str)]| compilation_config(scope, pairs.iter().map(|(k, v)| (OsString::from(k), OsString::from(v))), std::iter::empty());
        let base = [("__FORGE_BACKEND_ID", "forge:old"), ("FORGE_LTO", "auto")];
        assert_eq!(key(ConfigScope::Target, &base), key(ConfigScope::Target, &[base[1], base[0]]));
        assert_eq!(key(ConfigScope::Target, &base), "ce95a3b88e4b188056a04f4bbbea7238b633b0a5c89090479434e9a0dea4dbe9");
        assert_ne!(key(ConfigScope::Target, &base), key(ConfigScope::Target, &[("FORGE_LTO", "auto")]));

        let scoped = [("__FORGE_BACKEND_ID", "forge:old"), ("__FORGE_UNWIND", "1"), ("FORGE_LTO", "auto")];
        assert_eq!(ConfigScope::ALL.iter().map(|&s| key(s, &scoped)).collect::<HashSet<_>>().len(), ConfigScope::ALL.len());
        // Ignored front-end/scheduler/timing toggles change no scope.
        for ignored in [
            ("FORGE_HOME", "/elsewhere"), ("FORGE_STORE", "/store"), ("FORGE_VERBOSE", "1"), ("FORGE_NATIVE_CACHE", "0"),
            ("FORGE_HOST_MACROS", "1"), ("FORGE_NO_LLD", "1"), ("FORGE_HOST_LINKER", "keep"), ("FORGE_LINKER", "wild"),
            ("FORGE_DEV_DYLIB", "1"), ("FORGE_NO_LLVM_FALLBACK", "1"), ("FORGE_PGO_GEN_OUT", "/prof"),
            ("__FORGE_THREADS", "4"), ("__FORGE_LLVM_THREADS", "4"), ("__FORGE_ADAPTIVE_THREADS", "1"),
            ("__FORGE_SYSROOT", "/sysroot"), ("__FORGE_FRESH_PROFILE", "1"), ("FORGE_THREADS", "4"),
            ("FORGE_POWER", "eco"), ("FORGE_JOBS", "2"), ("FORGE_SCHEDULER", "0"), ("FORGE_SCHEDULER_MEM", "0"),
            ("FORGE_MAX_MEMORY", "4G"), ("FORGE_SINGLE_FLIGHT", "0"), ("FORGE_CODEGEN_THREADS", "2"),
            ("FORGE_TIME", "1"), ("__FORGE_TIME_LOG", "/tmp/forge-session-0/time.log"),
        ] {
            assert_eq!(key(ConfigScope::Target, &scoped), key(ConfigScope::Target, &[scoped[0], scoped[1], scoped[2], ignored]), "{ignored:?}");
        }
        // Target-only codegen settings vs Target+Host settings vs All-scope settings.
        for extra in [
            ("__FORGE_BACKEND_ID", "forge:new"), ("__FORGE_EAGER_CRATES", "syn"), ("__FORGE_NO_LLVM_FALLBACK", "1"),
            ("__FORGE_DEV_DYLIB", "1"), ("FORGE_LTO", "0"), ("FORGE_LAZY_LIBS", "0"), ("FORGE_OPT", "0"),
            ("FORGE_PGO_GEN", "/prof"), ("__FORGE_PGO_USE_ID", "0123456789abcdef"),
        ] {
            let with = [scoped[0], scoped[1], scoped[2], extra];
            assert!(key(ConfigScope::Target, &scoped) != key(ConfigScope::Target, &with)
                && key(ConfigScope::Host, &scoped) == key(ConfigScope::Host, &with)
                && key(ConfigScope::Check, &scoped) == key(ConfigScope::Check, &with), "{extra:?}");
        }
        for extra in [
            ("__FORGE_UNWIND", ""), ("__FORGE_CROSS", "1"), ("__FORGE_HOST_MACROS", "1"),
            ("__FORGE_HOST_MACROS", "1-0123456789abcdef"), ("__FORGE_NO_LLD", "1"), ("__FORGE_NO_LLD", "disable-rustc"),
            ("__FORGE_HOST_LINKER", "keep"), ("__FORGE_LINKER", "wild\t/shim\tWild 0.4"), ("__FORGE_LINKER", "lld"),
        ] {
            let with = [scoped[0], scoped[1], scoped[2], extra];
            assert!(key(ConfigScope::Target, &scoped) != key(ConfigScope::Target, &with)
                && key(ConfigScope::Host, &scoped) != key(ConfigScope::Host, &with)
                && key(ConfigScope::Check, &scoped) == key(ConfigScope::Check, &with), "{extra:?}");
        }
        assert_ne!(key(ConfigScope::Host, &[scoped[0], scoped[1], scoped[2], ("__FORGE_HOST_MACROS", "1")]),
            key(ConfigScope::Host, &[scoped[0], scoped[1], scoped[2], ("__FORGE_HOST_MACROS", "1-0123456789abcdef")]));
        for extra in [("__FORGE_RELOCATE", "1"), ("MACOSX_DEPLOYMENT_TARGET", "15.0")] {
            for scope in ConfigScope::ALL { assert_ne!(key(scope, &scoped), key(scope, &[scoped[0], scoped[1], scoped[2], extra])); }
        }
        let build = [("__FORGE_BACKEND_ID", "forge:old"), ("__FORGE_UNWIND", "1"), ("__FORGE_RELOCATE", "1"), ("FORGE_LTO", "auto"), ("FORGE_LAZY_LIBS", "0")];
        let check = [("__FORGE_UNWIND", "1"), ("__FORGE_RELOCATE", "1")];
        assert!(key(ConfigScope::Host, &build) == key(ConfigScope::Host, &check)
            && key(ConfigScope::Check, &build) == key(ConfigScope::Check, &check)
            && key(ConfigScope::Target, &build) != key(ConfigScope::Target, &check));

        // Overrides, removals, `cross_moves`, `set_config_ids`, and `keep_native_code`.
        let to_os = |pairs: &[(&str, &str)]| pairs.iter().map(|(k, v)| (OsString::from(k), OsString::from(v))).collect::<Vec<_>>();
        let inherited = [("FORGE_LTO", "auto"), ("__FORGE_UNWIND", "1"), ("__FORGE_HOST_MACROS", "1"), ("FORGE_VERBOSE", "1"), ("MACOSX_DEPLOYMENT_TARGET", "14.0"), ("PATH", "inherited")];
        for scope in ConfigScope::ALL {
            let mut cmd = Command::new("cargo");
            cmd.env("FORGE_LTO", "0").env("MACOSX_DEPLOYMENT_TARGET", "15.0").env("PATH", "overridden").env_remove("__FORGE_UNWIND").env_remove("__FORGE_HOST_MACROS");
            let want = compilation_config(scope, to_os(&[("FORGE_LTO", "0"), ("MACOSX_DEPLOYMENT_TARGET", "15.0")]).into_iter(), std::iter::empty());
            assert_eq!(compilation_config(scope, to_os(&inherited).into_iter(), cmd.get_envs()), want);
            cmd.env("MACOSX_DEPLOYMENT_TARGET", "16.0");
            assert_ne!(compilation_config(scope, to_os(&inherited).into_iter(), cmd.get_envs()), want);
        }

        let with = |a: &[(&'static str, &'static str)], b: &[(&'static str, &'static str)]| [a, b].concat();
        let (unwind, abort) = ([("__FORGE_BACKEND_ID", "forge:x"), ("__FORGE_UNWIND", "1"), ("FORGE_LTO", "auto")], [("__FORGE_BACKEND_ID", "forge:x"), ("FORGE_LTO", "auto")]);
        let (on, cross) = ([("__FORGE_HOST_MACROS", "1")], [("__FORGE_CROSS", "1")]);
        assert_eq!(key(ConfigScope::Target, &with(&unwind, &on)), key(ConfigScope::Target, &with(&with(&unwind, &on), &cross)));
        assert_ne!(key(ConfigScope::Target, &unwind), key(ConfigScope::Target, &with(&unwind, &cross)));
        for opts in [&[][..], &on] {
            let (u, a) = (with(&unwind, opts), with(&abort, opts));
            assert!(key(ConfigScope::Host, &u) != key(ConfigScope::Host, &with(&u, &cross)) && key(ConfigScope::Check, &u) == key(ConfigScope::Check, &with(&u, &cross)));
            for scope in ConfigScope::ALL { assert_eq!(key(scope, &a), key(scope, &with(&a, &cross))); }
        }

        let mut cmd = Command::new("cargo");
        cmd.env("__FORGE_BACKEND_ID", "forge:one").env("__FORGE_UNWIND", "1");
        set_config_ids(&mut cmd);
        let id = |c: &Command, s: ConfigScope| effective_env(c, s.env()).unwrap();
        let first: Vec<_> = ConfigScope::ALL.iter().map(|&s| id(&cmd, s)).collect();
        cmd.env("FORGE_LAZY_LIBS", "0");
        set_config_ids(&mut cmd);
        assert!(id(&cmd, ConfigScope::Target) != first[0] && id(&cmd, ConfigScope::Host) == first[1] && id(&cmd, ConfigScope::Check) == first[2]);

        let mut c = Command::new("cargo");
        c.env_remove("FORGE_LTO").env_remove("FORGE_LAZY_LIBS");
        keep_native_code(&mut c);
        assert_eq!(effective_env(&c, "FORGE_LAZY_LIBS"), None);
        c.env("FORGE_LTO", "1");
        keep_native_code(&mut c);
        assert_eq!(effective_env(&c, "FORGE_LAZY_LIBS"), None);
        c.env("FORGE_LTO", "auto");
        keep_native_code(&mut c);
        assert_eq!(effective_env(&c, "FORGE_LAZY_LIBS").as_deref(), Some(OsStr::new("0")));
        let mut c = Command::new("cargo");
        c.env("FORGE_LTO", "1").env("FORGE_LAZY_LIBS", "1");
        keep_native_code(&mut c);
        assert_eq!(effective_env(&c, "FORGE_LAZY_LIBS").as_deref(), Some(OsStr::new("0")));
        c.env_remove("FORGE_LTO");
        assert_eq!(effective_env(&c, "FORGE_LTO"), None);
    }

    #[test]
    fn profile_settings_inheritance_and_eager_packages() {
        let mut text = String::from("\
            [profile.release]\npanic = 'abort'\nlto = 'thin'\n\
            [profile.ci]\ninherits = 'release'\nlto = false\n\
            [profile.ship]\ninherits = 'release'\n\
            [profile.dev]\npanic = 'unwind'\nlto = 'off'\n\
            [profile.fast]\ninherits = 'dev'\npanic = 'abort'\nopt-level = 's'\n\
            [profile.slow]\ninherits = 'fast'\nopt-level = 0\n\
            [profile.from-test]\ninherits = 'test'\n\
            [profile.from-bench]\ninherits = 'bench'\n\
            [profile.cycle]\ninherits = 'cycle'\n\
            [profile.release.package]\nsyn = { opt-level = 3 }\n'proc-macro2@1.0.86' = { opt-level = 's' }\n\
            'quote:1.0.35' = { opt-level = 2 }\n\
            'registry+https://github.com/rust-lang/crates.io-index#serde@1.0' = { opt-level = 3 }\n\
            'path+file:///tmp/ws/my-pkg#0.1.0' = { opt-level = 1 }\n\
            'git+https://github.com/org/git-dep?rev=abc#0.2.0' = { opt-level = 2 }\n\
            zero_int = { opt-level = 0 }\nzero_str = { opt-level = '0' }\ndebug_only = { debug = true }\n\
            [profile.child]\ninherits = 'release'\n\
            [profile.child.package]\nsyn = { opt-level = 0 }\nextra = { opt-level = 'z' }\n\
            [profile.all_opt]\ninherits = 'release'\n[profile.all_opt.package.'*']\nopt-level = 3\n\
            [profile.all_reset]\ninherits = 'all_opt'\n[profile.all_reset.package.'*']\nopt-level = 0\n");
        let mut parent = "from-bench".to_owned();
        for i in 0..10 { text.push_str(&format!("[profile.step-{i}]\ninherits = '{parent}'\n")); parent = format!("step-{i}"); }
        let manifest = toml_edit::Document::parse(text).unwrap();
        for (name, panic, lto, release, opt) in [
            ("release", Some("abort"), Some("thin"), true, None), ("ci", Some("abort"), Some("false"), true, None),
            ("ship", Some("abort"), Some("thin"), true, None), ("dev", Some("unwind"), Some("off"), false, None),
            ("fast", Some("abort"), Some("off"), false, Some(true)), ("slow", Some("abort"), Some("off"), false, Some(false)),
            ("bench", Some("abort"), Some("thin"), true, None), ("test", Some("unwind"), Some("off"), false, None),
            ("from-test", Some("unwind"), Some("off"), false, None), ("from-bench", Some("abort"), Some("thin"), true, None),
            ("step-9", Some("abort"), Some("thin"), true, None), ("cycle", None, None, false, None), ("unknown", None, None, false, None),
        ] {
            let p = profile_settings(Some(&manifest), name);
            assert_eq!((p.panic, p.lto, p.release, p.optimized), (panic, lto, release, opt), "{name}");
        }
        let (rel, child) = (profile_settings(Some(&manifest), "release"), profile_settings(Some(&manifest), "child"));
        assert!(!rel.eager_all && rel.eager_crates == ["git-dep", "my-pkg", "proc-macro2", "quote", "serde", "syn"]);
        assert!(!child.eager_all && child.eager_crates == ["extra", "git-dep", "my-pkg", "proc-macro2", "quote", "serde"]);
        assert!(profile_settings(Some(&manifest), "all_opt").eager_all && !profile_settings(Some(&manifest), "all_reset").eager_all);
    }

    #[test]
    fn lto_plan_and_cargo_overrides() {
        let manifest = toml_edit::Document::parse(
            "[profile.foo]\ninherits = 'release'\n[profile.release-lto]\ninherits = 'release'\nlto = 'thin'\npanic = 'abort'\n[profile.my-release]\ninherits = 'release-lto'\n",
        ).unwrap();
        for (name, mode, panic) in [("foo", "auto", None), ("release-lto", "1", Some("abort")), ("my-release", "1", Some("abort"))] {
            let profile = profile_settings(Some(&manifest), name);
            assert!(profile.release && profile.panic == panic);
            let plan = plan_forge_lto(profile.release, true, profile.lto, None);
            assert_eq!(plan.forge_lto, Some(Some(mode)));
            let var = format!("CARGO_PROFILE_{}_LTO", name.to_uppercase().replace('-', "_"));
            let mut cmd = Command::new("cargo");
            let parsed = parse(&format!("--offline run --profile {name} arg -- --flag"));
            let mut args = parsed.cargo.clone();
            plan.apply_cargo_lto(&mut cmd, &mut args, &parsed, &var);
            if name == "foo" {
                assert_eq!((effective_env(&cmd, &var).as_deref(), &args), (Some(OsStr::new("false")), &parsed.cargo));
            } else {
                let cfg = format!("--config=profile.'{name}'.lto=false");
                assert_eq!(effective_env(&cmd, &var), None);
                assert_eq!(args, ["--offline", "run", &cfg, "--profile", name, "arg", "--", "--flag"]);
            }
        }
        // Ambiguous env keys use `--config=profile.'name'.lto=...`.
        for name in ["release-debug", "release_strip", "dev-codegen-units", "test-panic", "bench-lto", "prüfung-lto"] {
            let var = format!("CARGO_PROFILE_{}_LTO", name.to_uppercase().replace('-', "_"));
            for (mode, val) in [(None, "'off'"), (Some("local"), "false")] {
                let mut cmd = Command::new("cargo");
                cmd.env(&var, "off");
                let parsed = parse(&format!("build --profile {name}"));
                let mut args = parsed.cargo.clone();
                plan_forge_lto(true, true, Some("off"), mode).apply_cargo_lto(&mut cmd, &mut args, &parsed, &var);
                assert_eq!(effective_env(&cmd, &var), None);
                assert_eq!(args, ["build", &format!("--config=profile.'{name}'.lto={val}"), "--profile", name]);
            }
        }
        // `plan_forge_lto` matrix.
        for (rel, codegen, prof_lto, user, want) in [
            (true, true, None, None, LtoPlan { forge_lto: Some(Some("auto")), force_cargo_lto_false: true, warn_lto_off: false }),
            (true, true, Some("off"), None, LtoPlan { forge_lto: None, force_cargo_lto_false: false, warn_lto_off: true }),
            (false, true, Some("off"), None, LtoPlan { forge_lto: None, force_cargo_lto_false: false, warn_lto_off: false }),
            (true, false, Some("off"), None, LtoPlan { forge_lto: None, force_cargo_lto_false: false, warn_lto_off: false }),
            (true, true, Some("off"), Some("0"), LtoPlan { forge_lto: None, force_cargo_lto_false: false, warn_lto_off: false }),
            (true, true, Some("off"), Some(""), LtoPlan { forge_lto: None, force_cargo_lto_false: false, warn_lto_off: false }),
            (true, true, Some("off"), Some("1"), LtoPlan { forge_lto: None, force_cargo_lto_false: true, warn_lto_off: false }),
            (true, true, Some("off"), Some("auto"), LtoPlan { forge_lto: None, force_cargo_lto_false: true, warn_lto_off: false }),
        ] {
            assert_eq!(plan_forge_lto(rel, codegen, prof_lto, user), want);
        }
        for prof_lto in [None, Some("off"), Some("false"), Some("thin"), Some("fat")] {
            assert_eq!(plan_forge_lto(true, true, prof_lto, Some("local")), LtoPlan { forge_lto: Some(None), force_cargo_lto_false: true, warn_lto_off: false });
        }
    }

    #[test]
    fn pgo_and_deferred_targets() {
        use crate::wrapper::{PGO_GEN_OUT_ENV, PGO_HOST_ENV};
        let env = |counters: Option<&str>, sub: &str, has_target: bool, opt: bool| {
            let mut cmd = Command::new("cargo");
            Pgo::new(counters.map(OsStr::new), None).unwrap().set_env(&mut cmd, Some(sub), has_target, opt);
            let var = |n: &str| cmd.get_envs().find(|(k, _)| *k == n).and_then(|(_, v)| v?.to_str().map(str::to_owned));
            (var(PGO_HOST_ENV), var(PGO_GEN_OUT_ENV).is_some())
        };
        for off in [None, Some(""), Some(" ")] { assert_eq!(env(off, "build", true, true), (None, false)); }
        assert_eq!(env(Some("/p"), "build", false, true), (Some("no-opt".into()), true));
        assert_eq!(env(Some("/p"), "build", true, true), (Some("no-target".into()), true));
        assert_eq!(env(Some("/p"), "build", false, false), (None, true));
        for sub in ["run", "r", "test", "t", "bench"] { assert_eq!(env(Some("/p"), sub, false, true), (Some("no-opt".into()), false)); }
        for yes in [
            "aarch64-apple-darwin", "x86_64-apple-darwin", "aarch64-apple-ios", "x86_64-unknown-linux-gnu",
            "x86_64-unknown-linux-musl", "aarch64-unknown-linux-gnu", "aarch64-unknown-linux-musl",
            "x86_64-pc-windows-msvc", "x86_64-pc-windows-gnu", "x86_64-pc-windows-gnullvm", "x86_64-uwp-windows-msvc",
        ] {
            assert!(is_deferred_target(yes), "{yes}");
        }
        for no in [
            "x86_64-unknown-linux-gnux32", "aarch64_be-unknown-linux-gnu", "aarch64-unknown-linux-gnu_ilp32",
            "wasm32-unknown-unknown", "wasm32-wasip1", "i686-unknown-linux-gnu", "aarch64-pc-windows-msvc",
        ] {
            assert!(!is_deferred_target(no), "{no}");
        }
    }

    #[test]
    fn rlib_selection_local_check_and_metadata() {
        let dir = store::test_dir("local-rlib");
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(dir.join("Cargo.toml"), "[package]\nname='example'\nversion='1.0.0'\n").unwrap();
        let sel = |cmd: &str| local_rlib_selection(&cmd.split_whitespace().map(String::from).collect::<Vec<_>>(), &dir, read_manifest(&dir).as_ref(), |_, _, _| None);
        assert_eq!(sel("build --release -j4 --features=one,two"), Some(false));
        fs::write(dir.join("src/lib.rs"), "").unwrap();
        for (cmd, want) in [
            ("build -j 4 --manifest-path Cargo.toml --all-features", Some(true)),
            ("build --lib --bin test --offline", Some(true)),
            ("build -p example --bin test --target=x86_64-unknown-linux-gnu", Some(false)),
            ("b --bins --bin=other", Some(false)),
            ("build --tests --bench=perf --keep-going --timings", Some(false)),
            ("build --bins --config local.toml", Some(false)),
            ("build --config=local.toml --lib", None),
            ("build --benches --lib", Some(true)),
            ("build --bench perf --example rlib", None),
            ("build --all-targets --bins", None),
            ("build --package=example", None),
            ("build -pexample -Fone --bin test", Some(false)),
        ] {
            assert_eq!(sel(cmd), want, "{cmd}");
        }
        let ws_cases: &[(&str, bool, &[&str], RlibRoots)] = &[
            ("build --workspace", true, &[], RlibRoots::Library),
            ("build -p a --package=b", false, &["a", "b"], RlibRoots::Library),
            ("build -pa -Fone --package=b", false, &["a", "b"], RlibRoots::Library),
            ("build --config=mirror.toml --lib", false, &[], RlibRoots::Library),
            ("build --bench perf --example foo", false, &[], RlibRoots::Examples),
            ("build --lib --examples", false, &[], RlibRoots::LibraryAndExamples),
            ("build --all-targets --bins", false, &[], RlibRoots::LibraryAndExamples),
        ];
        for (flags, all, names, roots) in ws_cases {
            let a = flags.split_whitespace().map(String::from).collect::<Vec<_>>();
            assert_eq!(local_rlib_selection(&a, &dir, None, |w, p, r| Some(w == *all && p == *names && r == *roots)), Some(true));
        }
        for (toml, want) in [("[package]\nautolib=false\n", Some(false)), ("[package]\n[lib]\nproc-macro=true\n", None), ("[package]\n[workspace]\ndefault-members=['member']\n", None)] {
            fs::write(dir.join("Cargo.toml"), toml).unwrap();
            assert_eq!(sel("build"), want);
        }
        fs::remove_dir_all(dir).unwrap();

        let split = |s: &str| s.split_whitespace().map(str::to_string).collect::<Vec<_>>();
        for (input, at, want) in [
            ("check --release -p app --lib", 0, "build --release -p app --lib"), ("-Zunstable-options c --workspace", 1, "-Zunstable-options build --workspace"),
            ("clippy --all-targets -- -D warnings", 0, "build --all-targets"), ("clippy --release --no-deps", 0, "build --release"),
            ("clippy --fix --allow-dirty --allow-staged --allow-no-vcs --broken-code -p app", 0, "build -p app"),
            ("fix --edition --edition-idioms --release --allow-dirty", 0, "build --release"),
            ("doc --no-deps --document-private-items --open --workspace", 0, "build --workspace"),
            ("d --release -p app", 0, "build --release -p app"), ("--open doc --open --edition=2021", 1, "--open build --edition=2021"),
        ] { assert_eq!(build_of_check(&split(input), at), split(want), "{input}"); }
        let roots = |s: &str| local_rlib_selection(&build_of_check(&split(s), 0), Path::new("/nonexistent"), None, |_, _, _| Some(true));
        assert_eq!((roots("check --bins"), roots("check --workspace"), roots("clippy -p app -- -D warnings"), roots("fix --allow-dirty --bins"), roots("doc --no-deps --open -p app")),
            (Some(false), Some(true), Some(true), Some(false), Some(true)));

        let metadata = serde_json::json!({
            "workspace_default_members": ["member#bin"],
            "packages": [
                {"name": "app", "id": "member#bin", "targets": [{"kind": ["bin"], "crate_types": ["bin"]}]},
                {"name": "lib", "id": "member#lib", "targets": [{"kind": ["lib"], "crate_types": ["lib"]}]},
                {"name": "demo", "id": "member#example", "targets": [{"kind": ["example"], "crate_types": ["rlib"]}]},
            ],
        });
        assert_eq!((
            metadata_publishes_rlib(&metadata, false, &[], RlibRoots::Library),
            metadata_publishes_rlib(&metadata, true, &[], RlibRoots::Library),
            metadata_publishes_rlib(&metadata, false, &["lib", "app", "lib"], RlibRoots::Library),
            metadata_publishes_rlib(&metadata, false, &["lib", "absent"], RlibRoots::Library),
            metadata_publishes_rlib(&metadata, false, &["demo"], RlibRoots::Examples),
        ), (Some(false), Some(true), Some(true), None, None));
    }

    #[test]
    fn fast_workspace_rlib_and_exclusions() {
        let dir = store::test_dir("workspace-fast-rlib");
        let (lib, app) = (dir.join("crates/lib"), dir.join("crates/app"));
        for d in [lib.join("src"), app.join("src")] { fs::create_dir_all(d).unwrap(); }
        fs::write(lib.join("Cargo.toml"), "[package]\nname = 'lib'\nversion = '0.1.0'\n").unwrap();
        fs::write(lib.join("src/lib.rs"), "").unwrap();
        fs::write(app.join("Cargo.toml"), "[package]\nname = 'app'\nversion = '0.1.0'\n").unwrap();
        fs::write(app.join("src/main.rs"), "fn main() {}").unwrap();
        fs::write(dir.join("Cargo.toml"), "[workspace]\nresolver = '2'\nmembers = ['crates/*']\n").unwrap();
        let pkg_cases: &[(&Path, &[&str], Option<bool>)] = &[
            (&dir, &["app"], Some(false)), (&dir, &["lib"], Some(true)), (&dir, &["app", "lib"], Some(true)),
            (&dir, &["app", "app"], Some(false)), (&dir, &["lib", "missing"], None), (&dir, &["lib*"], None),
            (&app, &["app"], Some(false)), (&lib, &["lib"], Some(true)), (&app, &["lib"], None),
        ];
        for (p, pkgs, want) in pkg_cases { assert_eq!(fast_workspace_rlib_selection(p, false, pkgs), *want, "{pkgs:?}"); }

        fs::create_dir_all(dir.join("root-app/src")).unwrap();
        fs::write(dir.join("root-app/Cargo.toml"), "[package]\nname = 'root-app'\nversion = '0.1.0'\n").unwrap();
        fs::write(dir.join("root-app/src/main.rs"), "fn main() {}").unwrap();
        fs::write(dir.join("Cargo.toml"), "[workspace]\nresolver = '3'\nmembers = ['root-app', 'crates/*']\nexclude = []\n").unwrap();
        assert_eq!(fast_workspace_rlib_selection(&dir, true, &[]), Some(true));
        fs::write(dir.join("Cargo.toml"), "[workspace]\nresolver = '3'\nmembers = ['root-app', 'crates/*']\nexclude = ['crates']\n").unwrap();
        assert_eq!(fast_workspace_rlib_selection(&dir, true, &[]), None);
        let tc = fake_tc(env!("CARGO"), option_env!("RUSTC").unwrap_or("rustc"), "", Source::Nightly);
        assert_eq!(workspace_rlib_selection(&tc, &dir, &[], true, &[], RlibRoots::Library), Some(false));

        fs::remove_dir_all(&lib).unwrap();
        fs::write(dir.join("Cargo.toml"), "[workspace]\nresolver = '2'\nmembers = ['crates/*']\n").unwrap();
        assert_eq!((fast_workspace_rlib_selection(&dir, true, &[]), fast_workspace_rlib_selection(&dir, false, &[])), (Some(false), Some(false)));
        let extra = dir.join("extra");
        fs::create_dir_all(extra.join("src")).unwrap();
        fs::write(extra.join("Cargo.toml"), "[package]\nname = 'extra'\nversion = '0.1.0'\n").unwrap();
        fs::write(extra.join("src/lib.rs"), "").unwrap();
        fs::write(app.join("Cargo.toml"), "[package]\nname = 'app'\nversion = '0.1.0'\n[dependencies]\nextra = { path = '../../extra' }\n").unwrap();
        assert_eq!((fast_workspace_rlib_selection(&dir, true, &[]), fast_workspace_rlib_selection(&dir, false, &["app"])), (None, Some(false)));
        fs::write(dir.join("Cargo.toml"), "[workspace]\nresolver = '2'\nmembers = ['crates/*/sub']\n").unwrap();
        assert_eq!(fast_workspace_rlib_selection(&dir, true, &[]), None);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn workspace_root_profile_dirs_and_cold_targets() {
        for (prof, want) in [
            ("dev", Some("debug")), ("test", Some("debug")), ("bench", Some("release")),
            ("release", Some("release")), ("fast-2_x", Some("fast-2_x")), ("prüfung", Some("prüfung")),
            ("", None), (".", None), ("..", None), ("../x", None), ("a/b", None), ("a\\b", None), ("a.b", None), ("/abs", None),
        ] {
            assert_eq!(profile_dir_name(prof), want, "{prof:?}");
        }
        let dir = store::test_dir("ws-cold-profile");
        let (ws, alone) = (dir.join("ws"), dir.join("alone"));
        fs::create_dir_all(ws.join("crates/a/src")).unwrap();
        fs::create_dir_all(ws.join(".cargo")).unwrap();
        fs::create_dir_all(&alone).unwrap();
        fs::write(ws.join("Cargo.toml"), "[workspace]\nmembers = [\"crates/a\"]\n[profile.dev]\ndir-name = \"../escape\"\n[profile.test]\ndir-name = \"custom-test\"\n").unwrap();
        fs::write(ws.join("crates/a/Cargo.toml"), "[package]\nname = \"a\"\n").unwrap();
        fs::write(alone.join("Cargo.toml"), "[package]\nname = \"b\"\n").unwrap();
        let real = ws.canonicalize().unwrap();
        for start in ["", "crates/a", "crates/a/src"] { assert_eq!(workspace_root(&ws.join(start)), Some(real.clone())); }
        assert_eq!(workspace_root(&alone), Some(alone.canonicalize().unwrap()));

        let target = ws.join("target");
        let triple = argv(&["aarch64-apple-darwin"]);
        let is_cold = |p: &str, t: &[String]| profile_dirs(&target, p, t).is_some_and(|d| dirs_are_cold(&d));
        assert!(is_cold("debug", &[]) && is_cold("release", &[]));
        fs::create_dir_all(target.join("debug")).unwrap();
        assert!(!is_cold("debug", &[]) && is_cold("release", &[]));
        fs::write(target.join("debug").join(SEEDED_MARKER), b"").unwrap();
        assert!(is_cold("debug", &[]));
        fs::remove_file(target.join("debug").join(SEEDED_MARKER)).unwrap();
        assert!(is_cold("debug", &triple));
        fs::create_dir_all(target.join("aarch64-apple-darwin/debug")).unwrap();
        assert!(!is_cold("debug", &triple));

        assert_eq!(target_dir_arg(&argv(&["build", "--target-dir", "a"])), Some("a".into()));
        assert_eq!(target_dir_arg(&argv(&["run", "--target-dir=b", "--", "--target-dir", "c"])), Some("b".into()));
        assert_eq!(target_dir_arg(&argv(&["build"])), None);

        // `dir-name` is ignored; seeded markers & invalid profile names behave safely.
        let cargo_target = ws.join("cargo-target");
        let p_build = parse("build --target-dir cargo-target");
        assert_eq!(target_profile_dirs(&p_build, &ws, &ws), Some(vec![cargo_target.join("debug")]));
        assert_eq!(target_profile_dirs(&parse("test --target-dir cargo-target"), &ws, &ws), Some(vec![cargo_target.join("debug")]));
        assert_eq!(target_profile_dirs(&parse("build --target-dir cargo-target --profile fast"), &ws, &ws), Some(vec![cargo_target.join("fast")]));
        let marker = cargo_target.join("debug").join(SEEDED_MARKER);
        fs::create_dir_all(marker.parent().unwrap()).unwrap();
        fs::write(&marker, b"").unwrap();
        assert!(cold_target(&p_build, &ws, &ws) && seeded_markers_to_clear(&p_build, &ws, &ws) == vec![marker.clone()]);
        fs::remove_file(&marker).unwrap();
        assert!(!cold_target(&p_build, &ws, &ws));
        for bad in ["../escape", "a/b", ""] {
            let p = parse(&format!("build --target-dir cargo-target --profile={bad}"));
            assert!(target_profile_dirs(&p, &ws, &ws).is_none() && !cold_target(&p, &ws, &ws));
        }

        // Configured target + include fallback.
        fs::write(ws.join(".cargo/config.toml"), "[build]\ntarget = \"aarch64-apple-darwin\"\n").unwrap();
        let cfg_p = parse(&format!("-Z unstable-options -C {} build --target-dir {}", ws.display(), target.display()));
        let cross = target.join("aarch64-apple-darwin/debug");
        assert!(!cold_target(&cfg_p, &ws, &ws));
        fs::write(cross.join(SEEDED_MARKER), b"").unwrap();
        assert!(cold_target(&cfg_p, &ws, &ws) && seeded_markers_to_clear(&cfg_p, &ws, &ws) == vec![cross.join(SEEDED_MARKER)]);
        fs::write(ws.join(".cargo/config.toml"), "include = [\"targets.toml\"]\n").unwrap();
        assert!(configured_targets(&cfg_p).is_none() && !cold_target(&cfg_p, &ws, &ws));

        // `config_relative_dir` expansion and template rejection.
        let (near, far) = (dir.join("ws/sub/.cargo"), dir.join("ws/.cargo"));
        let abs = dir.join("abs");
        let root = || Some(ws.join("root"));
        assert_eq!(config_relative_dir("bd", &far, || None), Ok(ws.join("bd")));
        assert_eq!(config_relative_dir("../bd", &near, || None), Ok(ws.join("sub/../bd")));
        assert_eq!(config_relative_dir(abs.to_str().unwrap(), &near, || None), Ok(abs));
        assert_eq!(config_relative_dir("{workspace-root}/bd", &near, root), Ok(ws.join("root/bd")));
        assert_eq!(config_relative_dir("{workspace-root}/bd", &near, || None), Err(()));
        for tpl in ["{cargo-cache-home}/bd", "{workspace-path-hash}", "{workspace-root}/{workspace-path-hash}"] {
            assert_eq!(config_relative_dir(tpl, &near, root), Err(()), "{tpl}");
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn fresh_profile_and_config_comments() {
        let dir = store::test_dir("fresh-profile");
        let _env = TestEnvGuard::isolated(dir.join("cargo-home"), dir.join("forge-home"));
        let (target, release) = (dir.join("target"), dir.join("target/release"));
        assert!(profile_dir_is_fresh(&release));
        for sub in [".fingerprint", "deps", "build"] { fs::create_dir_all(release.join(sub)).unwrap(); }
        assert!(profile_dir_is_fresh(&release));
        for sub in [".fingerprint", "deps", "build"] {
            let m = release.join(sub).join("entry");
            fs::write(&m, b"x").unwrap();
            assert!(!profile_dir_is_fresh(&release));
            fs::remove_file(&m).unwrap();
        }
        let not_dir = target.join("not-a-dir");
        fs::write(&not_dir, b"x").unwrap();
        assert!(!profile_dir_is_fresh(&not_dir));
        #[cfg(unix)]
        {
            let link = target.join("link-release");
            std::os::unix::fs::symlink(&release, &link).unwrap();
            assert!(!profile_dir_is_fresh(&link));
        }
        assert_eq!(all_profile_dirs(&target, "release", &[], "aarch64-apple-darwin").unwrap(), [target.join("release")]);
        assert_eq!(all_profile_dirs(&target, "release", &argv(&["x86_64-unknown-linux-gnu"]), "aarch64-apple-darwin").unwrap(),
            [target.join("release"), target.join("x86_64-unknown-linux-gnu/release")]);
        assert_eq!(all_profile_dirs(&target, "custom", &argv(&["/specs/my-target.json"]), "aarch64-apple-darwin").unwrap(),
            [target.join("custom"), target.join("my-target/custom")]);
        assert_eq!(all_profile_dirs(&target, "release", &argv(&["host-tuple"]), "aarch64-apple-darwin").unwrap(),
            [target.join("release"), target.join("aarch64-apple-darwin/release")]);
        assert_eq!(all_profile_dirs(&target, "release", &argv(&["host-tuple"]), ""), None);
        assert_eq!(read_targets(std::iter::empty(), Some(OsStr::new("host-tuple"))).unwrap(), Some(argv(&["host-tuple"])));

        // Comments mentioning build-dir / target-dir / dir-name must not trigger; real keys or bad TOML fail closed.
        let ws = dir.join("ws");
        fs::create_dir_all(ws.join(".cargo")).unwrap();
        fs::create_dir_all(ws.join("src")).unwrap();
        fs::write(ws.join("Cargo.toml"), "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n").unwrap();
        fs::write(ws.join("src/lib.rs"), "").unwrap();
        fs::write(ws.join(".cargo/config.toml"), "[build]\n# build-dir = \"/x\"\n# target-dir = \"/y\"\n# dir-name = \"z\"\ntarget = \"host-tuple\"\n").unwrap();
        let dirs = [ws.join(".cargo")];
        assert_eq!(read_targets(dirs.clone().into_iter(), None).unwrap(), Some(argv(&["host-tuple"])));
        assert_eq!(read_build_dir_config(dirs.clone()), Ok(BuildDirConfig::default()));
        assert_eq!(config_sets_profile_dir_name(dirs.clone()), Ok(false));

        fs::write(ws.join(".cargo/config.toml"), "[build]\n# build-dir = \"/x\"\n").unwrap();
        let parsed = parse("build");
        let tc = fake_tc(env!("CARGO"), option_env!("RUSTC").unwrap_or("rustc"), format!("host: {HOST_TARGET}\nrelease: 1.100.1\n"), Source::Default);
        assert_eq!(target_profile_dirs(&parsed, &ws, &ws), Some(vec![ws.join("target/debug")]));
        assert!(cold_target(&parsed, &ws, &ws) && fresh_profile_target(&parsed, &ws, &ws, &tc, false, false, Some(&[]), None));

        fs::write(ws.join(".cargo/config.toml"), "[profile.dev]\ndir-name = \"custom\"\n").unwrap();
        assert_eq!(config_sets_profile_dir_name(dirs.clone()), Ok(true));
        assert!(!fresh_profile_target(&parsed, &ws, &ws, &tc, false, false, Some(&[]), None));

        fs::write(ws.join(".cargo/config.toml"), "[build\n").unwrap();
        assert!(matches!(read_build_dir_config(dirs), Err(ConfigReadError::Invalid(_))));
        assert!(resolve_build_dir_exact(&parsed, &ws, &ws, Some(&ws), None).unwrap_err().0.contains("cannot parse Cargo config"));
        assert!(!fresh_profile_target(&parsed, &ws, &ws, &tc, false, false, Some(&[]), None));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn resolve_build_dir_precedence_templates_and_excluded_subcrate() {
        let dir = store::test_dir("resolve-build-dir");
        let _env = TestEnvGuard::isolated(dir.join("cargo-home"), dir.join("forge-home"));
        let ws = dir.join("ws");
        let (member, excluded) = (ws.join("a"), ws.join("x"));
        for d in [ws.join(".cargo"), member.join("src"), excluded.join("src")] { fs::create_dir_all(d).unwrap(); }
        fs::write(ws.join("Cargo.toml"), "[workspace]\nmembers = [\"a\"]\nexclude = [\"x\"]\n").unwrap();
        fs::write(member.join("Cargo.toml"), "[package]\nname = \"a\"\nversion = \"0.1.0\"\nedition = \"2021\"\n").unwrap();
        fs::write(member.join("src/lib.rs"), "pub fn a() -> u32 { 1 }\n").unwrap();
        fs::write(excluded.join("Cargo.toml"), "[package]\nname = \"x\"\nversion = \"0.1.0\"\nedition = \"2021\"\n").unwrap();
        fs::write(excluded.join("src/lib.rs"), "pub fn x() -> u32 { 2 }\n").unwrap();

        let tc = fake_tc(env!("CARGO"), option_env!("RUSTC").unwrap_or("rustc"), format!("rustc 1.100.1\nhost: {HOST_TARGET}\nrelease: 1.100.1\n"), Source::Default);
        let bogus_tc = fake_tc(dir.join("does-not-exist-cargo"), tc.rustc.clone(), tc.version.clone(), Source::Default);
        let (build_cmd, with_td, cli_bd, cli_jobs) = (
            parse("build"), parse("build --target-dir cli-td"),
            parse("build --config build.build-dir=\"cli-bd\""), parse("build --config build.jobs=4"),
        );

        // Precedence: build.build-dir > --target-dir, --config > config file, {workspace-root}, build.target-dir.
        fs::write(ws.join(".cargo/config.toml"), "[build]\nbuild-dir = \"custom-bd\"\n").unwrap();
        assert_eq!(resolve_build_dir_exact(&build_cmd, &ws, &ws, Some(&ws), None), Ok(ws.join("custom-bd")));
        assert_eq!(resolve_build_dir_exact(&with_td, &ws, &ws, Some(&ws), None), Ok(ws.join("custom-bd")));
        assert_eq!(resolve_build_dir_exact(&cli_bd, &ws, &ws, Some(&ws), None), Ok(ws.join("cli-bd")));
        assert_eq!(target_profile_dirs_with(&cli_jobs, &ws, &ws, Some(&ws), None, Some(&[]), None), Ok(vec![ws.join("custom-bd/debug")]));
        assert!(cold_target(&build_cmd, &ws, &ws) && fresh_profile_target(&cli_jobs, &ws, &ws, &tc, false, false, Some(&[]), None));

        fs::write(ws.join(".cargo/config.toml"), "[build]\nbuild-dir = \"{workspace-root}/bd-root\"\n").unwrap();
        assert_eq!(resolve_build_dir_exact(&build_cmd, &ws, &ws, Some(&ws), None), Ok(ws.join("bd-root")));
        fs::write(ws.join(".cargo/config.toml"), "[build]\ntarget-dir = \"custom-td\"\n").unwrap();
        assert_eq!(resolve_build_dir_exact(&build_cmd, &ws, &ws, Some(&ws), None), Ok(ws.join("custom-td")));
        assert_eq!(resolve_build_dir_exact(&with_td, &ws, &ws, Some(&ws), None), Ok(ws.join("cli-td")));

        // `{workspace-path-hash}` resolves via `cargo metadata`, caches cleanly, and separates excluded subcrates.
        let tpl = format!("{}/hash-bd/{{workspace-path-hash}}", dir.display());
        fs::write(ws.join(".cargo/config.toml"), format!("[build]\nbuild-dir = \"{}\"\n", tpl.replace('\\', "\\\\"))).unwrap();
        let canonical_ws = fs::canonicalize(&ws).unwrap();
        assert_eq!((workspace_root(&ws), workspace_root(&excluded)), (Some(canonical_ws.clone()), Some(canonical_ws.clone())));
        let (cache_dir, cargo_home) = (dir.join("cache"), dir.join("cargo-home"));
        let ws_place = ConfigPlace { cwd: ws.clone(), cargo_home: cargo_home.clone(), start: Some(ws.clone()) };
        let ex_place = ConfigPlace { cwd: excluded.clone(), cargo_home, start: Some(excluded.clone()) };
        let source = BuildDirTemplateSource { kind: "config", base_dir: &ws.join(".cargo"), raw_value: &tpl };
        assert_ne!(build_dir_cache_path(&cache_dir, &tc, &canonical_ws, &ws, &source, &ws_place, &[]),
            build_dir_cache_path(&cache_dir, &tc, &canonical_ws, &excluded, &source, &ex_place, &[]));

        let ws_bd = cached_cargo_build_dir_in(&cache_dir, &tc, &build_cmd, &ws_place, &ws, Some(&canonical_ws), &source).unwrap();
        let ex_bd = cached_cargo_build_dir_in(&cache_dir, &tc, &build_cmd, &ex_place, &excluded, Some(&canonical_ws), &source).unwrap();
        assert!(ws_bd != ex_bd && ws_bd.starts_with(dir.join("hash-bd")) && ex_bd.starts_with(dir.join("hash-bd")) && !ws_bd.to_string_lossy().contains('{'));
        assert_eq!(cached_cargo_build_dir_in(&cache_dir, &bogus_tc, &build_cmd, &ws_place, &ws, Some(&canonical_ws), &source).unwrap(), ws_bd);
        assert_eq!(cached_cargo_build_dir_in(&cache_dir, &bogus_tc, &build_cmd, &ex_place, &excluded, Some(&canonical_ws), &source).unwrap(), ex_bd);
        assert_eq!(resolve_build_dir_exact(&build_cmd, &ws, &ws, None, Some(&tc)), Ok(ws_bd));
        assert_eq!(resolve_build_dir_exact(&build_cmd, &excluded, &excluded, None, Some(&tc)), Ok(ex_bd));

        // Unknown template fails closed without poisoning cache.
        fs::write(ws.join(".cargo/config.toml"), "[build]\nbuild-dir = \"{unknown-var}/bd\"\n").unwrap();
        let bogus_src = BuildDirTemplateSource { kind: "config", base_dir: &ws.join(".cargo"), raw_value: "{unknown-var}/bd" };
        let bogus_cache = build_dir_cache_path(&cache_dir, &tc, &ws, &ws, &bogus_src, &ws_place, &[]);
        assert!(cached_cargo_build_dir_in(&cache_dir, &tc, &build_cmd, &ws_place, &ws, Some(&ws), &bogus_src).is_err() && !bogus_cache.exists());
        assert!(resolve_build_dir_exact(&build_cmd, &ws, &ws, Some(&ws), Some(&tc)).unwrap_err().0.contains("build.build-dir"));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn cfg_runner_env_and_package_metadata() {
        let cfgs = argv(&["unix", "target_os=\"linux\"", "target_arch=\"x86_64\"", "target_feature=\"sse\"", "target_feature=\"sse2\"", "debug_assertions"]);
        for expr in ["unix", " unix ", "target_os = \"linux\"", "target_os=\"linux\"", "target_feature = \"sse2\"", "all()", "all(unix, target_arch = \"x86_64\")", "any(windows, unix)", "not(windows)", "all(unix, not(any(windows, target_os = \"macos\")),)"] {
            assert_eq!(cfg_matches(expr, &cfgs), Some(true), "{expr}");
        }
        for expr in ["windows", "target_os = \"macos\"", "target_os", "uni", "any()", "all(unix, windows)", "not(unix)", "target_feature = \"ss\""] {
            assert_eq!(cfg_matches(expr, &cfgs), Some(false), "{expr}");
        }
        for bad in ["", "unix)", "all(unix", "not(unix, windows)", "some(unix)", "target_os = linux", "unix windows", "all(unix windows)"] {
            assert_eq!(cfg_matches(bad, &cfgs), None, "{bad}");
        }

        let cwd = std::env::current_dir().unwrap();
        let never = || -> Vec<String> { panic!("no cfg needed") };
        let config = toml_edit::Document::parse(
            "target.wasm32-wasip1.runner = 'wasmtime  run --dir=.'\ntarget.'cfg(windows)'.runner = 'wine'\n\
             target.'cfg(unix)'.linker = 'cc'\ntarget.'cfg(unix)'.runner = ['env', 'A=1 2']\n\
             target.x86_64-unknown-linux-gnu.linker = 'cc'\ntarget.'cfg(not a cfg'.runner = 'x'\n",
        ).unwrap();
        assert_eq!(runner_in(&config, &cwd, "wasm32-wasip1", never), Some(argv(&["wasmtime", "run", "--dir=."])));
        assert_eq!(runner_in(&config, &cwd, "x86_64-unknown-linux-gnu", || argv(&["unix", "target_os=\"linux\""])), Some(argv(&["env", "A=1 2"])));
        assert_eq!(runner_in(&config, &cwd, "x86_64-pc-windows-msvc", || argv(&["windows"])), Some(argv(&["wine"])));
        assert_eq!(runner_in(&config, &cwd, "thumbv7em-none-eabi", Vec::new), None);
        let none = toml_edit::Document::parse("target.aarch64-apple-darwin.runner = ''\ntarget.'cfg(all())'.runner = []\ntarget.'cfg(any())'.runner = ['a', 1]\n").unwrap();
        assert_eq!(runner_in(&none, &cwd, "aarch64-apple-darwin", never), None);
        assert_eq!(runner_in(&toml_edit::Document::new(), &cwd, "aarch64-apple-darwin", never), None);

        let root = cwd.join("workspace #1");
        let rel_doc = toml_edit::Document::parse(format!(
            "target.file.runner = [\n  'tools/run #1', # {}\n  'arg', # --config cli option\n]\ntarget.cli.runner = './local' # --config cli option\n",
            root.join(".cargo/config.toml").display()
        )).unwrap();
        assert_eq!(runner_in(&rel_doc, &cwd, "file", Vec::new).unwrap(), [root.join("tools/run #1").to_str().unwrap(), "arg"]);
        assert_eq!(runner_in(&rel_doc, &cwd, "cli", Vec::new).unwrap(), [cwd.join("./local").to_str().unwrap()]);

        let vars: serde_json::Map<String, Value> = serde_json::from_str(
            r#"{"FORCED":{"force":true,"value":"forced"},"PLAIN":"yes","REL":{"relative":true,"value":"data/x"},"ODD":1,"NOVALUE":{"force":true}}"#,
        ).unwrap();
        assert_eq!(env_entries(&vars, Some(Path::new("/work"))),
            [("FORCED".into(), "forced".into(), true), ("PLAIN".into(), "yes".into(), false), ("REL".into(), Path::new("/work").join("data/x").to_string_lossy().into_owned(), false)]);
        assert_eq!(env_entries(&vars, None)[2], ("REL".into(), "data/x".into(), false));

        let meta = serde_json::json!({ "packages": [
            { "manifest_path": "/w/app/Cargo.toml", "authors": ["A <a@x>", "B"], "description": "An app", "homepage": null,
              "repository": "https://example.com/app", "license": "MIT", "license_file": null, "rust_version": "1.80", "readme": "README.md" },
            { "manifest_path": "/w/bare/Cargo.toml", "authors": [] },
        ] });
        let env = package_env_of(&meta);
        let get = |m: &str, k: &str| env[Path::new(m)].iter().find(|(n, _)| n == k).unwrap().1.as_str();
        assert_eq!((get("/w/app/Cargo.toml", "CARGO_PKG_AUTHORS"), get("/w/app/Cargo.toml", "CARGO_PKG_RUST_VERSION"),
            get("/w/app/Cargo.toml", "CARGO_PKG_HOMEPAGE"), get("/w/bare/Cargo.toml", "CARGO_PKG_DESCRIPTION")),
            ("A <a@x>:B", "1.80", "", ""));
        assert_eq!(env[Path::new("/w/bare/Cargo.toml")].len(), 8);
    }

    #[test]
    fn target_list_wrapper_and_config_mentions() {
        let root = store::test_dir("config-target-wrapper");
        let (local, parent, cargo_home) = (root.join("parent/child/.cargo"), root.join("parent/.cargo"), root.join("cargo-home"));
        for d in [&local, &parent, &cargo_home] { fs::create_dir_all(d).unwrap(); }
        let read_t = |env| read_targets([local.clone(), parent.clone()].into_iter(), env).unwrap();
        let config = root.join("targets.toml");
        fs::write(&config, "build.target = ['one', 'two']").unwrap();
        #[cfg(windows)]
        fs::hard_link(&config, parent.join("config.toml")).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&config, parent.join("config.toml")).unwrap();
        assert_eq!(read_t(None).unwrap(), ["one", "two"]);
        assert!(read_t(Some(OsStr::new("three"))).is_none());
        fs::write(local.join("config"), "build.target = ['local']").unwrap();
        assert!(read_t(None).is_none());
        for content in ["include = ['other.toml']", "build.target = 'scalar'", "invalid = ["] {
            fs::write(&config, content).unwrap();
            assert!(read_t(None).is_none());
        }
        fs::write(&config, "net.offline = true").unwrap();
        assert_eq!(read_t(None).unwrap(), ["local"]);
        fs::remove_file(local.join("config")).unwrap();
        fs::remove_file(parent.join("config.toml")).unwrap();

        // `read_rustc_wrapper` precedence & `wrapper_override_note`.
        let dirs = || vec![local.clone(), parent.clone(), cargo_home.clone()];
        assert_eq!(read_rustc_wrapper(dirs(), None, None), Ok(None));
        fs::write(cargo_home.join("config.toml"), "[build]\nrustc-wrapper = \"sccache\"\n").unwrap();
        let from_home = read_rustc_wrapper(dirs(), None, None).unwrap().unwrap();
        assert_eq!(from_home, ReplacedWrapper { source: "build.rustc-wrapper", value: "sccache".into() });
        assert_eq!(wrapper_override_note(&from_home, false, Path::new("/s"), Some(Path::new("/n"))),
            "replacing build.rustc-wrapper=sccache for this build (first build populates /s and /n)");
        assert_eq!(wrapper_override_note(&from_home, false, Path::new("/s"), None),
            "replacing build.rustc-wrapper=sccache for this build (first build populates /s)");
        assert_eq!(wrapper_override_note(&from_home, true, Path::new("/s"), Some(Path::new("/n"))),
            "replacing build.rustc-wrapper=sccache for this build");
        fs::write(parent.join("config.toml"), "[build]\nrustc-wrapper = \"/usr/local/bin/sccache\"\n").unwrap();
        assert_eq!(read_rustc_wrapper(dirs(), None, None), Ok(Some(ReplacedWrapper { source: "build.rustc-wrapper", value: "/usr/local/bin/sccache".into() })));
        fs::write(local.join("config.toml"), "[build]\nrustc-wrapper = \"\"\n").unwrap();
        assert_eq!(read_rustc_wrapper(dirs(), None, None), Ok(None));
        fs::remove_file(local.join("config.toml")).unwrap();
        assert_eq!(read_rustc_wrapper(dirs(), None, Some(OsStr::new("sccache"))), Ok(Some(ReplacedWrapper { source: "CARGO_BUILD_RUSTC_WRAPPER", value: "sccache".into() })));
        assert_eq!(read_rustc_wrapper(dirs(), None, Some(OsStr::new(""))), Ok(None));
        assert_eq!(read_rustc_wrapper(dirs(), Some(OsStr::new("env-wrap")), Some(OsStr::new("sccache"))), Ok(Some(ReplacedWrapper { source: "RUSTC_WRAPPER", value: "env-wrap".into() })));
        assert_eq!(read_rustc_wrapper(dirs(), Some(OsStr::new("")), Some(OsStr::new("sccache"))), Ok(None));
        fs::write(local.join("config.toml"), "include = [\"other.toml\"]\n").unwrap();
        assert_eq!(read_rustc_wrapper(dirs(), None, None), Err(()));

        // `cargo_config_mentions_from`, `invocation_dir`, `eager_note_path`.
        let (caller, other) = (root.join("caller"), root.join("other"));
        fs::create_dir_all(caller.join("nested")).unwrap();
        fs::create_dir_all(other.join(".cargo")).unwrap();
        fs::write(other.join(".cargo/config.toml"), "[build]\nrustdocflags = [\"--cfg\", \"docsrs\"]\n").unwrap();
        assert!(!cargo_config_mentions_from(&caller, &["rustdocflags"]) && cargo_config_mentions_from(&other, &["rustdocflags"]));
        assert_eq!(invocation_dir(&parse("-Z unstable-options -C other build")), std::env::current_dir().unwrap().join("other"));
        assert_eq!(invocation_dir(&parse(&format!("-Z unstable-options -C {}/nested/.. build", caller.display()))), fs::canonicalize(&caller).unwrap());
        let mut cmd = Command::new("cargo");
        cmd.env("__FORGE_BACKEND_ID", "backend-1");
        assert_ne!(eager_note_path(&cmd, Path::new("/tmp/store"), &other), eager_note_path(&cmd, Path::new("/tmp/store"), &caller));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn reporting_fallbacks_time_lines_and_notes() {
        let dir = crate::private_tmp::PrivateDir::new("time-lines-test").unwrap();
        let mut lines = TimeLines::create(&dir).unwrap();
        let log_path = lines.path.clone();
        let append = |s: &str| fs::File::options().append(true).open(&log_path).unwrap().write_all(s.as_bytes()).unwrap();
        let mut out = Vec::new();
        lines.copy(&mut out, false);
        assert!(out.is_empty());
        append("[forge] cgu a: 1 fns\n[forge] cgu b");
        lines.copy(&mut out, false);
        assert_eq!(String::from_utf8_lossy(&out), "[forge] cgu a: 1 fns\n");
        append(": 2 fns\n[forge] phases");
        lines.copy(&mut out, false);
        lines.copy(&mut out, true);
        lines.copy(&mut out, true);
        assert_eq!(String::from_utf8_lossy(&out), "[forge] cgu a: 1 fns\n[forge] cgu b: 2 fns\n[forge] phases\n");
        assert!(TimeLines::create(&dir).is_none());

        let log = "miss\tfoo\t0\t5\tstored\nllvm-retry\tcrc\t0\t0\tinline assembly\nllvm-retry\tcrc\t0\t0\tinline assembly\nllvm-retry\tseen\t0\t0\tx\nfallback\tother\t0\t0\ty\n";
        let mut warned = vec!["seen".to_string()];
        assert_eq!(retry_warnings(log, &mut warned), ["forge: warning: the Forge backend cannot compile `crc` yet (inline assembly): using LLVM for that crate and continuing the build"]);
        assert!(warned == ["seen", "crc"] && retry_warnings(log, &mut warned).is_empty());
        let host_r = format!("{}could not be loaded by rustc (can't find crate for `mac`, compiling `app`)", crate::wrapper::HOST_REASON);
        assert_eq!(fallback_warning("mac", &host_r, false),
            "forge: warning: the proc-macro `mac`, compiled by the Forge backend, could not be loaded by rustc (can't find crate for `mac`, compiling `app`): using LLVM for it and for the host libraries it links, and continuing the build");
        assert!(fallback_warning("mac", &host_r, true).ends_with("in an earlier build: `mac` and the host libraries it links are compiled with LLVM"));
        let crash = format!("{}panicked at a.rs:1:2: boom", crate::wrapper::RESTORED_REASON);
        assert_eq!(fallback_warning("crc", &crash, false),
            "forge: warning: rustc crashed on `crc` with an incremental session restored from the store (it panicked at a.rs:1:2: boom): using LLVM for that crate in this build only, and continuing");

        assert!(memory_notes("").is_empty() && memory_notes("hit\tfoo\t1024\t10\tcloned\nmemwait\tbad\tx\t1\tlow\nmemwait\tf\t0\t1000\theavy\nmemwait\tg\t1\t1000\tunknown\n").is_empty());
        let low = "memwait\ta\t3221225472\t1500\tlow\nmiss\tb\t0\t5\tstored\nmemwait\tc\t2147483648\t2500\tlow\n";
        let budget = "memwait\td\t8589934592\t1300\tbudget\n";
        let heavy = "memwait\ta\t5\t1100\theavy\nmemwait\tb\t1\t1000\theavy\nmemwait\tc\t5\t2300\theavy\n";
        assert_eq!(memory_notes(low), ["forge: note: memory ran low (2.0 GiB available), so fewer rustc ran at once: 2 waited 4.0 s for it in all. FORGE_SCHEDULER_MEM=0 turns the memory limit off"]);
        assert_eq!(memory_notes(budget), ["forge: note: 1 rustc waited 1.3 s in all to fit the scheduler's memory budget (8.0 GiB). FORGE_MAX_MEMORY sets it, FORGE_SCHEDULER_MEM=0 turns the limit off"]);
        assert_eq!(memory_notes(&format!("{low}{budget}")), ["forge: note: memory ran low (2.0 GiB available) and the scheduler's memory budget (8.0 GiB) was full, so fewer rustc ran at once: 3 waited 5.3 s in all. FORGE_MAX_MEMORY sets the budget, FORGE_SCHEDULER_MEM=0 turns the memory limit off"]);
        let heavy_notes = memory_notes(heavy);
        assert_eq!(heavy_notes, [
            "forge: note: 1 rustc waited 1.0 s in all because the scheduler limited heavy crates to 1 at a time. FORGE_SCHEDULER_MEM=0 turns the memory limit off",
            "forge: note: 2 rustc waited 3.4 s in all because the scheduler limited heavy crates to 5 at a time. FORGE_SCHEDULER_MEM=0 turns the memory limit off",
        ]);
        let mixed = memory_notes(&format!("{heavy}{low}{budget}"));
        assert_eq!((&mixed[..1], &mixed[1..]), (memory_notes(&format!("{low}{budget}")).as_slice(), heavy_notes.as_slice()));
        assert!(summarize(&format!("{low}{budget}")).unwrap().contains("1 compiled"));

        assert!(show_build_summary(&parse("build")));
        for q in ["build --quiet", "-q build", "run", "r"] { assert!(!show_build_summary(&parse(q))); }
        assert_eq!((exdev_note(""), exdev_note("hit\tfoo\t1024\t10\tcloned\n"), exdev_note("exdev\t\n")), (None, None, None));
        let exdev_log = "miss\ta\t0\t5\tstored\nexdev\t/mnt/ssd/forge-store\nexdev\t/mnt/ssd/forge-store\nhit\tb\t2048\t20\tcopy\n";
        assert_eq!(exdev_note(exdev_log).unwrap(), "forge: note: store (/mnt/ssd/forge-store) and target are on different filesystems; reflinks disabled — move store with 'forge store config set --project <path>'");
        let sum = summarize(exdev_log).unwrap();
        assert!(sum.contains("1 unit from the store") && sum.contains("1 compiled (1 added to the store)"));
        assert!(summarize("hit\tfoo\t1024\t10\tclone\ncc-hit\tx.c\t0\t0\t\n").unwrap().contains("C/C++: 1 object reused, 0 compiled"));
        assert!(summarize("hit\tfoo\t1024\t10\tclone\ncc-hit\tx.c\t0\t0\t\ncc-hit\ty.c\t0\t0\t\ncc-miss\tz.c\t0\t0\t\n").unwrap().contains("C/C++: 2 objects reused, 1 compiled"));
    }

    #[test]
    fn expand_alias_trailing_args_cycles_and_outcomes() {
        let aliases: HashMap<&str, Vec<&str>> = HashMap::from([
            ("xt", vec!["run", "-q", "--"]), ("xt2", vec!["xt", "--llvm", "bar"]),
            ("rr", vec!["run", "--release"]), ("rq", vec!["rr", "-q"]), ("br", vec!["build", "--release"]),
            ("meta", vec!["metadata", "--format-version=1"]), ("android", vec!["ndk", "-t", "arm64-v8a", "build"]),
            ("aa", vec!["bb"]), ("bb", vec!["aa"]), ("looped", vec!["looped"]), ("empty", vec![]),
        ]);
        let expand = |items: &[&str]| expand_alias_with(&argv(items), |n| aliases.get(n).map(|w| argv(w)));
        let eval = |items: &[&str]| expand_alias_outcome_with(&argv(items), |n| aliases.get(n).map(|w| argv(w)));

        let p = expand(&["xt", "--llvm", "--unwind", "--no-store", "--power", "eco", "foo"]).unwrap();
        assert_eq!((p.subcommand.as_deref(), p.quiet, p.llvm, p.unwind, p.no_store, p.power), (Some("run"), true, false, false, false, None));
        assert_eq!(p.cargo, argv(&["run", "-q", "--", "--llvm", "--unwind", "--no-store", "--power", "eco", "foo"]));

        let p = expand(&["--llvm", "--power", "eco", "xt", "--llvm", "foo"]).unwrap();
        assert_eq!((p.llvm, p.power.as_deref(), p.cargo), (true, Some("eco"), argv(&["run", "-q", "--", "--llvm", "foo"])));

        let p = expand(&["+nightly", "-C", "sub", "--config", "alias.xt=\"run -q --\"", "--color", "always", "xt", "--llvm", "foo"]).unwrap();
        assert_eq!((p.toolchain.as_deref(), p.config_args.directory.as_deref(), p.config_args.overrides, p.llvm),
            (Some("nightly"), Some(Path::new("sub")), vec!["alias.xt=\"run -q --\"".into()], false));
        assert_eq!(p.cargo, argv(&["-C", "sub", "--config", "alias.xt=\"run -q --\"", "--color", "always", "run", "-q", "--", "--llvm", "foo"]));

        let p = expand(&["xt2", "baz"]).unwrap();
        assert!(!p.llvm && p.cargo == argv(&["run", "-q", "--", "--llvm", "bar", "baz"]));
        let p = expand(&["--llvm", "rq", "--offline"]).unwrap();
        assert_eq!((p.subcommand.as_deref(), p.profile.as_str(), p.quiet, p.llvm, p.offline), (Some("run"), "release", true, true, true));

        // Cycles and empty aliases stop boundedly and do not promote trailing args.
        let cycle_cases: &[(&[&str], usize)] = &[(&["aa"], 2), (&["looped"], 1), (&["empty", "run"], 1), (&["empty", "build"], 1)];
        for (input, max_calls) in cycle_cases {
            let mut calls = 0;
            let out = expand_alias_with(&argv(input), |n| { calls += 1; aliases.get(n).map(|w| argv(w)) });
            assert!(out.is_none() && calls == *max_calls, "{input:?}");
        }
        assert!(matches!(eval(&["meta"]), AliasExpansion::Plain));
        assert!(matches!(eval(&["br"]), AliasExpansion::Build(_)));
        assert!(matches!(eval(&["aa"]), AliasExpansion::Plain));
        assert!(matches!(eval(&["android", "--release"]), AliasExpansion::External(ref e) if e.args == argv(&["ndk", "-t", "arm64-v8a", "build", "--release"])));
        assert!(matches!(eval(&["customprep", "run"]), AliasExpansion::None));
    }

    #[test]
    fn external_subcommands_parsing_search_and_plugin_overrides() {
        let a = argv(&["customprep", "run", "--check", "--llvm", "--", "--all-targets"]);
        assert_eq!(direct_external_subcommand(&a, &[]), Some(DirectExternal {
            subcommand: "customprep", toolchain: None, args: &a[..],
            no_llvm_fallback: false, host_macros: None, explain_misses: false, globals: vec![], alias_globals: vec![], directory: None,
        }));
        assert_eq!(direct_external_subcommand(&argv(&["+nightly-2026-11-13", "nextest", "run"]), &[]).unwrap().toolchain, Some("nightly-2026-11-13"));
        let d = argv(&["--no-llvm-fallback", "--no-host-macros", "--explain-misses", "ndk", "-t", "arm64-v8a", "build"]);
        let ext = direct_external_subcommand(&d, &[]).unwrap();
        assert_eq!((ext.subcommand, ext.args, ext.no_llvm_fallback, ext.host_macros, ext.explain_misses), ("ndk", &d[3..], true, Some(false), true));
        for builtin in ["build", "check", "test", "clippy", "clean", "metadata", "tree", "add", "rm", "remove", "help"] {
            assert_eq!(direct_external_subcommand(&argv(&[builtin]), &[]), None);
        }
        let ext_cases: &[(&[&str], &[&str], Option<&str>)] = &[
            (&["-q", "nextest", "run"], &["-q"], None),
            (&["--offline", "nextest", "run"], &["--offline"], None),
            (&["--locked", "-vv", "nextest", "run"], &["--locked", "-vv"], None),
            (&["--config", "foo=1", "nextest", "run"], &["--config", "foo=1"], None),
            (&["--config=foo=1", "--color", "never", "nextest", "run"], &["--config=foo=1", "--color", "never"], None),
            (&["-Zunstable-options", "-C", "sub", "nextest", "run"], &["-Zunstable-options", "-C", "sub"], Some("sub")),
            (&["-Z", "unstable-options", "-Csub", "nextest", "run"], &["-Z", "unstable-options", "-Csub"], Some("sub")),
            (&["--no-llvm-fallback", "--frozen", "nextest", "run"], &["--frozen"], None),
        ];
        for (prefixed, globals, dir) in ext_cases {
            let args = argv(prefixed);
            let ext = direct_external_subcommand(&args, &[]).unwrap();
            assert_eq!((ext.subcommand, ext.args, &ext.globals[..], ext.directory), ("nextest", &args[args.len() - 2..], *globals, *dir));
        }
        for bad in [&["--llvm", "nextest", "run"][..], &["--list", "nextest"], &["--bogus", "nextest"], &["--config"], &["+", "nextest"], &["-Zhelp", "probe"], &["-Z", "help", "probe"], &["-Z=help", "probe"]] {
            assert_eq!(direct_external_subcommand(&argv(bad), &[]), None, "{bad:?}");
        }
        let trailing = argv(&["probe", "-Zhelp"]);
        assert_eq!(direct_external_subcommand(&trailing, &[]).unwrap().args, trailing);

        for flag in ["-q", "--offline"] {
            let AliasExpansion::External(expanded) = expand_alias_outcome_with(&argv(&["--no-llvm-fallback", flag, "outer"]), |n| match n {
                "outer" => Some(argv(&[flag, "middle"])), "middle" => Some(argv(&["inner"])),
                "inner" => Some(argv(&["--host-macros", flag, "probe"])), _ => None,
            }) else { panic!("expected alias") };
            let ext = direct_external_subcommand(&expanded.args, &expanded.alias_starts).unwrap();
            assert_eq!((ext.globals, ext.alias_globals), (vec![flag], vec![vec![flag], vec![], vec![flag]]));
            let flat = direct_external_subcommand(&expanded.args, &[]).unwrap();
            assert_eq!((flat.globals, flat.alias_globals.is_empty()), (vec![flag, flag, flag], true));
        }

        let root = store::test_dir("find-external-subcmd");
        let (home_bin, tc_bin, first_bin, last_bin) = (root.join("cargo-home/bin"), root.join("tc/bin"), root.join("first/bin"), root.join("last/bin"));
        for d in [&home_bin, &tc_bin, &first_bin, &last_bin] { fs::create_dir_all(d).unwrap(); }
        let make_exec = |dir: &Path, name: &str| {
            let p = dir.join(format!("cargo-{name}{}", std::env::consts::EXE_SUFFIX));
            fs::write(&p, b"#!/bin/sh\nexit 0\n").unwrap();
            #[cfg(unix)]
            fs::set_permissions(&p, fs::Permissions::from_mode(0o755)).unwrap();
            p.canonicalize().unwrap()
        };
        let (path_no_home, path_with_home) = (std::env::join_paths([&last_bin]).unwrap(), std::env::join_paths([&first_bin, &home_bin, &last_bin]).unwrap());
        let fake_cargo = tc_bin.join(format!("cargo{}", std::env::consts::EXE_SUFFIX));
        let in_last = make_exec(&last_bin, "demo");
        assert_eq!(find_external_subcommand_in("demo", &home_bin, &fake_cargo, None, Some(&path_no_home)).unwrap().canonicalize().unwrap(), in_last);
        let in_home = make_exec(&home_bin, "demo");
        assert_eq!(find_external_subcommand_in("demo", &home_bin, &fake_cargo, None, Some(&path_no_home)).unwrap().canonicalize().unwrap(), in_home);
        let in_first = make_exec(&first_bin, "demo");
        assert_eq!(find_external_subcommand_in("demo", &home_bin, &fake_cargo, None, Some(&path_with_home)).unwrap().canonicalize().unwrap(), in_first);
        let in_tc = make_exec(&tc_bin, "demo");
        assert_eq!(find_external_subcommand_in("demo", &home_bin, &fake_cargo, Some(&tc_bin), Some(&path_with_home)).unwrap().canonicalize().unwrap(), in_tc);
        for bad in ["", ".", "..", "a/b", r"a\b"] { assert_eq!(find_external_subcommand_in(bad, &home_bin, &fake_cargo, None, Some(&path_no_home)), None); }
        fs::remove_dir_all(root).unwrap();

        let self_exe = std::env::current_exe().ok();
        let self_os = self_exe.as_ref().map(|p| p.as_os_str());
        let (mock, sccache, empty) = (OsStr::new("/usr/local/bin/cargo-miri"), OsStr::new("/usr/local/bin/sccache"), OsStr::new(""));
        let (inh_sc, inh_em) = (encode_inherited_var(sccache), encode_inherited_var(empty));
        let (is, ie) = (Some(inh_sc.as_os_str()), Some(inh_em.as_os_str()));
        for (cur, inh, empty_ov, want) in [
            (None, None, false, false), (Some(empty), None, false, false), (self_os, None, false, false),
            (Some(sccache), is, false, false), (Some(mock), None, false, true), (Some(mock), is, false, true),
            (None, is, false, true), (None, ie, false, false),
            (None, None, true, false), (Some(empty), ie, true, false), (Some(sccache), is, true, false),
            (Some(empty), None, true, true), (Some(empty), is, true, true), (None, is, true, true),
            (None, ie, true, false), (Some(mock), None, true, true), (Some(mock), ie, true, true), (self_os, None, true, false),
        ] { assert_eq!(var_changed_by_plugin_with(cur, inh, self_exe.as_deref(), empty_ov), want); }
        for (from, p, inh, cur, want) in [
            (false, Some("1.98.1"), None, Some("1.98.1"), None), (true, Some("1.98.1"), None, Some("1.98.1"), Some("1.98.1")),
            (true, Some("1.98.1"), None, Some("nightly"), Some("nightly")), (true, None, Some("stable"), Some("stable"), None),
            (true, None, Some("stable"), Some("1.98.1"), Some("1.98.1")),
        ] { assert_eq!(plugin_explicit_toolchain_with(from, p, inh, cur).as_deref(), want); }
    }

    #[test]
    fn invalidate_plain_cargo_units_layouts_and_scopes() {
        let dir = store::test_dir("invalidate-fingerprints");
        let fp_hex = |n: u64| n.to_le_bytes().iter().map(|b| format!("{b:02x}")).collect::<String>();
        let add_fg = |root: &Path, pkg: &str, hash: &str, stem: &str, id: u64, json: &str, dep: &[u8], files: &[(&str, &[u8])]| {
            let (fp, out) = (root.join("build").join(pkg).join(hash).join("fingerprint"), root.join("build").join(pkg).join(hash).join("out"));
            fs::create_dir_all(&fp).unwrap();
            fs::create_dir_all(&out).unwrap();
            let (hf, df) = (fp.join(stem), fp.join(format!("dep-{stem}")));
            fs::write(&hf, fp_hex(id)).unwrap();
            fs::write(fp.join(format!("{stem}.json")), json).unwrap();
            fs::write(&df, dep).unwrap();
            for (n, c) in files { fs::write(out.join(n), c).unwrap(); }
            (hf, df)
        };

        // 1. Fine-grained layout.
        let fg = dir.join("fg/debug");
        let (bs, _) = add_fg(&fg, "app", "1111111111111111", "build-script-build-script-build", 10, r#"{"profile":100,"deps":[[1,"bhren",false,20],[2,"shared",false,90]]}"#, b"build.rs", &[("build_script_build", b"bin")]);
        let (bs_dep, _) = add_fg(&fg, "bh_real", "2222222222222222", "lib-bh_real", 20, r#"{"profile":150,"deps":[]}"#, b"lib.rs", &[("libbh_real-2222222222222222.rlib", b"rlib")]);
        let (pm, _) = add_fg(&fg, "pm", "3333333333333333", "lib-pm", 30, r#"{"profile":100,"deps":[[3,"pm_helper",false,40],[2,"shared",false,90]]}"#, b"lib.rs", &[("libpm-3333333333333333.dylib", b"macho__rustc_proc_macro_decls_xyz"), ("pm-3333333333333333.abc.rcgu.o", b"obj")]);
        let (pm_dep, pm_dep_d) = add_fg(&fg, "pm_helper", "4444444444444444", "lib-pm_helper", 40, r#"{"profile":150,"deps":[]}"#, b"lib.rs", &[("libpm_helper-4444444444444444.rlib", b"rlib")]);
        let (check_lib, _) = add_fg(&fg, "mylib", "5555555555555555", "lib-mylib", 50, r#"{"profile":200,"deps":[]}"#, b"lib.rs", &[("libmylib-5555555555555555.rmeta", b"meta")]);
        let (t_lib, t_lib_d) = add_fg(&fg, "mylib", "6666666666666666", "lib-mylib", 60, r#"{"profile":300,"deps":[]}"#, b"lib.rs", &[("libmylib-6666666666666666.rlib", b"rlib"), ("libmylib-6666666666666666.rmeta", b"meta")]);
        let (sh_lib, sh_lib_d) = add_fg(&fg, "shared", "9999999999999999", "lib-shared", 90, r#"{"profile":300,"deps":[]}"#, b"lib.rs", &[("libshared-9999999999999999.rlib", b"rlib")]);
        let (t_bin, t_bin_d) = add_fg(&fg, "app", "7777777777777777", "bin-app", 70, r#"{"profile":300,"deps":[[5,"mylib",false,60],[7,"pm",false,30],[2,"shared",false,90]]}"#, b"main.rs", &[("app", b"bin")]);
        let (f_bin, f_bin_d) = add_fg(&fg, "other", "8888888888888888", "bin-other", 80, r#"{"profile":300,"deps":[]}"#, b"main.rs\0__FORGE_CONFIG_ID\0deadbeef", &[("other", b"bin")]);

        invalidate_plain_cargo_units(&fg);
        assert!(bs.exists() && bs_dep.exists() && pm.exists() && pm_dep.exists() && pm_dep_d.exists() && check_lib.exists() && f_bin.exists());
        assert!(!t_lib.exists() && !t_lib_d.exists() && !sh_lib.exists() && !sh_lib_d.exists() && !t_bin.exists() && !t_bin_d.exists());

        #[cfg(any(unix, windows))]
        {
            std::thread::sleep(Duration::from_millis(25));
            assert_eq!(invalidate_plain_cargo_units(&fg), ScanOutcome::CleanWritten);
            assert!(fg.join(FP_SCAN_CACHE_FILE).is_file() && invalidate_plain_cargo_units(&fg) == ScanOutcome::CacheHit);
            fs::write(&f_bin_d, b"main.rs\0__FORGE_CONFIG_ID\0cafebabe").unwrap();
            std::thread::sleep(Duration::from_millis(25));
            assert_eq!(invalidate_plain_cargo_units(&fg), ScanOutcome::CacheHit);
            fs::write(&f_bin_d, b"main.rs").unwrap();
            std::thread::sleep(Duration::from_millis(25));
            assert_eq!(invalidate_plain_cargo_units(&fg), ScanOutcome::NeedsPostBuildRefresh);
            assert!(!f_bin.exists() && !f_bin_d.exists());
        }

        // 2. Classic layout.
        let (cl, cl_deps) = (dir.join("cl/debug"), dir.join("cl/debug/deps"));
        fs::create_dir_all(&cl_deps).unwrap();
        let add_cl = |pkg: &str, hash: &str, stem: &str, id: u64, json: &str, targets: &[&str]| {
            let fp = cl.join(".fingerprint").join(format!("{pkg}-{hash}"));
            fs::create_dir_all(&fp).unwrap();
            let (hf, df) = (fp.join(stem), fp.join(format!("dep-{stem}")));
            fs::write(&hf, fp_hex(id)).unwrap();
            fs::write(fp.join(format!("{stem}.json")), json).unwrap();
            fs::write(&df, b"src.rs").unwrap();
            let d: String = targets.iter().map(|t| format!("{}: src/lib.rs\n\n", cl_deps.join(t).display())).collect();
            fs::write(cl_deps.join(format!("{pkg}-{hash}.d")), d).unwrap();
            (hf, df)
        };
        fs::write(cl_deps.join("libpm-aaaaaaaaaaaaaaaa.dylib"), b"elf__rustc_proc_macro_decls_abc").unwrap();
        let (cl_pm, _) = add_cl("pm", "aaaaaaaaaaaaaaaa", "lib-pm", 101, r#"{"profile":100,"deps":[]}"#, &["pm-aaaaaaaaaaaaaaaa.d", "libpm-aaaaaaaaaaaaaaaa.dylib"]);
        let (cl_chk, _) = add_cl("mylib", "bbbbbbbbbbbbbbbb", "lib-mylib", 102, r#"{"profile":200,"deps":[]}"#, &["mylib-bbbbbbbbbbbbbbbb.d", "libmylib-bbbbbbbbbbbbbbbb.rmeta"]);
        let (cl_bin, cl_bin_d) = add_cl("app", "cccccccccccccccc", "bin-app", 103, r#"{"profile":300,"deps":[]}"#, &["app-cccccccccccccccc.d", "app-cccccccccccccccc"]);
        invalidate_plain_cargo_units(&cl);
        assert!(cl_pm.exists() && cl_chk.exists() && !cl_bin.exists() && !cl_bin_d.exists());

        // 3. Every ConfigScope recorded by Forge stays intact alongside plain proc-macros.
        let sc = dir.join("scopes/debug");
        let pm_files: &[(&str, &[u8])] = &[("libpm-1.dylib", b"macho__rustc_proc_macro_decls_xyz")];
        let scope_dep = |s: ConfigScope| format!("lib.rs\0{}\0deadbeef", s.env()).into_bytes();
        let forge_units = [
            add_fg(&sc, "pm", "1111111111111111", "lib-pm", 1, r#"{"profile":100,"deps":[]}"#, &scope_dep(ConfigScope::Host), pm_files).0,
            add_fg(&sc, "app", "2222222222222222", "build-script-build-script-build", 1, r#"{"profile":100,"deps":[]}"#, &scope_dep(ConfigScope::Host), &[("build_script_build", b"bin")]).0,
            add_fg(&sc, "helper", "3333333333333333", "lib-helper", 1, r#"{"profile":100,"deps":[]}"#, &scope_dep(ConfigScope::Host), &[("libhelper-3.rlib", b"rlib")]).0,
            add_fg(&sc, "mylib", "4444444444444444", "lib-mylib", 1, r#"{"profile":100,"deps":[]}"#, &scope_dep(ConfigScope::Check), &[("libmylib-4.rmeta", b"meta")]).0,
            add_fg(&sc, "mylib", "5555555555555555", "lib-mylib", 1, r#"{"profile":100,"deps":[]}"#, &scope_dep(ConfigScope::Target), &[("libmylib-5.rlib", b"rlib")]).0,
            add_fg(&sc, "app", "6666666666666666", "bin-app", 1, r#"{"profile":100,"deps":[]}"#, &scope_dep(ConfigScope::Target), &[("app", b"bin")]).0,
        ];
        let plain_pm = add_fg(&sc, "pm", "7777777777777777", "lib-pm", 1, r#"{"profile":100,"deps":[]}"#, b"lib.rs", pm_files).0;
        let plain_bin = add_fg(&sc, "app", "8888888888888888", "bin-app", 1, r#"{"profile":100,"deps":[]}"#, b"lib.rs", &[("app", b"bin")]).0;
        invalidate_plain_cargo_units(&sc);
        assert!(plain_pm.exists() && !plain_bin.exists() && forge_units.iter().all(|u| u.exists()));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_large_profile_is_scanned_on_threads_and_par_ranges() {
        for len in [0, 1, FP_SCAN_PER_THREAD * 2 - 1, FP_SCAN_PER_THREAD * 2, FP_SCAN_PER_THREAD * FP_SCAN_THREADS * 3 + 7] {
            let parts = par_ranges(len, |r| r.collect::<Vec<_>>());
            assert!((1..=FP_SCAN_THREADS).contains(&parts.len()) && (len >= FP_SCAN_PER_THREAD * 2 || parts.len() == 1));
            assert_eq!(parts.concat(), (0..len).collect::<Vec<_>>());
        }
        let p_len = FP_SCAN_PER_THREAD * 4;
        assert!(std::panic::catch_unwind(|| par_ranges(p_len, |r| assert!(!r.contains(&(p_len - 1))))).is_err());

        #[derive(Clone, Copy, PartialEq, Debug)]
        enum U { Forge, Check, Plain }
        let dir = store::test_dir("invalidate-fingerprints-large");
        let count = FP_SCAN_PER_THREAD * FP_SCAN_THREADS + 9;
        let kind = |i: usize| [U::Forge, U::Check, U::Plain][i % 3];
        let add = |profile: &Path, classic: bool, i: usize, hash: &str, u: U| {
            let (pkg, stem) = (format!("p{i}"), format!("lib-p{i}"));
            let fp = if classic { profile.join(".fingerprint").join(format!("{pkg}-{hash}")) } else { profile.join("build").join(&pkg).join(hash).join("fingerprint") };
            fs::create_dir_all(&fp).unwrap();
            fs::write(fp.join(&stem), "0100000000000000").unwrap();
            fs::write(fp.join(format!("{stem}.json")), if u == U::Check { r#"{"profile":200,"deps":[]}"# } else { r#"{"profile":300,"deps":[]}"# }).unwrap();
            fs::write(fp.join(format!("dep-{stem}")), if u == U::Forge { b"lib.rs\0__FORGE_CONFIG_ID\0deadbeef".as_slice() } else { b"lib.rs".as_slice() }).unwrap();
            let mut outputs = vec![format!("libp{i}-{hash}.rmeta")];
            if u != U::Check { outputs.push(format!("libp{i}-{hash}.rlib")); }
            if classic {
                let deps = profile.join("deps");
                fs::create_dir_all(&deps).unwrap();
                let d: String = outputs.iter().map(|n| format!("{}: src/lib.rs\n\n", deps.join(n).display())).collect();
                fs::write(deps.join(format!("{pkg}-{hash}.d")), d).unwrap();
            } else {
                let out = fp.parent().unwrap().join("out");
                fs::create_dir_all(&out).unwrap();
                for n in &outputs { fs::write(out.join(n), b"lib").unwrap(); }
            }
            (fp.join(&stem), fp.join(format!("dep-{stem}")))
        };
        let verify = |units: &[(PathBuf, PathBuf, U)]| {
            for (h, d, u) in units { assert_eq!(!h.exists() && !d.exists(), *u == U::Plain); }
        };
        for classic in [false, true] {
            let profile = dir.join(if classic { "cl/debug" } else { "fg/debug" });
            let units: Vec<_> = (0..count).map(|i| { let (h, d) = add(&profile, classic, i, &format!("{:016x}", 0x1000 + i), kind(i)); (h, d, kind(i)) }).collect();
            assert_eq!(invalidate_plain_cargo_units(&profile), ScanOutcome::NeedsPostBuildRefresh);
            verify(&units);
            #[cfg(any(unix, windows))]
            {
                let mut units = units;
                std::thread::sleep(Duration::from_millis(25));
                assert_eq!(invalidate_plain_cargo_units(&profile), ScanOutcome::CleanWritten);
                assert_eq!(invalidate_plain_cargo_units(&profile), ScanOutcome::CacheHit);
                let last = (0..count).rev().find(|&i| kind(i) == U::Forge).unwrap();
                fs::write(&units[last].1, b"lib.rs\0__FORGE_CONFIG_ID\0cafebabe").unwrap();
                std::thread::sleep(Duration::from_millis(25));
                assert_eq!(invalidate_plain_cargo_units(&profile), ScanOutcome::CacheHit);
                fs::write(&units[last].1, b"lib.rs").unwrap();
                units[last].2 = U::Plain;
                for (idx, h) in [(1, "ffffffffffff0001"), (count, "ffffffffffff0002")] {
                    let (hf, df) = add(&profile, classic, idx, h, U::Plain);
                    units.push((hf, df, U::Plain));
                }
                std::thread::sleep(Duration::from_millis(25));
                assert_eq!(invalidate_plain_cargo_units(&profile), ScanOutcome::NeedsPostBuildRefresh);
                verify(&units);
            }
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn tool_cache_isolates_proxies_shims_and_direct_binaries() {
        use std::os::unix::fs::symlink;
        let dir = store::test_dir("tool-cache-isolation");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // 1. Rustup proxy forms & version-manager shim are never cached.
        let cargo_bin = dir.join("cargo-home/bin");
        fs::create_dir_all(&cargo_bin).unwrap();
        let fake_rustup = cargo_bin.join("rustup");
        write_exec(&fake_rustup, "\x7fELFfake-rustup-binary-payload");
        let (sym, hard, copy) = (cargo_bin.join("rustc-sym"), cargo_bin.join("rustc-hard"), cargo_bin.join("rustc-copy"));
        symlink(&fake_rustup, &sym).unwrap();
        fs::hard_link(&fake_rustup, &hard).unwrap();
        fs::copy(&fake_rustup, &copy).unwrap();
        for p in [&sym, &hard, &copy] { assert!(is_rustup_proxy(p) && tool_cache(p, "rustc").is_none()); }

        let mise_shim = dir.join("mise/shims/rustc");
        fs::create_dir_all(mise_shim.parent().unwrap()).unwrap();
        fs::write(&mise_shim, b"\x7fELFfake-mise-native-shim").unwrap();
        assert!(is_known_shim_path(&mise_shim) && tool_cache(&mise_shim, "rustc").is_none());

        // 2. Direct binary IS cached (v3 != v2) and invalidates on driver or inode/ctime replacement.
        let tc_root = dir.join(format!("rustup/toolchains/1.100.1-{HOST_TARGET}"));
        let (tc_bin, tc_lib) = (tc_root.join("bin"), tc_root.join("lib"));
        fs::create_dir_all(&tc_bin).unwrap();
        fs::create_dir_all(&tc_lib).unwrap();
        let direct_rustc = tc_bin.join("rustc");
        fs::write(&direct_rustc, b"\x7fELFreal-rustc-binary-v1").unwrap();
        let driver1 = tc_lib.join("librustc_driver-1111111111111111.dylib");
        fs::write(&driver1, b"").unwrap();
        let cache1 = tool_cache(&direct_rustc, "rustc").unwrap();
        let legacy_v2 = {
            let md = fs::metadata(&direct_rustc).unwrap();
            let mut h = Hasher::derive_key("forge store v2 tool version");
            h.field(direct_rustc.as_os_str().as_encoded_bytes());
            h.field(format!("{} {:?} {:?}", md.len(), md.modified().ok(), md.permissions()));
            h.field(format!("{} {} {}.{}", md.dev(), md.ino(), md.ctime(), md.ctime_nsec()));
            store::forge_home().join("cache").join(format!("rustc-{}", &h.hex()[..24]))
        };
        assert_ne!(cache1, legacy_v2);
        fs::remove_file(&driver1).unwrap();
        fs::write(tc_lib.join("librustc_driver-2222222222222222.dylib"), b"").unwrap();
        let cache2 = tool_cache(&direct_rustc, "rustc").unwrap();
        assert_ne!(cache1, cache2);
        let time = fs::metadata(&direct_rustc).unwrap().modified().unwrap();
        let repl = tc_bin.join("rustc.new");
        fs::write(&repl, b"\x7fELFreal-rustc-binary-v2").unwrap();
        fs::rename(&repl, &direct_rustc).unwrap();
        fs::File::options().write(true).open(&direct_rustc).unwrap().set_modified(time).unwrap();
        assert_ne!(cache2, tool_cache(&direct_rustc, "rustc").unwrap());

        // Same-length, same-mtime replacement invalidates `rustc_version`.
        let (sc_a, sc_b) = (dir.join("rustc-ver"), dir.join("rustc-ver-other"));
        write_exec(&sc_a, "#!/bin/sh\nprintf 'rustc 1.0.0 (aaaaaaaaa)\\nhost: x\\n'\n");
        write_exec(&sc_b, "#!/bin/sh\nprintf 'rustc 1.0.0 (bbbbbbbbb)\\nhost: x\\n'\n");
        assert!(rustc_version(&sc_a).unwrap().contains("aaaaaaaaa"));
        let t = fs::metadata(&sc_a).unwrap().modified().unwrap();
        fs::rename(&sc_b, &sc_a).unwrap();
        fs::File::options().write(true).open(&sc_a).unwrap().set_modified(t).unwrap();
        assert!(rustc_version(&sc_a).unwrap().contains("bbbbbbbbb"));

        // 3. Constant-inode cwd shim + threads_probe_cache + compute_rustc_id v3 vs v2 + unwrap_rustup_proxy.
        let shim_script = dir.join("wrapper-rustc");
        write_exec(&shim_script, "#!/bin/sh\nch=$(cat rust-toolchain 2>/dev/null || echo default)\nprintf 'rustc %s\\nhost: x\\n' \"$ch\"\n");
        let (wt_a, wt_b) = (dir.join("wt-a"), dir.join("wt-b"));
        for d in [&wt_a, &wt_b] { fs::create_dir_all(d).unwrap(); }
        fs::write(wt_a.join("rust-toolchain"), "1.99.1\n").unwrap();
        fs::write(wt_b.join("rust-toolchain"), "1.100.1\n").unwrap();
        let (v_a, v_b) = (rustc_version_in(&shim_script, Some(&wt_a)).unwrap(), rustc_version_in(&shim_script, Some(&wt_b)).unwrap());
        assert!(v_a.contains("1.99.1") && v_b.contains("1.100.1"));
        fs::write(wt_a.join("rust-toolchain"), "1.100.1\n").unwrap();
        assert!(rustc_version_in(&shim_script, Some(&wt_a)).unwrap().contains("1.100.1"));
        assert_ne!(threads_probe_cache(&shim_script, &v_a).unwrap(), threads_probe_cache(&shim_script, &v_b).unwrap());

        let (tc_a, tc_b) = (fake_tc("", &shim_script, &v_a, Source::ForgeCargo), fake_tc("", &shim_script, &v_b, Source::ForgeCargo));
        let v2_id = |tc: &Toolchain| { let mut h = Hasher::derive_key("forge store v2 rustc id"); h.field(&tc.version); h.field(tc.rustc.as_os_str().as_encoded_bytes()); h.hex() };
        assert!(compute_rustc_id(&tc_a) != compute_rustc_id(&tc_b) && compute_rustc_id(&tc_a) != v2_id(&tc_a));
        let tc_direct = fake_tc("", &direct_rustc, &v_b, Source::Project);
        assert_eq!(compute_rustc_id(&tc_direct), v2_id(&tc_direct));

        let (fake_proxy_dir, tc_bin_a) = (dir.join("fake-rustup-bin"), dir.join(format!("rustup/toolchains/1.99.1-{HOST_TARGET}/bin")));
        for d in [&fake_proxy_dir, &tc_bin_a] { fs::create_dir_all(d).unwrap(); }
        let real_a = tc_bin_a.join("rustc");
        fs::write(&real_a, b"\x7fELFreal-rustc-199").unwrap();
        let fake_rustup_cmd = fake_proxy_dir.join("rustup");
        write_exec(&fake_rustup_cmd, &format!(
            "#!/bin/sh\nif [ \"$1\" = which ] && [ \"$2\" = rustc ]; then\n  case \"$(cat rust-toolchain 2>/dev/null || echo none)\" in\n    1.99.1) printf '%s\\n' {real_a:?}; exit 0 ;;\n    1.100.1) printf '%s\\n' {direct_rustc:?}; exit 0 ;;\n  esac\nfi\nexit 1\n"
        ));
        let proxy_rustc = fake_proxy_dir.join("rustc");
        symlink(&fake_rustup_cmd, &proxy_rustc).unwrap();
        assert_eq!(unwrap_rustup_proxy(proxy_rustc.clone(), "rustc", Some(&wt_a)), direct_rustc);
        fs::write(wt_a.join("rust-toolchain"), "1.99.1\n").unwrap();
        assert_eq!(unwrap_rustup_proxy(proxy_rustc.clone(), "rustc", Some(&wt_a)), real_a);
        assert_eq!(unwrap_rustup_proxy(proxy_rustc.clone(), "rustc", Some(&dir)), proxy_rustc);
        let _ = fs::remove_dir_all(dir);
    }
}
