//! Opt-in dev dylib (`FORGE_DEV_DYLIB=1`) bundling third-party deps into a cached
//! `libforge_devdeps-<hash>.{so,dylib}` on native Linux GNU and macOS dev links, with static fallback.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::ffi::OsStr;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::file_lock::LockedFile;
use crate::hash::Hasher;
use crate::private_tmp::PrivateDir;
use crate::store;
use crate::util::extern_crate_name;
use crate::wrapper::{
    Ctx, FRONT_END_ONLY_ENV, Invocation, LLVM_CODEGEN_ENV, codegen_options, extern_id, is_dylib_path,
    is_linker_failure, is_proc_macro_dylib_fast, is_sysroot_crate, rustc_sysroot, same_flag_name,
};

pub(crate) const ENV_FLAG: &str = "FORGE_DEV_DYLIB";
pub(crate) const INTERNAL_ENV_FLAG: &str = "__FORGE_DEV_DYLIB";
pub(crate) const INTERNAL_NO_RELOCATE_ENV: &str = "__FORGE_NO_RELOCATE";

/// Crates using link/init-section registration that can break across a dylib boundary.
pub(crate) const DENY_LIST: &[&str] = &["linkme", "inventory", "ctor", "dtor", "typetag", "distributed_slice"];

const GRAPH_HEADER: &str = "forge-graph-v1";
const FALLBACK_PREFIX: &str = "dev-dylib-fallback-";
const FALLBACK_TTL: Duration = Duration::from_secs(7 * 24 * 3600);
const MAX_FALLBACK_ENTRIES: usize = 256;
const MAX_CACHED_DYLIBS: usize = 64;

const SYSROOT_CRATES: &[&str] = &[
    "std", "core", "alloc", "proc_macro", "test", "panic_unwind", "panic_abort",
    "compiler_builtins", "std_detect", "rustc_std_workspace_core", "rustc_std_workspace_alloc",
    "rustc_std_workspace_std",
];

const DYLIB_CODEGEN_KEYS: &[&str] = &[
    "target-cpu", "target-feature", "relocation-model", "code-model",
    "symbol-mangling-version", "force-frame-pointers",
];

/// Strictly off unless set to `1`, `true`, `on`, or `yes`.
pub(crate) fn parse_toggle(val: Option<&str>) -> bool {
    val.is_some_and(|raw| matches!(raw.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
}

fn is_sysroot_crate_name(name: &str) -> bool {
    SYSROOT_CRATES.contains(&name.replace('-', "_").as_str())
}

fn extern_has_force_modifier(spec: &str) -> bool {
    spec.split_once(':').is_some_and(|(mods, _)| mods.split(',').any(|m| m == "force"))
}

fn best_canonical(p: &Path) -> PathBuf {
    p.canonicalize().unwrap_or_else(|_| p.to_path_buf())
}

/// Conservative third-party check so `[patch]` and sibling path deps are never misclassified:
/// non-primary, absolute manifest inside `<cargo_home>/{registry/src,git/checkouts}`, and not under
/// `workspace_root` (unless `cargo_home` itself lives inside `workspace_root`).
pub(crate) fn is_third_party_crate(
    manifest_dir: Option<&Path>,
    workspace_root: Option<&Path>,
    cargo_home: Option<&Path>,
    is_primary_package: bool,
) -> bool {
    if is_primary_package {
        return false;
    }
    let Some(manifest) = manifest_dir.filter(|p| p.is_absolute()) else { return false };
    let Some(ch) = cargo_home.filter(|p| !p.as_os_str().is_empty()) else { return false };
    let (canon_manifest, canon_ch) = (best_canonical(manifest), best_canonical(ch));
    let (reg_src, git_checkouts) = (canon_ch.join("registry").join("src"), canon_ch.join("git").join("checkouts"));
    if !canon_manifest.starts_with(&reg_src) && !canon_manifest.starts_with(&git_checkouts) {
        return false;
    }
    if let Some(ws) = workspace_root {
        let canon_ws = best_canonical(ws);
        if canon_ws.starts_with(&reg_src) || canon_ws.starts_with(&git_checkouts) {
            return false;
        }
        if canon_manifest.starts_with(&canon_ws) && !canon_ch.starts_with(&canon_ws) {
            return false;
        }
    }
    true
}

pub(crate) fn graph_file(rlib: &Path) -> PathBuf {
    let mut name = rlib.file_name().unwrap_or_default().to_os_string();
    name.push(".forge-graph");
    rlib.parent().unwrap_or(Path::new(".")).join(".forge-ids").join(name)
}

pub(crate) fn is_graph_record(name: &str, bytes: &[u8]) -> bool {
    let in_ids = name.rsplit_once('/').is_some_and(|(dir, file)| {
        dir.rsplit('/').next() == Some(".forge-ids") && file.ends_with(".forge-graph")
    });
    in_ids && std::str::from_utf8(bytes).ok().and_then(parse_graph_text).is_some()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CrateGraphRecord {
    pub crate_name: String,
    pub is_third_party: bool,
    pub externs: Vec<(String, PathBuf)>,
    pub has_unknown_bare_extern: bool,
    pub native_dirs: Vec<(String, String)>,
    pub native_libs: Vec<String>,
}

fn serialize_graph(rec: &CrateGraphRecord) -> Option<String> {
    let clean = |s: &str| !s.contains(['\n', '\r', '\t']);
    if !clean(&rec.crate_name) {
        return None;
    }
    let mut out = String::with_capacity(256);
    let _ = writeln!(out, "{GRAPH_HEADER}\ncrate\t{}\nthird_party\t{}", rec.crate_name, u8::from(rec.is_third_party));
    if rec.has_unknown_bare_extern {
        out.push_str("unknown_bare_extern\t1\n");
    }
    for (spec, path) in &rec.externs {
        if let Some(p) = path.to_str() && clean(spec) && clean(p) {
            let _ = writeln!(out, "extern\t{spec}\t{p}");
        }
    }
    for (kind, dir) in &rec.native_dirs {
        if clean(kind) && clean(dir) {
            let _ = writeln!(out, "native_dir\t{kind}\t{dir}");
        }
    }
    for lib in &rec.native_libs {
        if clean(lib) {
            let _ = writeln!(out, "native_lib\t{lib}");
        }
    }
    Some(out)
}

fn parse_graph_text(text: &str) -> Option<CrateGraphRecord> {
    let mut lines = text.lines();
    if lines.next()? != GRAPH_HEADER {
        return None;
    }
    let (mut crate_name, mut is_third_party, mut has_unknown_bare_extern) = (None, None, false);
    let (mut externs, mut native_dirs, mut native_libs) = (Vec::new(), Vec::new(), Vec::new());
    for line in lines.filter(|l| !l.is_empty()) {
        let parts: Vec<&str> = line.split('\t').collect();
        match parts.as_slice() {
            ["crate", name] if !name.is_empty() => crate_name = Some((*name).to_string()),
            ["third_party", "1"] => is_third_party = Some(true),
            ["third_party", "0"] => is_third_party = Some(false),
            ["unknown_bare_extern", "1"] => has_unknown_bare_extern = true,
            ["extern", spec, path] if !spec.is_empty() && !path.is_empty() => externs.push(((*spec).to_string(), PathBuf::from(*path))),
            ["native_dir", kind, dir] if !kind.is_empty() && !dir.is_empty() => native_dirs.push(((*kind).to_string(), (*dir).to_string())),
            ["native_lib", lib] if !lib.is_empty() => native_libs.push((*lib).to_string()),
            _ => return None,
        }
    }
    Some(CrateGraphRecord { crate_name: crate_name?, is_third_party: is_third_party?, externs, has_unknown_bare_extern, native_dirs, native_libs })
}

fn atomic_replace(dest: &Path, stage: impl FnOnce(&Path) -> std::io::Result<()>) -> std::io::Result<()> {
    let dir = dest.parent().ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "no parent dir"))?;
    fs::create_dir_all(dir)?;
    let name = dest.file_name().and_then(OsStr::to_str).unwrap_or("tmp");
    let unique = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    let tmp = dir.join(format!(".{name}.forge-tmp-{}-{unique}", std::process::id()));
    let _ = fs::remove_file(&tmp);
    if let Err(e) = stage(&tmp).and_then(|()| fs::rename(&tmp, dest)) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

fn write_file_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    atomic_replace(path, |tmp| fs::write(tmp, bytes))
}

fn publish_dylib_atomic(src: &Path, dest: &Path) -> std::io::Result<()> {
    atomic_replace(dest, |tmp| fs::hard_link(src, tmp).or_else(|_| fs::copy(src, tmp).map(|_| ())))
}

pub(crate) fn record_rlib_graph(ctx: &Ctx, inv: &Invocation<'_>, artifact: &Path) {
    if !ctx.dev_dylib || !artifact.extension().and_then(OsStr::to_str).is_some_and(|e| e.eq_ignore_ascii_case("rlib")) {
        return;
    }
    let manifest_dir = std::env::var_os("CARGO_MANIFEST_DIR").map(PathBuf::from);
    let is_primary = std::env::var_os("CARGO_PRIMARY_PACKAGE").is_some();
    let cargo_home = crate::audit::cargo_home();
    let is_third_party = is_third_party_crate(manifest_dir.as_deref(), ctx.workspace_root.as_deref(), Some(&cargo_home), is_primary);
    let (mut externs, mut has_unknown_bare_extern) = (Vec::new(), false);
    for e in &inv.externs {
        match e.path {
            Some(p) => externs.push((e.spec.to_string(), PathBuf::from(p))),
            None if !is_sysroot_crate_name(extern_crate_name(e.spec)) => has_unknown_bare_extern = true,
            None => {}
        }
    }
    let rec = CrateGraphRecord {
        crate_name: inv.crate_name.to_string(),
        is_third_party,
        externs,
        has_unknown_bare_extern,
        native_dirs: inv.search_dirs.iter().map(|(k, d)| ((*k).to_string(), (*d).to_string())).collect(),
        native_libs: inv.hashed.iter().filter(|&&(f, _)| f == "-l").map(|&(_, v)| v.to_string()).collect(),
    };
    if let Some(text) = serialize_graph(&rec) {
        let _ = write_file_atomic(&graph_file(artifact), text.as_bytes());
    }
}

pub(crate) fn read_rlib_graph(rlib: &Path) -> Option<CrateGraphRecord> {
    parse_graph_text(&fs::read_to_string(graph_file(rlib)).ok()?)
}

pub(crate) struct PreflightInput<'a> {
    pub host_os: &'a str,
    pub host_triple: &'a str,
    pub inv: &'a Invocation<'a>,
    pub expanded: &'a [String],
    pub has_cargo_bin_name: bool,
    pub can_use_unstable: bool,
    pub clippy: bool,
    pub sysroot: Option<&'a Path>,
    pub forge_lto: Option<&'a str>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PreflightOk {
    pub target: String,
    pub is_macos: bool,
    pub opt_level: String,
    pub rustlib_dir: PathBuf,
}

fn target_feature_crt_static(inv: &Invocation<'_>) -> bool {
    let mut crt_static = false;
    for (key, value) in codegen_options(inv.hashed.iter().copied()) {
        if key.as_ref() == "target-feature" {
            for feat in value.unwrap_or_default().split(',') {
                match feat.trim() {
                    "+crt-static" => crt_static = true,
                    "-crt-static" => crt_static = false,
                    _ => {}
                }
            }
        }
    }
    crt_static
}

fn last_opt_level<'a>(inv: &'a Invocation<'a>) -> &'a str {
    codegen_options(inv.hashed.iter().copied())
        .filter_map(|(k, v)| (k.as_ref() == "opt-level").then_some(v).flatten())
        .last()
        .unwrap_or("0")
}

fn has_prefer_dynamic(inv: &Invocation<'_>) -> bool {
    codegen_options(inv.hashed.iter().copied()).any(|(key, _)| key.as_ref() == "prefer-dynamic")
}

fn forge_lto_enabled(forge_lto: Option<&str>) -> bool {
    forge_lto.is_some_and(|v| !matches!(v, "" | "0" | "local"))
}

fn uses_sanitizer_or_coverage(inv: &Invocation<'_>) -> bool {
    inv.hashed.iter().any(|&(flag, value)| {
        flag == "-Z" && same_flag_name(value.split_once('=').map_or(value, |(k, _)| k), "sanitizer")
    }) || codegen_options(inv.hashed.iter().copied()).any(|(key, value)| {
        key == "instrument-coverage" && !matches!(value, Some("no" | "n" | "off" | "false"))
    })
}

fn uses_build_std(inv: &Invocation<'_>, expanded: &[String]) -> bool {
    is_sysroot_crate(expanded)
        || inv.externs.iter().any(|e| {
            e.path.is_some()
                && matches!(extern_crate_name(e.spec), "core" | "alloc" | "std" | "compiler_builtins" | "panic_unwind" | "panic_abort")
        })
}

pub(crate) fn check_preflight(input: &PreflightInput<'_>) -> Result<PreflightOk, &'static str> {
    let inv = input.inv;
    if input.clippy { return Err("clippy"); }
    if !input.can_use_unstable { return Err("unstable options unavailable"); }
    if !matches!(input.host_os, "linux" | "macos") { return Err("unsupported host OS"); }
    let target = inv.target.unwrap_or(input.host_triple);
    if target != input.host_triple { return Err("cross target"); }
    let is_macos = match input.host_os {
        "macos" if target.ends_with("-apple-darwin") => true,
        "macos" => return Err("unsupported macOS target"),
        "linux" if target.ends_with("-unknown-linux-gnu") => false,
        "linux" => return Err("only Linux GNU supported"),
        _ => return Err("unsupported host OS"),
    };
    if !inv.emit.contains(&"link") { return Err("not a link unit"); }
    if inv.is_build_script(input.has_cargo_bin_name) { return Err("build script"); }
    if inv.crate_types.iter().any(|t| matches!(*t, "dylib" | "cdylib" | "staticlib" | "proc-macro")) {
        return Err("disallowed crate type");
    }
    if !inv.is_test && (inv.crate_types.is_empty() || !inv.crate_types.iter().all(|t| *t == "bin")) {
        return Err("not bin or test harness");
    }
    let opt_level = last_opt_level(inv);
    if !matches!(opt_level, "0" | "1") { return Err("opt-level > 1"); }
    if inv.has_explicit_lto() { return Err("lto enabled"); }
    if forge_lto_enabled(input.forge_lto) { return Err("forge lto enabled"); }
    if uses_sanitizer_or_coverage(inv) { return Err("sanitizer or coverage enabled"); }
    if inv.panic_abort || inv.explicit_panic.is_some_and(|p| p != "unwind") { return Err("panic != unwind"); }
    if target_feature_crt_static(inv) { return Err("crt-static enabled"); }
    if uses_build_std(inv, input.expanded) { return Err("build-std enabled"); }
    if has_prefer_dynamic(inv) { return Err("prefer-dynamic already set"); }
    if inv.externs.iter().any(|e| extern_has_force_modifier(e.spec)) { return Err("explicit --extern force: present"); }
    let sysroot = input.sysroot.ok_or("sysroot unknown")?;
    let rustlib_dir = sysroot.join("lib").join("rustlib").join(target).join("lib");
    if rustlib_dir.to_str().is_none_or(|s| s.contains(',')) {
        return Err("sysroot path contains comma or non-UTF-8");
    }
    Ok(PreflightOk { target: target.to_string(), is_macos, opt_level: opt_level.to_string(), rustlib_dir })
}

fn rustlib_has_dynamic_std(rustlib_dir: &Path, is_macos: bool) -> bool {
    let suffix = if is_macos { ".dylib" } else { ".so" };
    fs::read_dir(rustlib_dir).ok().is_some_and(|rd| {
        rd.flatten().any(|e| e.file_name().to_str().is_some_and(|s| s.starts_with("libstd-") && s.ends_with(suffix)))
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ThirdPartyMember {
    pub crate_name: String,
    pub rlib_path: PathBuf,
    pub native_dirs: Vec<(String, String)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ClosureResult {
    Empty,
    NonProcMacroDylibExtern,
    DenyListed(String),
    Ready {
        members: Vec<ThirdPartyMember>,
        native_dirs: Vec<(String, String)>,
    },
}

fn resolve_extern_rlib(path: &Path) -> Option<PathBuf> {
    let ext = path.extension().and_then(OsStr::to_str)?;
    if ext.eq_ignore_ascii_case("rlib") {
        Some(path.to_path_buf())
    } else if ext.eq_ignore_ascii_case("rmeta") {
        Some(path.with_extension("rlib"))
    } else {
        None
    }
}

pub(crate) fn compute_closure(inv: &Invocation<'_>) -> ClosureResult {
    let direct: Vec<(String, PathBuf)> = inv.externs.iter().filter_map(|e| e.path.map(|p| (e.spec.to_string(), PathBuf::from(p)))).collect();
    compute_closure_with(&direct, |p| p.is_file(), read_rlib_graph, is_proc_macro_dylib_fast)
}

/// Computes the maximal transitive third-party closure `T` and checks `DENY_LIST`.
pub(crate) fn compute_closure_with(
    direct_externs: &[(String, PathBuf)],
    rlib_exists: impl Fn(&Path) -> bool,
    read_graph: impl Fn(&Path) -> Option<CrateGraphRecord>,
    is_proc_macro_dylib: impl Fn(&Path) -> bool,
) -> ClosureResult {
    struct LoadedNode {
        crate_name: String,
        is_third_party: bool,
        has_ineligible_dep: bool,
        edges: Vec<PathBuf>,
        native_dirs: Vec<(String, String)>,
    }

    let (mut nodes, mut queue, mut queued) = (HashMap::new(), VecDeque::new(), HashSet::new());
    for (_, path) in direct_externs {
        if is_dylib_path(path) {
            if !is_proc_macro_dylib(path) {
                return ClosureResult::NonProcMacroDylibExtern;
            }
            continue;
        }
        if let Some(rlib) = resolve_extern_rlib(path) {
            let key = best_canonical(&rlib);
            if rlib_exists(&key) && queued.insert(key.clone()) {
                queue.push_back(key);
            }
        }
    }

    while let Some(rlib_key) = queue.pop_front() {
        let Some(rec) = read_graph(&rlib_key) else { continue };
        let mut has_ineligible_dep = rec.has_unknown_bare_extern;
        let mut edges = Vec::new();
        for (_, dep_path) in &rec.externs {
            if is_dylib_path(dep_path) {
                if !is_proc_macro_dylib(dep_path) {
                    has_ineligible_dep = true;
                }
                continue;
            }
            let Some(dep_rlib) = resolve_extern_rlib(dep_path) else {
                has_ineligible_dep = true;
                continue;
            };
            let dep_key = best_canonical(&dep_rlib);
            if !rlib_exists(&dep_key) {
                has_ineligible_dep = true;
                continue;
            }
            edges.push(dep_key.clone());
            if queued.insert(dep_key.clone()) {
                queue.push_back(dep_key);
            }
        }
        nodes.insert(rlib_key, LoadedNode { crate_name: rec.crate_name, is_third_party: rec.is_third_party, has_ineligible_dep, edges, native_dirs: rec.native_dirs });
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum State { Visiting, InT, NotInT }

    fn eval(key: &Path, nodes: &HashMap<PathBuf, LoadedNode>, memo: &mut HashMap<PathBuf, State>) -> bool {
        if let Some(&st) = memo.get(key) {
            return st == State::InT;
        }
        let Some(node) = nodes.get(key).filter(|n| n.is_third_party && !n.has_ineligible_dep) else {
            memo.insert(key.to_path_buf(), State::NotInT);
            return false;
        };
        memo.insert(key.to_path_buf(), State::Visiting);
        let all_ok = node.edges.iter().all(|dep| eval(dep, nodes, memo));
        memo.insert(key.to_path_buf(), if all_ok { State::InT } else { State::NotInT });
        all_ok
    }

    let mut memo = HashMap::new();
    let mut keys: Vec<PathBuf> = nodes.keys().cloned().collect();
    keys.sort();
    for key in &keys {
        eval(key, &nodes, &mut memo);
    }

    let mut members: Vec<ThirdPartyMember> = keys
        .into_iter()
        .filter(|k| memo.get(k) == Some(&State::InT))
        .filter_map(|k| {
            let n = nodes.get(&k)?;
            Some(ThirdPartyMember { crate_name: n.crate_name.clone(), rlib_path: k, native_dirs: n.native_dirs.clone() })
        })
        .collect();
    if members.is_empty() {
        return ClosureResult::Empty;
    }
    members.sort_by(|a, b| a.crate_name.cmp(&b.crate_name).then_with(|| a.rlib_path.cmp(&b.rlib_path)));
    if let Some(bad) = members.iter().find(|m| DENY_LIST.contains(&m.crate_name.replace('-', "_").as_str())) {
        return ClosureResult::DenyListed(bad.crate_name.clone());
    }

    let (mut seen_dirs, mut native_dirs) = (HashSet::new(), Vec::new());
    for pair in members.iter().flat_map(|m| &m.native_dirs) {
        if seen_dirs.insert(pair.clone()) {
            native_dirs.push(pair.clone());
        }
    }
    ClosureResult::Ready { members, native_dirs }
}

/// Wrapper crate source using `forge_dep_<i>` aliases so duplicate crate names never collide.
pub(crate) fn generate_dylib_source(member_count: usize) -> String {
    let mut src = String::with_capacity(32 + member_count * 32);
    src.push_str("#![allow(warnings)]\n");
    for i in 0..member_count {
        let _ = writeln!(src, "extern crate forge_dep_{i} as _;");
    }
    src
}

pub(crate) fn dylib_filename(short_hash: &str, is_macos: bool) -> String {
    format!("libforge_devdeps-{short_hash}.{}", if is_macos { "dylib" } else { "so" })
}

/// Resolves the shared `target/<profile>/deps` directory across classic, example, and per-unit build layouts.
pub(crate) fn resolve_deps_dir(out_dir: &Path, dep_dirs: &[&str]) -> PathBuf {
    if out_dir.file_name() == Some(OsStr::new("deps")) {
        return out_dir.to_path_buf();
    }
    // Cargo's per-unit build-dir layout: `<profile>/build/<pkg>/<hash>/out`.
    if out_dir.file_name() == Some(OsStr::new("out"))
        && let Some(build_dir) = out_dir.parent().and_then(Path::parent).and_then(Path::parent)
        && build_dir.file_name() == Some(OsStr::new("build"))
        && let Some(profile_dir) = build_dir.parent()
    {
        return profile_dir.join("deps");
    }
    let profile_dir = out_dir.parent();
    for d in dep_dirs {
        let p = Path::new(d);
        if p.file_name() == Some(OsStr::new("deps")) && (p.parent() == Some(out_dir) || (profile_dir.is_some() && p.parent() == profile_dir)) {
            return p.to_path_buf();
        }
    }
    let child_deps = out_dir.join("deps");
    if child_deps.is_dir() { child_deps } else { out_dir.to_path_buf() }
}

fn relative_path(from_dir: &Path, to_dir: &Path) -> Option<String> {
    let (from, to) = (best_canonical(from_dir), best_canonical(to_dir));
    let (from_comps, to_comps): (Vec<Component<'_>>, Vec<Component<'_>>) = (from.components().collect(), to.components().collect());
    if from_comps.first() != to_comps.first() {
        return None;
    }
    let common = from_comps.iter().zip(&to_comps).take_while(|(a, b)| a == b).count();
    let mut parts: Vec<&str> = vec![".."; from_comps.len() - common];
    for comp in &to_comps[common..] {
        parts.push(comp.as_os_str().to_str()?);
    }
    Some(parts.join("/"))
}

/// Deduplicated rpaths covering `deps/`, `<profile>/`, `<profile>/examples/`, sysroot `lib/`,
/// and an optional absolute `deps_dir` fallback (for external `build.build-dir`).
pub(crate) fn compute_rpaths(out_dir: &Path, deps_dir: &Path, rustlib_dir: &Path, is_macos: bool) -> Option<Vec<String>> {
    let origin = if is_macos { "@loader_path" } else { "$ORIGIN" };
    let mut entries = Vec::with_capacity(5);
    let mut push_unique = |entry: String| -> bool {
        if entry.contains(',') {
            return false;
        }
        if !entries.contains(&entry) {
            entries.push(entry);
        }
        true
    };

    if let Some(rel) = relative_path(out_dir, deps_dir) {
        if rel.is_empty() {
            if !push_unique(origin.to_string()) || !push_unique(format!("{origin}/deps")) {
                return None;
            }
        } else if !push_unique(format!("{origin}/{rel}"))
            || !push_unique(origin.to_string())
            || !push_unique(format!("{origin}/deps"))
            || !push_unique(format!("{origin}/../deps"))
        {
            return None;
        }
    } else if !push_unique(deps_dir.to_str()?.to_string()) {
        return None;
    }
    if !push_unique(rustlib_dir.to_str()?.to_string()) {
        return None;
    }
    // Optional absolute fallback: omitted if it contains `,` (which `-Wl,-rpath,` would split).
    let abs_deps = if deps_dir.is_absolute() { deps_dir.to_path_buf() } else { best_canonical(deps_dir) };
    if abs_deps.is_absolute() && let Some(abs) = abs_deps.to_str() {
        push_unique(abs.to_string());
    }
    Some(entries)
}

fn collect_propagated_codegen_flags(inv: &Invocation<'_>) -> Vec<(String, Option<String>)> {
    codegen_options(inv.hashed.iter().copied())
        .filter(|(k, _)| DYLIB_CODEGEN_KEYS.contains(&k.as_ref()))
        .map(|(k, v)| (k.into_owned(), v.map(str::to_owned)))
        .collect()
}

fn user_linker_flags(inv: &Invocation<'_>) -> Vec<String> {
    codegen_options(inv.hashed.iter().copied())
        .filter(|(k, _)| matches!(k.as_ref(), "linker" | "linker-flavor" | "linker-features"))
        .filter_map(|(k, v)| v.map(|val| format!("-C{k}={val}")))
        .collect()
}

fn extract_injected_linker_flags(extra: &[String]) -> Vec<String> {
    extra
        .iter()
        .filter(|arg| {
            ["-Clinker=", "-Clinker-flavor=", "-Clinker-features=", "-Clink-arg=-B", "-Clink-arg=-fuse-ld="]
                .iter()
                .any(|p| arg.starts_with(p))
        })
        .cloned()
        .collect()
}

/// Checkout-path-independent content hash for closure `T` and toolchain/codegen/linker settings.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_t_hash(
    rustc_id: &str,
    backend_id: &str,
    target: &str,
    opt_level: &str,
    inv: &Invocation<'_>,
    linker_flags: &[String],
    members: &[ThirdPartyMember],
    native_dirs: &[(String, String)],
) -> String {
    let mut h = Hasher::derive_key("forge dev-dylib v1");
    for f in [rustc_id, backend_id, target, opt_level] {
        h.field(f);
    }
    for (k, v) in collect_propagated_codegen_flags(inv) {
        h.field(&k);
        h.field(v.as_deref().unwrap_or(""));
    }
    let user_linker = user_linker_flags(inv);
    for flags in [linker_flags, user_linker.as_slice()] {
        h.field(flags.len().to_string());
        for lf in flags {
            h.field(lf);
        }
    }
    let mut keyed_members: Vec<(&str, String)> = members.iter().map(|m| (m.crate_name.as_str(), extern_id(&m.rlib_path).0)).collect();
    keyed_members.sort();
    h.field(keyed_members.len().to_string());
    for (name, id) in &keyed_members {
        h.field(name);
        h.field(id);
    }
    let mut sorted_dir_kinds: BTreeMap<&str, usize> = BTreeMap::new();
    for (k, _) in native_dirs {
        *sorted_dir_kinds.entry(k.as_str()).or_default() += 1;
    }
    for (k, count) in sorted_dir_kinds {
        h.field(k);
        h.field(count.to_string());
    }
    h.hex()
}

pub(crate) fn fallback_marker_path(cache_dir: &Path, t_hash: &str) -> PathBuf {
    cache_dir.join(format!("{FALLBACK_PREFIX}{}", t_hash.get(..24).unwrap_or(t_hash)))
}

pub(crate) fn has_fresh_fallback_marker(path: &Path) -> bool {
    let Ok(md) = fs::metadata(path) else { return false };
    if !md.is_file() {
        return false;
    }
    if md.modified().ok().and_then(|t| SystemTime::now().duration_since(t).ok()).is_some_and(|age| age > FALLBACK_TTL) {
        let _ = fs::remove_file(path);
        return false;
    }
    true
}

pub(crate) fn write_fallback_marker(path: &Path, note: &str) {
    let Some(dir) = path.parent() else { return };
    if store::create_private_dir_all(dir).is_ok() && write_file_atomic(path, note.as_bytes()).is_ok() {
        prune_cache_dir(dir, FALLBACK_PREFIX, Some(FALLBACK_TTL), MAX_FALLBACK_ENTRIES);
    }
}

fn prune_cache_dir(dir: &Path, prefix: &str, ttl: Option<Duration>, max_entries: usize) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    let now = SystemTime::now();
    let mut kept = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        if !name.to_str().is_some_and(|s| s.starts_with(prefix) && !s.contains(".forge-tmp-")) {
            continue;
        }
        let Ok(md) = entry.metadata() else { continue };
        if !md.is_file() {
            continue;
        }
        let mtime = md.modified().unwrap_or(UNIX_EPOCH);
        if ttl.is_some_and(|t| now.duration_since(mtime).is_ok_and(|age| age > t)) {
            let _ = fs::remove_file(entry.path());
        } else {
            kept.push((entry.path(), mtime));
        }
    }
    if kept.len() > max_entries {
        kept.sort_by_key(|(_, mtime)| *mtime);
        let drop_n = kept.len() - max_entries;
        for (path, _) in kept.into_iter().take(drop_n) {
            let _ = fs::remove_file(path);
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DevDylibFallback {
    pub injected_flags: Vec<String>,
    pub marker_path: PathBuf,
    pub dylib_hash: String,
}

pub(crate) enum PrepareOutcome {
    Inactive,
    SkippedWithNote { note: String, detail: String },
    Ready { fallback: DevDylibFallback, dylib_built: bool, member_count: usize },
}

pub(crate) fn strip_injected_flags(extra: &[String], injected: &[String]) -> Option<Vec<String>> {
    if injected.is_empty() || injected.len() > extra.len() {
        return None;
    }
    let pos = extra.windows(injected.len()).position(|w| w == injected)?;
    let mut out = Vec::with_capacity(extra.len() - injected.len());
    out.extend_from_slice(&extra[..pos]);
    out.extend_from_slice(&extra[pos + injected.len()..]);
    Some(out)
}

pub(crate) fn is_dev_dylib_failure(stderr: &[u8]) -> bool {
    if is_linker_failure(stderr) {
        return true;
    }
    let text = String::from_utf8_lossy(stderr);
    const PATTERNS: &[&str] = &[
        "forge_devdeps", "cannot satisfy dependencies so", "cannot prefer dynamic",
        "multiple matching crates", "found invalid metadata files for crate",
        "E0460", "E0463", "E0464", "E0465", "E0519",
    ];
    text.lines().any(|line| {
        PATTERNS.iter().any(|p| line.contains(p)) || (line.contains("error") && (line.contains("dylib") || line.contains("dynamic linking")))
    })
}

#[derive(Debug)]
enum BuildError {
    /// Deterministic rustc build/link failure (recorded in negative cache).
    Rustc(String),
    /// Transient local I/O or spawn failure (not negatively cached).
    Local(String),
}

#[allow(clippy::too_many_arguments)]
fn build_dev_dylib(
    ctx: &Ctx,
    inv: &Invocation<'_>,
    preflight: &PreflightOk,
    compiler: &[String],
    sdkroot: Option<&str>,
    uses_forge: bool,
    bootstrap: bool,
    linker_flags: &[String],
    members: &[ThirdPartyMember],
    native_dirs: &[(String, String)],
    short_hash: &str,
    dylib_name: &str,
    global_cache_path: Option<&Path>,
    deps_dylib_path: &Path,
) -> Result<(), BuildError> {
    let build_dir = PrivateDir::new("dev-dylib").map_err(|e| BuildError::Local(format!("temp dir failed: {e}")))?;
    let src_path = build_dir.path().join("forge_devdeps.rs");
    fs::write(&src_path, generate_dylib_source(members.len()).as_bytes())
        .map_err(|e| BuildError::Local(format!("write source failed: {e}")))?;

    let mut cmd = Command::new(&compiler[0]);
    cmd.args(&compiler[1..]).args([
        "--edition=2021", "--crate-name", "forge_devdeps", "--crate-type", "dylib",
        "-C", "prefer-dynamic", "-C", &format!("metadata={short_hash}"),
        "-C", &format!("extra-filename=-{short_hash}"), "-C", &format!("opt-level={}", preflight.opt_level),
    ]);
    cmd.arg("--out-dir").arg(build_dir.path());
    if uses_forge && let Some(backend) = ctx.backend.as_deref() {
        cmd.arg(format!("-Zcodegen-backend={backend}"));
    }
    if let Some((_, sysroot_arg)) = inv.hashed.iter().rev().find(|(flag, _)| *flag == "--sysroot") {
        cmd.arg("--sysroot").arg(sysroot_arg);
    }
    for (k, v) in collect_propagated_codegen_flags(inv) {
        cmd.arg(match v { Some(val) => format!("-C{k}={val}"), None => format!("-C{k}") });
    }
    cmd.args(linker_flags).args(user_linker_flags(inv));
    cmd.arg(if preflight.is_macos {
        format!("-Clink-arg=-Wl,-install_name,@rpath/{dylib_name}")
    } else {
        format!("-Clink-arg=-Wl,-soname,{dylib_name}")
    });

    let dep_dirs: BTreeSet<&str> = inv.dep_dirs.iter().copied().chain(members.iter().filter_map(|m| m.rlib_path.parent().and_then(Path::to_str))).collect();
    for d in dep_dirs {
        cmd.arg("-L").arg(format!("dependency={d}"));
    }
    let native_seen: BTreeSet<(&str, &str)> = native_dirs.iter().map(|(k, d)| (k.as_str(), d.as_str())).chain(inv.search_dirs.iter().copied()).collect();
    for (k, d) in native_seen {
        cmd.arg("-L").arg(if k == "all" { d.to_string() } else { format!("{k}={d}") });
    }
    // Include sibling `.rmeta` when present (required for `-Zembed-metadata=no` stub rlibs).
    for (i, m) in members.iter().enumerate() {
        let p = m.rlib_path.to_str().ok_or_else(|| BuildError::Local("non-UTF-8 rlib path".to_string()))?;
        cmd.arg("--extern").arg(format!("forge_dep_{i}={p}"));
        let rmeta = m.rlib_path.with_extension("rmeta");
        if rmeta.is_file() && let Some(s) = rmeta.to_str() {
            cmd.arg("--extern").arg(format!("forge_dep_{i}={s}"));
        }
    }
    cmd.arg(&src_path);

    if bootstrap {
        cmd.env("RUSTC_BOOTSTRAP", "1");
    }
    if let Some(sdk) = sdkroot {
        cmd.env("SDKROOT", sdk);
    }
    cmd.env_remove(LLVM_CODEGEN_ENV).env_remove("__FORGE_LAZY_LIB");
    for name in FRONT_END_ONLY_ENV {
        cmd.env_remove(name);
    }
    crate::s3::strip_child_env(&mut cmd);

    let output = cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).output()
        .map_err(|e| BuildError::Local(format!("failed to spawn rustc: {e}")))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let first_err = stderr.lines().find(|l| l.contains("error")).or_else(|| stderr.lines().find(|l| !l.trim().is_empty())).unwrap_or("rustc exited with non-zero status");
        return Err(BuildError::Rustc(first_err.trim().to_string()));
    }

    let built = build_dir.path().join(dylib_name);
    if !built.is_file() {
        return Err(BuildError::Rustc(format!("expected dylib output missing: {dylib_name}")));
    }
    if let Some(cache_path) = global_cache_path {
        if let Some(p) = cache_path.parent() {
            let _ = store::create_private_dir_all(p);
        }
        if publish_dylib_atomic(&built, cache_path).is_ok() {
            if let Some(p) = cache_path.parent() {
                prune_cache_dir(p, "libforge_devdeps-", None, MAX_CACHED_DYLIBS);
            }
            return publish_dylib_atomic(cache_path, deps_dylib_path).map_err(|e| BuildError::Local(format!("publish dylib failed: {e}")));
        }
    }
    publish_dylib_atomic(&built, deps_dylib_path).map_err(|e| BuildError::Local(format!("publish dylib failed: {e}")))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_link(
    ctx: &Ctx,
    inv: &Invocation<'_>,
    compiler: &[String],
    expanded: &[String],
    extra: &[String],
    sdkroot: Option<&str>,
    uses_forge: bool,
    bootstrap: bool,
    clippy: bool,
    cache_dir: &Path,
) -> PrepareOutcome {
    if !ctx.dev_dylib {
        return PrepareOutcome::Inactive;
    }
    let forge_lto = std::env::var("FORGE_LTO").ok();
    let Ok(preflight) = check_preflight(&PreflightInput {
        host_os: std::env::consts::OS,
        host_triple: &ctx.host,
        inv,
        expanded,
        has_cargo_bin_name: std::env::var_os("CARGO_BIN_NAME").is_some(),
        can_use_unstable: ctx.can_use_dev_dylib_unstable(uses_forge),
        clippy,
        sysroot: rustc_sysroot(ctx, inv, compiler.last().map(String::as_str)),
        forge_lto: forge_lto.as_deref(),
    }) else {
        return PrepareOutcome::Inactive;
    };
    if !rustlib_has_dynamic_std(&preflight.rustlib_dir, preflight.is_macos) {
        return PrepareOutcome::Inactive;
    }

    let (members, native_dirs) = match compute_closure(inv) {
        ClosureResult::Empty | ClosureResult::NonProcMacroDylibExtern => return PrepareOutcome::Inactive,
        ClosureResult::DenyListed(bad) => {
            return PrepareOutcome::SkippedWithNote {
                note: format!("forge: dev-dylib skipped for `{}`: `{bad}` uses link-section registration; using static link", inv.crate_name),
                detail: format!("deny-listed:{bad}"),
            };
        }
        ClosureResult::Ready { members, native_dirs } => (members, native_dirs),
    };

    let deps_dir = resolve_deps_dir(inv.out_dir, &inv.dep_dirs);
    let Some(rpaths) = compute_rpaths(inv.out_dir, &deps_dir, &preflight.rustlib_dir, preflight.is_macos) else {
        return PrepareOutcome::Inactive;
    };

    let linker_flags = extract_injected_linker_flags(extra);
    let backend_id = if uses_forge { ctx.backend_id.as_str() } else { "llvm" };
    let t_hash = compute_t_hash(&ctx.rustc_id, backend_id, &preflight.target, &preflight.opt_level, inv, &linker_flags, &members, &native_dirs);
    let marker_path = fallback_marker_path(cache_dir, &t_hash);
    if has_fresh_fallback_marker(&marker_path) {
        return PrepareOutcome::Inactive;
    }

    let short_hash = &t_hash[..16];
    let dylib_name = dylib_filename(short_hash, preflight.is_macos);
    let deps_dylib_path = deps_dir.join(&dylib_name);
    let global_cache_dir = (!ctx.no_store).then(|| cache_dir.join("dev-dylib"));
    let global_cache_path = global_cache_dir.as_ref().map(|d| d.join(&dylib_name));

    let mut dylib_built = false;
    if !deps_dylib_path.is_file() {
        let lock_dir = global_cache_dir.clone().unwrap_or_else(|| deps_dir.join(".forge-ids"));
        let _ = store::create_private_dir_all(&lock_dir);
        let _lock = File::options()
            .read(true).write(true).create(true).truncate(false)
            .open(lock_dir.join(format!("dev-dylib-{short_hash}.lock")))
            .ok()
            .and_then(|f| LockedFile::exclusive(f).ok());

        // Re-check marker and artifact after acquiring the lock so parallel links reuse the outcome.
        if has_fresh_fallback_marker(&marker_path) {
            return PrepareOutcome::Inactive;
        }
        if !deps_dylib_path.is_file() {
            let restored = global_cache_path.as_deref().is_some_and(|p| p.is_file() && publish_dylib_atomic(p, &deps_dylib_path).is_ok());
            if !restored {
                match build_dev_dylib(
                    ctx, inv, &preflight, compiler, sdkroot, uses_forge, bootstrap,
                    &linker_flags, &members, &native_dirs, short_hash, &dylib_name,
                    global_cache_path.as_deref(), &deps_dylib_path,
                ) {
                    Ok(()) => dylib_built = true,
                    Err(err) => {
                        let (err, persistent) = match err { BuildError::Rustc(e) => (e, true), BuildError::Local(e) => (e, false) };
                        let note = format!("forge: dev-dylib build failed for `{}`, falling back to static link ({err})", inv.crate_name);
                        if persistent {
                            write_fallback_marker(&marker_path, &format!("{note}\n"));
                        }
                        return PrepareOutcome::SkippedWithNote {
                            note,
                            detail: format!("{}:{err}", if persistent { "build-failed" } else { "build-io-failed" }),
                        };
                    }
                }
            }
        }
    }

    let Some(dylib_str) = deps_dylib_path.to_str() else { return PrepareOutcome::Inactive };
    let mut injected_flags = Vec::with_capacity(2 + rpaths.len());
    injected_flags.push("-Zunstable-options".to_string());
    injected_flags.push(format!("--extern=force:forge_devdeps={dylib_str}"));
    injected_flags.extend(rpaths.into_iter().map(|rp| format!("-Clink-arg=-Wl,-rpath,{rp}")));

    PrepareOutcome::Ready {
        fallback: DevDylibFallback { injected_flags, marker_path, dylib_hash: short_hash.to_string() },
        dylib_built,
        member_count: members.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_inv<'a>(args: &[&'a str]) -> Invocation<'a> {
        Invocation::parse(args.iter().copied()).expect("valid compilation invocation")
    }

    fn proj_out_dir(sub: &str) -> String {
        std::env::temp_dir().join("proj/target/debug").join(sub).to_string_lossy().into_owned()
    }

    fn base_bin_args(out_dir: &str) -> Vec<&str> {
        vec!["--crate-name", "app", "src/main.rs", "--crate-type", "bin", "--emit=dep-info,link", "--out-dir", out_dir]
    }

    fn run_preflight(host_os: &str, host_triple: &str, args: &[&str], bin_name: bool, forge_lto: Option<&str>) -> Result<PreflightOk, &'static str> {
        let expanded: Vec<String> = args.iter().map(|s| (*s).to_string()).collect();
        let inv = parse_inv(args);
        check_preflight(&PreflightInput {
            host_os, host_triple, inv: &inv, expanded: &expanded, has_cargo_bin_name: bin_name,
            can_use_unstable: true, clippy: false, sysroot: Some(Path::new("/opt/rust/sysroot")), forge_lto,
        })
    }

    #[test]
    fn toggle_and_third_party_classification() {
        for off in [None, Some(""), Some("0"), Some("false"), Some("off"), Some("no"), Some("auto")] {
            assert!(!parse_toggle(off), "{off:?}");
        }
        for on in ["1", "true", "TRUE", "on", "yes"] {
            assert!(parse_toggle(Some(on)), "{on}");
        }
        let dir = store::test_dir("dev-dylib-third-party");
        let (ws, ws_member, patch_outside, ch) = (dir.join("workspace"), dir.join("workspace/crates/core"), dir.join("patched-serde"), dir.join("cargo-home"));
        let (reg, git) = (ch.join("registry/src/index.crates.io-abc/serde-1.0.215"), ch.join("git/checkouts/foo-1234/deadbeef"));
        let (ci_ch, ci_reg) = (ws.join(".cargo"), ws.join(".cargo/registry/src/idx/itoa-1.0.0"));
        for p in [&ws_member, &patch_outside, &reg, &git, &ci_reg] { fs::create_dir_all(p).unwrap(); }
        for (manifest, root, home, primary, want) in [
            (Some(reg.as_path()), Some(ws.as_path()), Some(ch.as_path()), false, true),
            (Some(git.as_path()), Some(ws.as_path()), Some(ch.as_path()), false, true),
            (Some(reg.as_path()), Some(ws.as_path()), Some(ch.as_path()), true, false),
            (Some(ws_member.as_path()), Some(ws.as_path()), Some(ch.as_path()), false, false),
            (Some(patch_outside.as_path()), Some(ws.as_path()), Some(ch.as_path()), false, false),
            (Some(reg.as_path()), Some(reg.as_path()), Some(ch.as_path()), false, false),
            (None, Some(ws.as_path()), Some(ch.as_path()), false, false),
            (Some(Path::new("crates/foo")), Some(ws.as_path()), Some(ch.as_path()), false, false),
            (Some(ci_reg.as_path()), Some(ws.as_path()), Some(ci_ch.as_path()), false, true),
        ] {
            assert_eq!(is_third_party_crate(manifest, root, home, primary), want, "{manifest:?}");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn graph_record_round_trips_and_validates() {
        let rec = CrateGraphRecord {
            crate_name: "dep_b".into(), is_third_party: true, has_unknown_bare_extern: false,
            externs: vec![("dep_a".into(), PathBuf::from("/tmp/deps/libdep_a-111.rmeta"))],
            native_dirs: vec![("native".into(), "/tmp/build/out".into())], native_libs: vec!["static=foo".into()],
        };
        let text = serialize_graph(&rec).unwrap();
        assert!(is_graph_record("/deps/.forge-ids/libdep_b-222.rlib.forge-graph", text.as_bytes()));
        assert!(!is_graph_record("/deps/libdep_b-222.rlib.forge-graph", text.as_bytes()));
        assert_eq!((parse_graph_text(&text), parse_graph_text("bad-header\n")), (Some(rec), None));
    }

    #[test]
    fn preflight_gates_os_target_crate_type_and_flags() {
        let (deps_out, lin, mac) = (proj_out_dir("deps"), "x86_64-unknown-linux-gnu", "aarch64-apple-darwin");
        let check = |os: &str, triple: &str, extra: &[&str], lto: Option<&str>| {
            let mut args = base_bin_args(&deps_out);
            args.extend_from_slice(extra);
            run_preflight(os, triple, &args, true, lto)
        };
        for (os, triple, extra, lto) in [
            ("linux", lin, &[][..], None), ("linux", lin, &["-Copt-level=1"][..], None),
            ("macos", mac, &[][..], None), ("macos", mac, &["-C", "opt-level=1"][..], None),
            ("macos", mac, &["-Clto=off"][..], None), ("linux", lin, &["-Ctarget-feature=+crt-static,-crt-static"][..], None),
            ("macos", mac, &["-Cinstrument-coverage=off"][..], None),
            ("linux", lin, &[][..], Some("0")), ("linux", lin, &[][..], Some("")), ("linux", lin, &[][..], Some("local")),
        ] {
            assert!(check(os, triple, extra, lto).is_ok(), "{os} {extra:?} lto={lto:?}");
        }
        for (os, triple, extra, lto, err) in [
            ("windows", "x86_64-pc-windows-msvc", &[][..], None, "unsupported host OS"),
            ("linux", "x86_64-unknown-linux-musl", &[][..], None, "only Linux GNU supported"),
            ("macos", mac, &["--target", lin][..], None, "cross target"),
            ("macos", mac, &["-Copt-level=2"][..], None, "opt-level > 1"), ("macos", mac, &["-Copt-level=3"][..], None, "opt-level > 1"),
            ("macos", mac, &["-Copt-level=s"][..], None, "opt-level > 1"), ("macos", mac, &["-Copt-level=z"][..], None, "opt-level > 1"),
            ("macos", mac, &["-Clto=thin"][..], None, "lto enabled"), ("macos", mac, &["-Clto"][..], None, "lto enabled"),
            ("macos", mac, &["-Cpanic=abort"][..], None, "panic != unwind"), ("linux", lin, &["-Ctarget-feature=+crt-static"][..], None, "crt-static enabled"),
            ("macos", mac, &["-Cprefer-dynamic"][..], None, "prefer-dynamic already set"),
            ("macos", mac, &["--extern", "force:foo=/tmp/libfoo.dylib"][..], None, "explicit --extern force: present"),
            ("macos", mac, &["--extern", "std=/tmp/libstd-123.rlib"][..], None, "build-std enabled"),
            ("linux", lin, &[][..], Some("1"), "forge lto enabled"), ("linux", lin, &[][..], Some("auto"), "forge lto enabled"), ("linux", lin, &[][..], Some("fat"), "forge lto enabled"),
            ("macos", mac, &["-Zsanitizer=address"][..], None, "sanitizer or coverage enabled"), ("macos", mac, &["-Z", "sanitizer=thread"][..], None, "sanitizer or coverage enabled"),
            ("macos", mac, &["-Cinstrument-coverage"][..], None, "sanitizer or coverage enabled"), ("macos", mac, &["-C", "instrument-coverage=all"][..], None, "sanitizer or coverage enabled"),
            ("macos", mac, &["-Cinstrument_coverage=yes"][..], None, "sanitizer or coverage enabled"),
        ] {
            assert_eq!(check(os, triple, extra, lto), Err(err), "{os} {extra:?} lto={lto:?}");
        }
        assert!(run_preflight("macos", mac, &["--crate-name", "ws", "src/lib.rs", "--crate-type", "lib", "--test", "--emit=dep-info,link", "--out-dir", &deps_out], false, None).is_ok());
        for ty in ["lib", "rlib", "dylib", "cdylib", "staticlib", "proc-macro"] {
            assert!(run_preflight("macos", mac, &["--crate-name", "foo", "src/lib.rs", "--crate-type", ty, "--emit=dep-info,link", "--out-dir", &deps_out], false, None).is_err(), "{ty}");
        }
        let bs_out = proj_out_dir("build/foo");
        assert_eq!(run_preflight("macos", mac, &["--crate-name", "build_script_build", "build.rs", "--crate-type", "bin", "--emit=dep-info,link", "--out-dir", &bs_out], false, None), Err("build script"));
    }

    #[test]
    fn closure_excludes_workspace_and_dependents_and_checks_denylist() {
        let p = |name: &str| PathBuf::from(format!("/fake/deps/{name}"));
        let rec = |crate_name: &str, tp: bool, externs: &[(&str, &str)]| CrateGraphRecord {
            crate_name: crate_name.into(), is_third_party: tp, externs: externs.iter().map(|(s, f)| ((*s).into(), p(f))).collect(),
            has_unknown_bare_extern: false, native_dirs: Vec::new(), native_libs: Vec::new(),
        };
        let graphs = HashMap::from([
            (p("libdep_a-1.rlib"), rec("dep_a", true, &[])),
            (p("libdep_b-2.rlib"), rec("dep_b", true, &[("dep_a", "libdep_a-1.rmeta"), ("pm_derive", "libpm_derive-9.dylib")])),
            (p("libsyn-100.rlib"), rec("syn", true, &[])),
            (p("libsyn-200.rlib"), rec("syn", true, &[])),
            (p("libpatched_local-3.rlib"), rec("patched_local", false, &[])),
            (p("libtp_above_patch-4.rlib"), rec("tp_above_patch", true, &[("patched_local", "libpatched_local-3.rmeta"), ("dep_a", "libdep_a-1.rmeta")])),
            (p("libws_lib-5.rlib"), rec("ws_lib", false, &[("dep_b", "libdep_b-2.rmeta"), ("syn1", "libsyn-100.rmeta"), ("syn2", "libsyn-200.rmeta"), ("tp_above_patch", "libtp_above_patch-4.rmeta")])),
        ]);
        let ClosureResult::Ready { members, .. } = compute_closure_with(
            &[("ws_lib".into(), p("libws_lib-5.rlib"))], |path| graphs.contains_key(path), |path| graphs.get(path).cloned(),
            |path| path.file_name().and_then(OsStr::to_str) == Some("libpm_derive-9.dylib"),
        ) else { panic!("expected Ready closure") };
        let names: Vec<(&str, PathBuf)> = members.iter().map(|m| (m.crate_name.as_str(), m.rlib_path.clone())).collect();
        assert_eq!(names, [("dep_a", p("libdep_a-1.rlib")), ("dep_b", p("libdep_b-2.rlib")), ("syn", p("libsyn-100.rlib")), ("syn", p("libsyn-200.rlib"))]);
        let src = generate_dylib_source(members.len());
        assert!(src.contains("extern crate forge_dep_2 as _;") && src.contains("extern crate forge_dep_3 as _;"));
        for denied in DENY_LIST {
            let mut g2 = graphs.clone();
            g2.insert(p("libbad-7.rlib"), rec(denied, true, &[]));
            g2.insert(p("libws_bad-8.rlib"), rec("ws_bad", false, &[("bad", "libbad-7.rmeta")]));
            let r2 = compute_closure_with(&[("ws_bad".into(), p("libws_bad-8.rlib"))], |path| g2.contains_key(path), |path| g2.get(path).cloned(), |_| false);
            assert_eq!(r2, ClosureResult::DenyListed((*denied).to_string()));
        }
    }

    #[test]
    fn rpaths_across_layouts_and_platforms() {
        let dir = store::test_dir("dev-dylib-rpaths");
        let (debug, deps, examples, unit_out, rustlib, comma_deps) = (
            dir.join("target/debug"), dir.join("target/debug/deps"), dir.join("target/debug/examples"),
            dir.join("target/debug/build/app/deadbeef/out"), dir.join("sysroot/lib/rustlib/host/lib"), dir.join("a,b/target/debug/deps"),
        );
        for p in [&deps, &examples, &unit_out, &rustlib, &comma_deps] {
            fs::create_dir_all(p).unwrap();
        }
        assert_eq!(resolve_deps_dir(&unit_out, &[]), deps);
        let (rl, ds) = (rustlib.to_string_lossy().into_owned(), deps.to_string_lossy().into_owned());
        for (out, is_macos, want) in [
            (&deps, true, vec!["@loader_path", "@loader_path/deps", &rl, &ds]),
            (&debug, true, vec!["@loader_path/deps", "@loader_path", "@loader_path/../deps", &rl, &ds]),
            (&examples, true, vec!["@loader_path/../deps", "@loader_path", "@loader_path/deps", &rl, &ds]),
            (&unit_out, true, vec!["@loader_path/../../../../deps", "@loader_path", "@loader_path/deps", "@loader_path/../deps", &rl, &ds]),
            (&deps, false, vec!["$ORIGIN", "$ORIGIN/deps", &rl, &ds]),
            (&examples, false, vec!["$ORIGIN/../deps", "$ORIGIN", "$ORIGIN/deps", &rl, &ds]),
            (&unit_out, false, vec!["$ORIGIN/../../../../deps", "$ORIGIN", "$ORIGIN/deps", "$ORIGIN/../deps", &rl, &ds]),
        ] {
            assert_eq!(compute_rpaths(out, &deps, &rustlib, is_macos).unwrap(), want);
        }
        assert_eq!(compute_rpaths(&comma_deps, &comma_deps, &rustlib, false).unwrap(), vec!["$ORIGIN", "$ORIGIN/deps", &rl]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fallback_cache_failure_classifier_t_hash_and_strip_flags() {
        let dir = store::test_dir("dev-dylib-neg-cache");
        let marker = fallback_marker_path(&dir, "0123456789abcdef0123456789abcdef");
        assert!(!has_fresh_fallback_marker(&marker));
        write_fallback_marker(&marker, "forge: dev-dylib failed\n");
        assert!(has_fresh_fallback_marker(&marker) && marker.file_name().unwrap().to_string_lossy().starts_with(FALLBACK_PREFIX));
        let _ = fs::remove_dir_all(&dir);

        for (stderr, want) in [
            (&b"error: cannot satisfy dependencies so `foo` only shows up once\n"[..], true),
            (&b"error: linking with `cc` failed: exit status: 1\n"[..], true),
            (&b"error[E0464]: multiple matching crates for `forge_devdeps`\n"[..], true),
            (&b"error[E0308]: mismatched types\n  --> src/main.rs:3:5\n"[..], false),
        ] {
            assert_eq!(is_dev_dylib_failure(stderr), want);
        }

        let deps_out = proj_out_dir("deps");
        let hash = |extra: &[&str]| {
            let mut args = base_bin_args(&deps_out);
            args.extend_from_slice(extra);
            compute_t_hash("rustc 1.0", "llvm", "x86_64-unknown-linux-gnu", "0", &parse_inv(&args), &[], &[], &[])
        };
        let (base, linker, flavor, features) = (hash(&[]), hash(&["-Clinker=clang"]), hash(&["-Clinker-flavor=gnu-lld-cc"]), hash(&["-Clinker-features=-lld"]));
        assert_eq!(base, hash(&["-Copt-level=0"]));
        assert!(base != linker && base != flavor && base != features && linker != hash(&["-Clinker=gcc"]) && linker != flavor);

        let extra: Vec<String> = ["-Zcodegen-backend=/path/plugin.dylib", "-Zunstable-options", "--extern=force:forge_devdeps=/tmp/libforge_devdeps-1234.dylib", "-Clink-arg=-Wl,-rpath,@loader_path", "-Cincremental=/tmp/incr"].into_iter().map(String::from).collect();
        let injected: Vec<String> = extra[1..4].to_vec();
        assert_eq!(strip_injected_flags(&extra, &injected), Some(vec![extra[0].clone(), extra[4].clone()]));
    }
}
