//! `forge docker`: container builds that compile the dependencies once.
//!
//! ```text
//! forge docker init      # Dockerfile + .dockerignore for this project
//! forge docker build     # docker build, with BuildKit
//! ```
//!
//! The generated Dockerfile splits the build the way `cargo-chef` does:
//!
//! * `forge docker prepare` reduces the workspace to a **recipe**: the
//!   manifests, the lockfile, `.cargo/config.toml`, `rust-toolchain.toml`,
//!   and where each target's source file is. Never what a source file
//!   contains: editing `src/main.rs` gives the same recipe, byte for byte,
//!   so Docker keeps the layer below.
//! * `forge docker cook` rebuilds the workspace from the recipe with empty
//!   sources and builds it: every dependency is compiled into `target/` (a
//!   Docker layer) and the Forge store (a BuildKit cache mount). It then
//!   removes the stubs and what was compiled from them, so the real build
//!   that follows `COPY . .` compiles the workspace's own crates, and only
//!   those, whatever the modification times of the copied files.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use serde_json::{Map, Value};

/// Bumped when the recipe's meaning changes.
const RECIPE_VERSION: u64 = 1;

/// The nightly the Forge plugin is built with (from the workspace's
/// `rust-toolchain.toml`).
fn forge_toolchain() -> &'static str {
    include_str!("../../../rust-toolchain.toml")
        .lines()
        .find_map(|l| l.trim().strip_prefix("channel"))
        .and_then(|rest| rest.split('"').nth(1))
        .unwrap_or("nightly")
}

const USAGE: &str = "usage:\n  \
forge docker init [--output PATH] [--target musl|gnu|TRIPLE] [--base scratch|distroless|alpine|debian]\n  \
\x20                 [--bin NAME] [--port PORT] [--manifest-path PATH] [--force]\n  \
forge docker build [-t TAG] [-f DOCKERFILE] [--platform P] [--forge-src DIR|GIT] [CONTEXT] [-- <docker args>...]\n  \
forge docker prepare [--recipe-path PATH] [--manifest-path PATH]\n  \
forge docker cook [--recipe-path PATH] [--release] [--profile P] [--target TRIPLE] [--bin NAME]\n  \
\x20                 [-p PKG] [--features F] [--all-features] [--no-default-features] [--locked]\n  \
\x20                 [--offline] [--frozen] [--target-dir DIR] [--llvm] [--no-build]";

pub fn cmd(args: &[String]) -> i32 {
    let result = match args.first().map(String::as_str) {
        Some("prepare") => prepare_cmd(&args[1..]),
        Some("cook") => cook_cmd(&args[1..]),
        Some("init") => init_cmd(&args[1..]),
        Some("build") => return build_cmd(&args[1..]),
        Some("-h" | "--help" | "help") => {
            println!("{USAGE}");
            return 0;
        }
        _ => {
            eprintln!("{USAGE}");
            return 2;
        }
    };
    match result {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("forge docker: {e}");
            1
        }
    }
}

// ---------------------------------------------------------------------------
// The recipe

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TargetKind {
    BuildScript,
    Lib,
    ProcMacro,
    Bin,
    Example,
    Test,
    Bench,
}

impl TargetKind {
    fn as_str(self) -> &'static str {
        match self {
            TargetKind::BuildScript => "build-script",
            TargetKind::Lib => "lib",
            TargetKind::ProcMacro => "proc-macro",
            TargetKind::Bin => "bin",
            TargetKind::Example => "example",
            TargetKind::Test => "test",
            TargetKind::Bench => "bench",
        }
    }

    fn parse(s: &str) -> Option<TargetKind> {
        Some(match s {
            "build-script" => TargetKind::BuildScript,
            "lib" => TargetKind::Lib,
            "proc-macro" => TargetKind::ProcMacro,
            "bin" => TargetKind::Bin,
            "example" => TargetKind::Example,
            "test" => TargetKind::Test,
            "bench" => TargetKind::Bench,
            _ => return None,
        })
    }

    /// What `cook` writes in place of the real source.
    fn stub(self) -> &'static str {
        match self {
            TargetKind::Lib | TargetKind::ProcMacro => "",
            TargetKind::Bin | TargetKind::Example | TargetKind::BuildScript => "fn main() {}\n",
            // A test or bench with libtest's harness never calls it.
            TargetKind::Test | TargetKind::Bench => "#![allow(dead_code)]\nfn main() {}\n",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Target {
    pub kind: TargetKind,
    pub name: String,
    /// Relative to the workspace root, `/`-separated.
    pub path: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Package {
    pub name: String,
    /// Relative to the workspace root, `/`-separated.
    pub manifest: String,
    pub targets: Vec<Target>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Recipe {
    /// Manifests, lockfile and configuration: path → exact content.
    pub files: BTreeMap<String, String>,
    /// Sorted by manifest path.
    pub packages: Vec<Package>,
}

impl Recipe {
    /// Sorted keys, sorted lists, and a final newline: the same workspace
    /// gives the same bytes.
    pub fn to_json(&self) -> String {
        let mut files = Map::new();
        for (path, text) in &self.files {
            files.insert(path.clone(), Value::String(text.clone()));
        }
        let packages = self
            .packages
            .iter()
            .map(|p| {
                let targets = p
                    .targets
                    .iter()
                    .map(|t| {
                        let mut o = Map::new();
                        o.insert("kind".into(), t.kind.as_str().into());
                        o.insert("name".into(), t.name.clone().into());
                        o.insert("path".into(), t.path.clone().into());
                        Value::Object(o)
                    })
                    .collect();
                let mut o = Map::new();
                o.insert("manifest".into(), p.manifest.clone().into());
                o.insert("name".into(), p.name.clone().into());
                o.insert("targets".into(), Value::Array(targets));
                Value::Object(o)
            })
            .collect();
        let mut root = Map::new();
        root.insert("files".into(), Value::Object(files));
        root.insert("forge_recipe".into(), RECIPE_VERSION.into());
        root.insert("packages".into(), Value::Array(packages));
        let mut text = serde_json::to_string_pretty(&Value::Object(root)).expect("JSON");
        text.push('\n');
        text
    }

    pub fn from_json(text: &str) -> Result<Recipe, String> {
        let v: Value = serde_json::from_str(text).map_err(|e| format!("invalid recipe: {e}"))?;
        let bad = || "invalid recipe: unexpected structure".to_string();
        match v.get("forge_recipe").and_then(Value::as_u64) {
            Some(RECIPE_VERSION) => {}
            Some(n) => return Err(format!("recipe version {n} is not supported (this forge reads version {RECIPE_VERSION})")),
            None => return Err("not a forge recipe (no `forge_recipe` key)".into()),
        }
        let mut recipe = Recipe::default();
        for (path, text) in v.get("files").and_then(Value::as_object).ok_or_else(bad)? {
            check_relative(path)?;
            recipe.files.insert(path.clone(), text.as_str().ok_or_else(bad)?.to_string());
        }
        for p in v.get("packages").and_then(Value::as_array).ok_or_else(bad)? {
            let s = |o: &Value, k: &str| o.get(k).and_then(Value::as_str).map(str::to_string).ok_or_else(bad);
            let mut pkg = Package { name: s(p, "name")?, manifest: s(p, "manifest")?, targets: Vec::new() };
            check_relative(&pkg.manifest)?;
            for t in p.get("targets").and_then(Value::as_array).ok_or_else(bad)? {
                let kind = TargetKind::parse(&s(t, "kind")?).ok_or_else(bad)?;
                let target = Target { kind, name: s(t, "name")?, path: s(t, "path")? };
                check_relative(&target.path)?;
                pkg.targets.push(target);
            }
            recipe.packages.push(pkg);
        }
        Ok(recipe)
    }
}

/// A recipe only writes below the directory it is cooked in.
fn check_relative(path: &str) -> Result<(), String> {
    let p = Path::new(path);
    if path.is_empty() || !p.components().all(|c| matches!(c, Component::Normal(_))) {
        return Err(format!("invalid recipe: path {path:?} leaves the workspace"));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// prepare

/// Files of the workspace root that the build reads besides the manifests.
const ROOT_FILES: &[&str] = &["Cargo.lock", ".cargo/config.toml", ".cargo/config", "rust-toolchain.toml", "rust-toolchain"];

type Toml = toml_edit::Document<String>;

fn read_toml(path: &Path) -> Result<(String, Toml), String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let doc = Toml::parse(text.clone()).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok((text, doc))
}

/// `a/./b/../c` → `a/c`; `None` when it climbs above the root.
fn normalize(path: &Path) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    for c in path.components() {
        match c {
            Component::Normal(s) => parts.push(s.to_str()?.to_string()),
            Component::CurDir => {}
            Component::ParentDir => {
                parts.pop()?;
            }
            Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    Some(parts.join("/"))
}

fn join(dir: &str, rel: &str) -> String {
    if dir.is_empty() { rel.to_string() } else { format!("{dir}/{rel}") }
}

/// `*`, `?` and `[...]`-free literals, as in Cargo's `members`.
fn wildcard(pattern: &[u8], name: &[u8]) -> bool {
    match (pattern.first(), name.first()) {
        (None, None) => true,
        (Some(b'*'), _) => wildcard(&pattern[1..], name) || (!name.is_empty() && wildcard(pattern, &name[1..])),
        (Some(b'?'), Some(_)) => wildcard(&pattern[1..], &name[1..]),
        (Some(p), Some(n)) if p == n => wildcard(&pattern[1..], &name[1..]),
        _ => false,
    }
}

/// Directories under `root` that match a `members` entry, sorted.
fn expand_members(root: &Path, pattern: &str) -> Vec<String> {
    let mut found = vec![String::new()];
    for part in pattern.trim_end_matches('/').split('/').filter(|p| !p.is_empty() && *p != ".") {
        let mut next = Vec::new();
        for dir in &found {
            if part.contains(['*', '?']) {
                let Ok(entries) = fs::read_dir(root.join(dir)) else { continue };
                let mut names: Vec<String> = entries
                    .flatten()
                    .filter(|e| e.path().is_dir())
                    .filter_map(|e| e.file_name().into_string().ok())
                    .filter(|n| wildcard(part.as_bytes(), n.as_bytes()))
                    .collect();
                names.sort();
                next.extend(names.into_iter().map(|n| join(dir, &n)));
            } else {
                next.push(join(dir, part));
            }
        }
        found = next;
    }
    found
}

/// Every `path` of a dependency table (`[dependencies]`, `[target.*.dev-dependencies]`, ...).
fn dependency_paths(table: &dyn toml_edit::TableLike, out: &mut Vec<String>) {
    for key in ["dependencies", "dev-dependencies", "dev_dependencies", "build-dependencies", "build_dependencies"] {
        if let Some(deps) = table.get(key).and_then(|d| d.as_table_like()) {
            for (_, dep) in deps.iter() {
                if let Some(path) = dep.as_table_like().and_then(|d| d.get("path")).and_then(|p| p.as_str()) {
                    out.push(path.to_string());
                }
            }
        }
    }
}

/// The tables of `[[bin]]` (or `bin = [{...}]`).
fn target_tables<'a>(doc: &'a Toml, key: &str) -> Vec<&'a dyn toml_edit::TableLike> {
    match doc.get(key) {
        Some(toml_edit::Item::ArrayOfTables(a)) => a.iter().map(|t| t as &dyn toml_edit::TableLike).collect(),
        Some(item) => item
            .as_array()
            .map(|a| a.iter().filter_map(|v| v.as_inline_table()).map(|t| t as &dyn toml_edit::TableLike).collect())
            .unwrap_or_default(),
        None => Vec::new(),
    }
}

fn str_key<'a>(t: &'a dyn toml_edit::TableLike, key: &str) -> Option<&'a str> {
    t.get(key).and_then(|v| v.as_str())
}

fn bool_key(t: &dyn toml_edit::TableLike, key: &str) -> Option<bool> {
    t.get(key).and_then(|v| v.as_bool()).or_else(|| t.get(&key.replace('-', "_")).and_then(|v| v.as_bool()))
}

/// Sorted file names of `dir` (relative to `root`).
fn list_dir(root: &Path, dir: &str) -> Vec<(String, bool)> {
    let Ok(entries) = fs::read_dir(root.join(dir)) else { return Vec::new() };
    let mut v: Vec<(String, bool)> =
        entries.flatten().filter_map(|e| Some((e.file_name().into_string().ok()?, e.path().is_dir()))).collect();
    v.sort();
    v
}

/// Cargo's target discovery: `foo.rs` and `foo/main.rs` in `dir`.
fn discover(root: &Path, dir: &str) -> Vec<(String, String)> {
    let mut found = Vec::new();
    for (name, is_dir) in list_dir(root, dir) {
        if name.starts_with('.') {
            continue;
        }
        if !is_dir && let Some(stem) = name.strip_suffix(".rs") {
            found.push((stem.to_string(), join(dir, &name)));
        } else if is_dir && root.join(dir).join(&name).join("main.rs").is_file() {
            found.push((name.clone(), format!("{}/main.rs", join(dir, &name))));
        }
    }
    found
}

/// The targets of the package in `dir` (relative to `root`).
fn package_targets(root: &Path, dir: &str, doc: &Toml, name: &str) -> Vec<Target> {
    let pkg = doc.get("package").and_then(|p| p.as_table_like());
    let auto = |key: &str| pkg.and_then(|p| p.get(key)).and_then(|v| v.as_bool()) != Some(false);
    let exists = |rel: &str| root.join(dir).join(rel).is_file();
    let mut targets: Vec<Target> = Vec::new();
    let push = |targets: &mut Vec<Target>, kind, name: String, rel: &str| {
        if let Some(path) = normalize(Path::new(&join(dir, rel))) {
            targets.push(Target { kind, name, path });
        }
    };

    // Build script.
    match pkg.and_then(|p| p.get("build")) {
        Some(v) if v.as_bool() == Some(false) => {}
        Some(v) if v.as_str().is_some() => push(&mut targets, TargetKind::BuildScript, "build-script-build".into(), v.as_str().unwrap()),
        _ if exists("build.rs") => push(&mut targets, TargetKind::BuildScript, "build-script-build".into(), "build.rs"),
        _ => {}
    }

    // Library.
    let crate_name = name.replace('-', "_");
    if let Some(lib) = doc.get("lib").and_then(|l| l.as_table_like()) {
        let proc_macro = bool_key(lib, "proc-macro") == Some(true);
        let kind = if proc_macro { TargetKind::ProcMacro } else { TargetKind::Lib };
        let lib_name = str_key(lib, "name").unwrap_or(&crate_name).to_string();
        push(&mut targets, kind, lib_name, str_key(lib, "path").unwrap_or("src/lib.rs"));
    } else if auto("autolib") && exists("src/lib.rs") {
        push(&mut targets, TargetKind::Lib, crate_name, "src/lib.rs");
    }

    // Binaries, examples, tests, benches: the declared ones, then the
    // discovered ones that do not have the name or file of a declared one.
    let kinds = [
        (TargetKind::Bin, "bin", "autobins", "src/bin"),
        (TargetKind::Example, "example", "autoexamples", "examples"),
        (TargetKind::Test, "test", "autotests", "tests"),
        (TargetKind::Bench, "bench", "autobenches", "benches"),
    ];
    for (kind, key, auto_key, auto_dir) in kinds {
        let mut declared = Vec::new();
        for t in target_tables(doc, key) {
            let Some(tname) = str_key(t, "name") else { continue };
            let rel = match str_key(t, "path") {
                Some(p) => p.to_string(),
                None => {
                    let file = format!("{auto_dir}/{tname}.rs");
                    let main = format!("{auto_dir}/{tname}/main.rs");
                    if exists(&file) {
                        file
                    } else if exists(&main) {
                        main
                    } else if kind == TargetKind::Bin && (tname == name || exists("src/main.rs")) {
                        "src/main.rs".into()
                    } else {
                        file
                    }
                }
            };
            declared.push((tname.to_string(), rel));
        }
        let mut found = Vec::new();
        if auto(auto_key) {
            if kind == TargetKind::Bin && exists("src/main.rs") {
                found.push((name.to_string(), "src/main.rs".to_string()));
            }
            let base = join(dir, auto_dir);
            for (n, p) in discover(root, &base) {
                let rel = p.strip_prefix(&format!("{}/", dir)).unwrap_or(&p).to_string();
                found.push((n, if dir.is_empty() { p } else { rel }));
            }
        }
        for (n, rel) in &declared {
            push(&mut targets, kind, n.clone(), rel);
        }
        for (n, rel) in found {
            if !declared.iter().any(|(dn, drel)| *dn == n || normalize(Path::new(drel)) == normalize(Path::new(&rel))) {
                push(&mut targets, kind, n, &rel);
            }
        }
    }
    targets.sort();
    targets.dedup();
    targets
}

/// The recipe of the workspace whose root manifest is `manifest`.
pub fn prepare(manifest: &Path) -> Result<Recipe, String> {
    let root = manifest.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let (root_text, root_doc) = read_toml(manifest)?;
    let mut recipe = Recipe::default();
    recipe.files.insert("Cargo.toml".into(), root_text);
    for file in ROOT_FILES {
        let path = root.join(file);
        if path.is_file() {
            let text = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            recipe.files.insert(file.to_string(), text);
        }
    }

    // Package directories to visit, relative to the root ("" is the root).
    let mut queue: Vec<String> = Vec::new();
    if root_doc.get("package").is_some() {
        queue.push(String::new());
    }
    let mut root_paths = Vec::new();
    if let Some(ws) = root_doc.get("workspace").and_then(|w| w.as_table_like()) {
        let excluded: Vec<String> = ws
            .get("exclude")
            .and_then(|e| e.as_array())
            .map(|a| a.iter().filter_map(|v| v.as_str()).filter_map(|s| normalize(Path::new(s))).collect())
            .unwrap_or_default();
        let members = ws.get("members").and_then(|m| m.as_array());
        for pattern in members.into_iter().flatten().filter_map(|v| v.as_str()) {
            for dir in expand_members(root, pattern) {
                let Some(dir) = normalize(Path::new(&dir)) else {
                    eprintln!("forge docker: warning: member {pattern} is outside the workspace; the recipe leaves it out");
                    continue;
                };
                let skip = excluded.iter().any(|x| dir == *x || dir.starts_with(&format!("{x}/")));
                if !skip && root.join(&dir).join("Cargo.toml").is_file() {
                    queue.push(dir);
                }
            }
        }
        if let Some(deps) = ws.get("dependencies").and_then(|d| d.as_table_like()) {
            for (_, dep) in deps.iter() {
                if let Some(p) = dep.as_table_like().and_then(|d| d.get("path")).and_then(|p| p.as_str()) {
                    root_paths.push(p.to_string());
                }
            }
        }
    }
    // `[patch.<source>]` and `[replace]` entries with a path.
    if let Some(patch) = root_doc.get("patch").and_then(|p| p.as_table_like()) {
        for (_, source) in patch.iter() {
            for (_, dep) in source.as_table_like().into_iter().flat_map(|s| s.iter()) {
                if let Some(p) = dep.as_table_like().and_then(|d| d.get("path")).and_then(|p| p.as_str()) {
                    root_paths.push(p.to_string());
                }
            }
        }
    }
    if let Some(replace) = root_doc.get("replace").and_then(|r| r.as_table_like()) {
        for (_, dep) in replace.iter() {
            if let Some(p) = dep.as_table_like().and_then(|d| d.get("path")).and_then(|p| p.as_str()) {
                root_paths.push(p.to_string());
            }
        }
    }
    for p in root_paths {
        match normalize(Path::new(&p)) {
            Some(dir) => queue.push(dir),
            None => eprintln!("forge docker: warning: {p} is outside the workspace; the recipe leaves it out"),
        }
    }

    let mut seen = BTreeSet::new();
    let mut packages = BTreeMap::new();
    while let Some(dir) = queue.pop() {
        if !seen.insert(dir.clone()) {
            continue;
        }
        let manifest_rel = join(&dir, "Cargo.toml");
        let path = root.join(&manifest_rel);
        if !path.is_file() {
            eprintln!("forge docker: warning: {} does not exist; the recipe leaves it out", path.display());
            continue;
        }
        let (text, doc) = read_toml(&path)?;
        let mut dep_paths = Vec::new();
        dependency_paths(doc.as_table(), &mut dep_paths);
        if let Some(targets) = doc.get("target").and_then(|t| t.as_table_like()) {
            for (_, t) in targets.iter() {
                if let Some(t) = t.as_table_like() {
                    dependency_paths(t, &mut dep_paths);
                }
            }
        }
        for p in dep_paths {
            match normalize(&Path::new(&dir).join(&p)) {
                Some(d) => queue.push(d),
                None => eprintln!("forge docker: warning: {p} (from {manifest_rel}) is outside the workspace; the recipe leaves it out"),
            }
        }
        recipe.files.insert(manifest_rel.clone(), text);
        let Some(name) = doc.get("package").and_then(|p| p.as_table_like()).and_then(|p| str_key(p, "name")) else {
            continue;
        };
        let targets = package_targets(root, &dir, &doc, name);
        packages.insert(manifest_rel.clone(), Package { name: name.to_string(), manifest: manifest_rel, targets });
    }
    recipe.packages = packages.into_values().collect();
    Ok(recipe)
}

/// `--flag VALUE` or `--flag=VALUE`.
fn take_value(args: &[String], i: &mut usize, flag: &str) -> Result<Option<String>, String> {
    let a = &args[*i];
    if a == flag {
        *i += 1;
        return args.get(*i).cloned().map(Some).ok_or_else(|| format!("{flag} needs a value"));
    }
    Ok(a.strip_prefix(flag).and_then(|r| r.strip_prefix('=')).map(str::to_string))
}

fn prepare_cmd(args: &[String]) -> Result<(), String> {
    let (mut recipe_path, mut manifest) = ("recipe.json".to_string(), "Cargo.toml".to_string());
    let mut i = 0;
    while i < args.len() {
        if let Some(v) = take_value(args, &mut i, "--recipe-path")? {
            recipe_path = v;
        } else if let Some(v) = take_value(args, &mut i, "--manifest-path")? {
            manifest = v;
        } else {
            return Err(format!("unexpected argument {}\n{USAGE}", args[i]));
        }
        i += 1;
    }
    let recipe = prepare(Path::new(&manifest))?;
    fs::write(&recipe_path, recipe.to_json()).map_err(|e| format!("{recipe_path}: {e}"))?;
    eprintln!("forge docker: wrote {recipe_path} ({} packages)", recipe.packages.len());
    Ok(())
}

// ---------------------------------------------------------------------------
// cook

/// What `materialize` wrote: removed after the build.
#[derive(Debug, Default)]
pub struct Skeleton {
    pub files: Vec<PathBuf>,
    pub stubs: Vec<PathBuf>,
    pub dirs: Vec<PathBuf>,
}

/// Writes the recipe's files and a stub for every target under `root`.
/// Never replaces an existing file: cooking in a checkout keeps its sources.
pub fn materialize(recipe: &Recipe, root: &Path) -> Result<Skeleton, String> {
    let mut sk = Skeleton::default();
    let write = |rel: &str, text: &str, stub: bool, sk: &mut Skeleton| -> Result<(), String> {
        check_relative(rel)?;
        let path = root.join(rel);
        if path.exists() {
            return Ok(());
        }
        // The directories this creates, outermost first.
        let mut missing = Vec::new();
        let mut dir = path.parent();
        while let Some(d) = dir.filter(|d| !d.exists()) {
            missing.push(d.to_path_buf());
            dir = d.parent();
        }
        fs::create_dir_all(path.parent().unwrap_or(root)).map_err(|e| format!("{}: {e}", path.display()))?;
        fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
        sk.dirs.extend(missing.into_iter().rev());
        if stub { sk.stubs.push(path) } else { sk.files.push(path) }
        Ok(())
    };
    for (rel, text) in &recipe.files {
        write(rel, text, false, &mut sk)?;
    }
    for pkg in &recipe.packages {
        for t in &pkg.targets {
            write(&t.path, t.kind.stub(), true, &mut sk)?;
        }
    }
    Ok(sk)
}

impl Skeleton {
    /// Removes the stubs, and the directories that only held them.
    pub fn remove_stubs(&self) {
        for f in &self.stubs {
            let _ = fs::remove_file(f);
        }
        for d in self.dirs.iter().rev() {
            // Fails, as it should, on a directory that still holds a file.
            let _ = fs::remove_dir(d);
        }
    }
}

/// `name-0123456789abcdef` (Cargo's metadata hash suffix).
fn hashed(entry: &str, name: &str) -> bool {
    entry.strip_prefix(name).and_then(|r| r.strip_prefix('-')).is_some_and(|h| h.len() >= 8 && h.bytes().all(|b| b.is_ascii_hexdigit()))
}

/// Removes what the build compiled from the workspace's stubs, in one
/// profile directory, so that the next build compiles the real sources.
fn forget_workspace(profile_dir: &Path, recipe: &Recipe) -> usize {
    // Package names; library crate names (`lib<name>-<hash>.rlib`); and the
    // crate names of binaries and examples (`<name>-<hash>`). Tests and
    // benches are not built by `cook`: their names, which may well be a
    // dependency's, never match.
    let mut packages = BTreeSet::new();
    let (mut libs, mut bins, mut outputs) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
    for p in &recipe.packages {
        packages.insert(p.name.clone());
        for t in &p.targets {
            match t.kind {
                TargetKind::Lib | TargetKind::ProcMacro => drop(libs.insert(t.name.replace('-', "_"))),
                TargetKind::Bin | TargetKind::Example => {
                    bins.insert(t.name.replace('-', "_"));
                    outputs.insert(t.name.clone());
                }
                TargetKind::BuildScript | TargetKind::Test | TargetKind::Bench => {}
            }
        }
    }
    let mut removed = 0;
    let mut remove = |path: PathBuf| {
        let ok = if path.is_dir() { fs::remove_dir_all(&path) } else { fs::remove_file(&path) };
        if ok.is_ok() {
            removed += 1;
        }
    };
    let entries = |dir: &Path| -> Vec<(String, PathBuf)> {
        let mut v: Vec<(String, PathBuf)> =
            fs::read_dir(dir).map(|rd| rd.flatten().filter_map(|e| Some((e.file_name().into_string().ok()?, e.path()))).collect()).unwrap_or_default();
        v.sort();
        v
    };
    // `.fingerprint/<pkg>-<hash>` and `build/<pkg>-<hash>`, and Cargo's
    // newer build-dir layout, `build/<pkg>/<hash>/{fingerprint,out,run}`.
    for sub in [".fingerprint", "build"] {
        for (name, path) in entries(&profile_dir.join(sub)) {
            let new_layout = sub == "build" && path.is_dir() && packages.contains(&name);
            if new_layout || packages.iter().any(|p| hashed(&name, p)) {
                remove(path);
            }
        }
    }
    let any_hashed = |set: &BTreeSet<String>, stem: &str| set.iter().any(|c| hashed(stem, c));
    for sub in ["deps", "examples", "incremental"] {
        for (name, path) in entries(&profile_dir.join(sub)) {
            let stem = name.split('.').next().unwrap_or("");
            // `libfoo-<hash>.rlib` (a library), `foo-<hash>` and `foo-<hash>.d` (either).
            let lib_file = stem.strip_prefix("lib").is_some_and(|s| any_hashed(&libs, s));
            if lib_file || any_hashed(&libs, stem) || any_hashed(&bins, stem) || (sub == "examples" && outputs.contains(stem)) {
                remove(path);
            }
        }
    }
    // Uplifted outputs: `target/release/app`, `libapp.rlib`, `app.d`, ...
    for (name, path) in entries(profile_dir) {
        if path.is_dir() {
            continue;
        }
        let stem = name.split('.').next().unwrap_or("");
        let lib = stem.strip_prefix("lib").is_some_and(|s| libs.contains(s));
        if lib || outputs.contains(stem) || libs.contains(stem) {
            remove(path);
        }
    }
    removed
}

#[derive(Debug, Default)]
struct CookArgs {
    recipe_path: String,
    profile: Option<String>,
    release: bool,
    targets: Vec<String>,
    target_dir: Option<String>,
    no_build: bool,
    /// Passed to `forge build` as they are.
    build: Vec<String>,
}

fn parse_cook(args: &[String]) -> Result<CookArgs, String> {
    let mut c = CookArgs { recipe_path: "recipe.json".into(), ..Default::default() };
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if let Some(v) = take_value(args, &mut i, "--recipe-path")? {
            c.recipe_path = v;
        } else if let Some(v) = take_value(args, &mut i, "--target-dir")? {
            c.build.extend(["--target-dir".into(), v.clone()]);
            c.target_dir = Some(v);
        } else if let Some(v) = take_value(args, &mut i, "--target")? {
            c.build.extend(["--target".into(), v.clone()]);
            c.targets.push(v);
        } else if let Some(v) = take_value(args, &mut i, "--profile")? {
            c.build.extend(["--profile".into(), v.clone()]);
            c.profile = Some(v);
        } else if a == "--release" || a == "-r" {
            c.release = true;
            c.build.push("--release".into());
        } else if a == "--no-build" {
            c.no_build = true;
        } else if matches!(a, "--all-features" | "--no-default-features" | "--locked" | "--offline" | "--frozen" | "--llvm" | "--workspace" | "--bins" | "--no-store") {
            c.build.push(a.into());
        } else if let Some(flag) = ["--bin", "--package", "-p", "--features", "-F", "--example", "--exclude", "--power", "-j", "--jobs"]
            .iter()
            .find(|f| a == **f || a.starts_with(&format!("{f}=")))
        {
            match take_value(args, &mut i, flag)? {
                Some(v) => c.build.extend([flag.to_string(), v]),
                None => return Err(format!("{flag} needs a value")),
            }
        } else {
            return Err(format!("unexpected argument {a}\n{USAGE}"));
        }
        i += 1;
    }
    Ok(c)
}

impl CookArgs {
    fn profile_dir(&self) -> String {
        match self.profile.as_deref() {
            Some("dev" | "test") => "debug".into(),
            Some("release" | "bench") => "release".into(),
            Some(p) => p.into(),
            None if self.release => "release".into(),
            None => "debug".into(),
        }
    }

    fn target_dir(&self, root: &Path) -> PathBuf {
        if let Some(d) = &self.target_dir {
            return root.join(d);
        }
        if let Some(d) = std::env::var_os("CARGO_TARGET_DIR").or_else(|| std::env::var_os("CARGO_BUILD_TARGET_DIR")) {
            return root.join(d);
        }
        for cfg in [".cargo/config.toml", ".cargo/config"] {
            if let Ok((_, doc)) = read_toml(&root.join(cfg))
                && let Some(d) = doc.get("build").and_then(|b| b.as_table_like()).and_then(|b| str_key(b, "target-dir"))
            {
                return root.join(d);
            }
        }
        root.join("target")
    }
}

fn cook_cmd(args: &[String]) -> Result<(), String> {
    let c = parse_cook(args)?;
    let text = fs::read_to_string(&c.recipe_path).map_err(|e| format!("{}: {e}", c.recipe_path))?;
    let recipe = Recipe::from_json(&text)?;
    let root = Path::new(".");
    let skeleton = materialize(&recipe, root)?;
    eprintln!(
        "forge docker: skeleton of {} packages ({} files, {} stubs)",
        recipe.packages.len(),
        skeleton.files.len(),
        skeleton.stubs.len()
    );
    if c.no_build {
        return Ok(());
    }
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let status = Command::new(exe).arg("build").args(&c.build).status();
    skeleton.remove_stubs();
    let target_dir = c.target_dir(root);
    let profile = c.profile_dir();
    // `target/<profile>` and `target/<triple>/<profile>` (a `build.target`
    // in the configuration also moves the outputs).
    let mut dirs = vec![target_dir.join(&profile)];
    if let Ok(rd) = fs::read_dir(&target_dir) {
        let mut sub: Vec<PathBuf> = rd.flatten().map(|e| e.path().join(&profile)).filter(|p| p.is_dir()).collect();
        sub.sort();
        dirs.extend(sub);
    }
    let removed: usize = dirs.iter().map(|d| forget_workspace(d, &recipe)).sum();
    let status = status.map_err(|e| format!("could not run forge build: {e}"))?;
    if !status.success() {
        return Err(format!("forge build failed ({status})"));
    }
    eprintln!("forge docker: dependencies cooked; {removed} outputs of the workspace's stubs removed");
    Ok(())
}

// ---------------------------------------------------------------------------
// init

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TargetSpec {
    /// Static musl for the architecture the image is built for.
    Musl,
    /// The builder's own glibc target.
    Gnu,
    Triple(String),
}

impl TargetSpec {
    fn parse(s: &str) -> TargetSpec {
        match s {
            "musl" => TargetSpec::Musl,
            "gnu" => TargetSpec::Gnu,
            t => TargetSpec::Triple(t.to_string()),
        }
    }

    fn is_static(&self) -> bool {
        match self {
            TargetSpec::Musl => true,
            TargetSpec::Gnu => false,
            TargetSpec::Triple(t) => t.contains("-musl"),
        }
    }

    /// The `--target` value in the Dockerfile's shell (`None`: the host's).
    fn shell_triple(&self) -> Option<String> {
        match self {
            TargetSpec::Musl => Some("\"$(uname -m)-unknown-linux-musl\"".into()),
            TargetSpec::Gnu => None,
            TargetSpec::Triple(t) => Some(t.clone()),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Base {
    Scratch,
    Distroless,
    Alpine,
    Debian,
}

impl Base {
    fn parse(s: &str) -> Result<Base, String> {
        Ok(match s {
            "scratch" => Base::Scratch,
            "distroless" => Base::Distroless,
            "alpine" => Base::Alpine,
            "debian" => Base::Debian,
            _ => return Err(format!("unknown base {s:?} (scratch, distroless, alpine or debian)")),
        })
    }
}

#[derive(Clone, Debug)]
pub struct InitOptions {
    pub bin: String,
    pub target: TargetSpec,
    pub base: Base,
    pub port: Option<u16>,
    pub locked: bool,
}

const CACHE_MOUNTS: &str = "--mount=type=cache,id=forge-store,target=/root/.forge/store \\\n    \
--mount=type=cache,id=cargo-registry,target=/usr/local/cargo/registry \\\n    \
--mount=type=cache,id=cargo-git,target=/usr/local/cargo/git \\\n    ";

/// The multi-stage Dockerfile.
pub fn dockerfile(o: &InitOptions) -> Result<String, String> {
    let static_bin = o.target.is_static();
    let runtime = match (o.base, static_bin) {
        (Base::Scratch, false) => {
            return Err("a scratch image needs a static executable: use --target musl, or --base distroless|debian".into());
        }
        (Base::Alpine, false) => return Err("alpine has no glibc: use --target musl, or --base distroless|debian".into()),
        (Base::Scratch, true) => "scratch",
        (Base::Distroless, true) => "gcr.io/distroless/static-debian12:nonroot",
        (Base::Distroless, false) => "gcr.io/distroless/cc-debian12:nonroot",
        (Base::Alpine, true) => "alpine:3.20",
        (Base::Debian, _) => "debian:bookworm-slim",
    };
    let bin = &o.bin;
    let locked = if o.locked { " --locked" } else { "" };
    let target_flag = o.target.shell_triple().map(|t| format!(" --target {t}")).unwrap_or_default();
    let out_dir = match o.target.shell_triple() {
        Some(t) => format!("target/{}/release", t.trim_matches('"')),
        None => "target/release".into(),
    };
    let rustup_target = match o.target.shell_triple() {
        Some(t) => format!(
            "# The target's standard library.\nRUN rustup target add {t}\n"
        ),
        None => String::new(),
    };
    let mut s = String::new();
    s += "# syntax=docker/dockerfile:1\n";
    s += "# Generated by `forge docker init`. Build it with `forge docker build`.\n";
    s += "#\n# Stages: forge (the driver) -> planner (recipe.json) -> builder (dependencies,\n";
    s += "# cached until a manifest or Cargo.lock changes, then the workspace) -> runtime.\n\n";
    s += &format!("ARG RUST_IMAGE=rust:1-bookworm\nARG FORGE_TOOLCHAIN={}\n", forge_toolchain());
    s += "# Forge's sources: a git URL and a branch, tag or commit. A private repository\n";
    s += "# needs a token: forge docker build -- --secret id=GIT_AUTH_TOKEN,env=GITHUB_TOKEN\n";
    s += "# A local checkout instead: forge docker build --forge-src ../forge\n";
    s += "ARG FORGE_SRC=https://github.com/0xtlt/forge.git#main\n\n";

    s += "# ---- forge-src (`--build-context forge-src=DIR` replaces it) -------------------\n";
    s += "FROM scratch AS forge-src\nARG FORGE_SRC\nADD ${FORGE_SRC} /\n\n";

    s += "# ---- forge: the `forge` driver ------------------------------------------------\n";
    s += "# The Forge backend itself runs on Apple Arm64 hosts: in a Linux container, `forge`\n";
    s += "# drives cargo with LLVM (`--llvm`), its shared store and `forge docker cook`.\n";
    s += "FROM ${RUST_IMAGE} AS forge-build\n";
    s += "ARG FORGE_TOOLCHAIN\n";
    s += "RUN rustup toolchain install \"$FORGE_TOOLCHAIN\" --profile minimal\n";
    s += "RUN --mount=type=bind,from=forge-src,target=/opt/forge-src \\\n    ";
    s += "--mount=type=cache,id=cargo-registry,target=/usr/local/cargo/registry \\\n    ";
    s += "--mount=type=cache,id=cargo-git,target=/usr/local/cargo/git \\\n    ";
    s += "--mount=type=cache,id=forge-src-target,target=/opt/forge-target \\\n    ";
    s += "cargo +\"$FORGE_TOOLCHAIN\" build --release --locked --manifest-path /opt/forge-src/Cargo.toml \\\n";
    s += "        --target-dir /opt/forge-target -p forge-tool \\\n";
    s += " && install -D -m 755 /opt/forge-target/release/forge /root/.forge/bin/forge\n\n";
    s += "FROM ${RUST_IMAGE} AS forge\n";
    s += "COPY --from=forge-build /root/.forge/bin/forge /root/.forge/bin/forge\n";
    s += "ENV PATH=/root/.forge/bin:$PATH\n\n";

    s += "# ---- planner: the recipe only changes with the manifests -----------------------\n";
    s += "FROM forge AS planner\nWORKDIR /app\nCOPY . .\n";
    s += "RUN forge docker prepare --recipe-path recipe.json\n\n";

    s += "# ---- builder ---------------------------------------------------------------\n";
    s += "FROM forge AS builder\nWORKDIR /app\n";
    s += &rustup_target;
    s += "ENV CARGO_PROFILE_RELEASE_STRIP=symbols\n";
    s += "COPY --from=planner /app/recipe.json recipe.json\n";
    s += "# Dependencies only: this layer stays cached while the manifests do not change.\n";
    s += &format!("RUN {CACHE_MOUNTS}forge docker cook --release --llvm{locked}{target_flag} --bin {bin} --recipe-path recipe.json\n");
    s += "COPY . .\n";
    s += &format!(
        "RUN {CACHE_MOUNTS}forge build --release --llvm{locked}{target_flag} --bin {bin} \\\n && mkdir -p /out && cp {out_dir}/{bin} /out/{bin}\n\n"
    );

    s += "# ---- runtime -----------------------------------------------------------------\n";
    s += &format!("FROM {runtime} AS runtime\n");
    match o.base {
        Base::Scratch => {
            s += "COPY --from=builder /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt\n";
            s += &format!("COPY --from=builder /out/{bin} /usr/local/bin/{bin}\n");
            s += "USER 65534:65534\n";
        }
        Base::Distroless => {
            s += &format!("COPY --from=builder /out/{bin} /usr/local/bin/{bin}\n");
            s += "USER nonroot:nonroot\n";
        }
        Base::Alpine => {
            s += "RUN apk add --no-cache ca-certificates && addgroup -S app && adduser -S -G app app\n";
            s += &format!("COPY --from=builder /out/{bin} /usr/local/bin/{bin}\n");
            s += "USER app\n";
        }
        Base::Debian => {
            s += "RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \\\n";
            s += " && rm -rf /var/lib/apt/lists/* && useradd --system --uid 10001 --no-create-home app\n";
            s += &format!("COPY --from=builder /out/{bin} /usr/local/bin/{bin}\n");
            s += "USER app\n";
        }
    }
    if let Some(port) = o.port {
        s += &format!("EXPOSE {port}\n");
    }
    s += &format!("ENTRYPOINT [\"/usr/local/bin/{bin}\"]\n");
    Ok(s)
}

pub const DOCKERIGNORE: &str = "# Generated by `forge docker init`: keeps the build context small.\n\
target\n\
**/target\n\
.git\n\
.github\n\
.idea\n\
.vscode\n\
.DS_Store\n\
*.log\n\
*.swp\n\
node_modules\n\
.env\n\
.env.*\n\
Dockerfile*\n\
.dockerignore\n\
recipe.json\n";

/// The binary to ship: `--bin`, the only one, `default-run`, or the root
/// package's.
fn choose_bin(recipe: &Recipe, asked: Option<&str>) -> Result<String, String> {
    let bins: Vec<&Target> = recipe.packages.iter().flat_map(|p| &p.targets).filter(|t| t.kind == TargetKind::Bin).collect();
    if let Some(name) = asked {
        if bins.iter().any(|t| t.name == name) {
            return Ok(name.to_string());
        }
        return Err(format!("no binary named {name} (binaries: {})", names(&bins)));
    }
    let mut unique: Vec<&str> = bins.iter().map(|t| t.name.as_str()).collect();
    unique.sort();
    unique.dedup();
    match unique.as_slice() {
        [] => return Err("the workspace has no binary to put in an image".into()),
        [one] => return Ok(one.to_string()),
        _ => {}
    }
    if let Ok(doc) = Toml::parse(recipe.files.get("Cargo.toml").cloned().unwrap_or_default())
        && let Some(pkg) = doc.get("package").and_then(|p| p.as_table_like())
    {
        if let Some(run) = str_key(pkg, "default-run").filter(|r| unique.contains(r)) {
            return Ok(run.to_string());
        }
        if let Some(name) = str_key(pkg, "name").filter(|n| unique.contains(n)) {
            return Ok(name.to_string());
        }
    }
    Err(format!("several binaries ({}): choose one with --bin", names(&bins)))
}

fn names(bins: &[&Target]) -> String {
    let set: BTreeSet<&str> = bins.iter().map(|t| t.name.as_str()).collect();
    set.into_iter().collect::<Vec<_>>().join(", ")
}

fn init_cmd(args: &[String]) -> Result<(), String> {
    let (mut output, mut target, mut base, mut bin, mut port, mut force) = (None, "musl".to_string(), "distroless".to_string(), None, None, false);
    let mut manifest = "Cargo.toml".to_string();
    let mut i = 0;
    while i < args.len() {
        if let Some(v) = take_value(args, &mut i, "--output")? {
            output = Some(v);
        } else if let Some(v) = take_value(args, &mut i, "--target")? {
            target = v;
        } else if let Some(v) = take_value(args, &mut i, "--base")? {
            base = v;
        } else if let Some(v) = take_value(args, &mut i, "--bin")? {
            bin = Some(v);
        } else if let Some(v) = take_value(args, &mut i, "--port")? {
            port = Some(v.parse::<u16>().map_err(|_| format!("invalid port {v:?}"))?);
        } else if let Some(v) = take_value(args, &mut i, "--manifest-path")? {
            manifest = v;
        } else if args[i] == "--force" || args[i] == "-f" {
            force = true;
        } else {
            return Err(format!("unexpected argument {}\n{USAGE}", args[i]));
        }
        i += 1;
    }
    let manifest = PathBuf::from(manifest);
    let root = manifest.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new(".")).to_path_buf();
    let recipe = prepare(&manifest)?;
    let opts = InitOptions {
        bin: choose_bin(&recipe, bin.as_deref())?,
        target: TargetSpec::parse(&target),
        base: Base::parse(&base)?,
        port,
        locked: recipe.files.contains_key("Cargo.lock"),
    };
    let text = dockerfile(&opts)?;
    let output = output.map(PathBuf::from).unwrap_or_else(|| root.join("Dockerfile"));
    if output.exists() && !force {
        return Err(format!("{} exists (--force replaces it)", output.display()));
    }
    fs::write(&output, text).map_err(|e| format!("{}: {e}", output.display()))?;
    println!("wrote {} (binary {}, {} runtime)", output.display(), opts.bin, base);
    let ignore = root.join(".dockerignore");
    if !ignore.exists() || force {
        fs::write(&ignore, DOCKERIGNORE).map_err(|e| format!("{}: {e}", ignore.display()))?;
        println!("wrote {}", ignore.display());
    }
    println!("next: forge docker build");
    Ok(())
}

// ---------------------------------------------------------------------------
// build

/// An image name from a package name: lowercase, `[a-z0-9._-]`.
fn image_name(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| c.to_ascii_lowercase())
        .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') { c } else { '-' })
        .collect();
    let s = s.trim_matches(|c: char| !c.is_ascii_alphanumeric()).to_string();
    if s.is_empty() { "app".into() } else { s }
}

/// `docker build` arguments for `forge docker build <args>`.
fn docker_build_args(args: &[String], default_tag: impl FnOnce(&Path) -> String) -> Result<Vec<String>, String> {
    let (mut tag, mut file, mut platform, mut context, mut forge_src) = (None, None, None, None, None);
    let mut passthrough = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--" {
            passthrough.extend(args[i + 1..].iter().cloned());
            break;
        }
        if let Some(v) = take_value(args, &mut i, "--tag")? {
            tag = Some(v);
        } else if let Some(v) = take_value(args, &mut i, "-t")? {
            tag = Some(v);
        } else if let Some(v) = take_value(args, &mut i, "--file")? {
            file = Some(v);
        } else if let Some(v) = take_value(args, &mut i, "-f")? {
            file = Some(v);
        } else if let Some(v) = take_value(args, &mut i, "--platform")? {
            platform = Some(v);
        } else if let Some(v) = take_value(args, &mut i, "--forge-src")? {
            forge_src = Some(v);
        } else if !a.starts_with('-') && context.is_none() {
            context = Some(a.to_string());
        } else {
            return Err(format!("unexpected argument {a} (docker's own options go after `--`)\n{USAGE}"));
        }
        i += 1;
    }
    let context = context.unwrap_or_else(|| ".".into());
    let file = file.unwrap_or_else(|| Path::new(&context).join("Dockerfile").to_string_lossy().into_owned());
    if !Path::new(&file).is_file() {
        return Err(format!("{file} not found: run `forge docker init` first"));
    }
    let tag = tag.unwrap_or_else(|| default_tag(Path::new(&context)));
    let mut out = vec!["build".to_string(), "--file".into(), file, "--tag".into(), tag];
    if let Some(p) = platform {
        out.extend(["--platform".into(), p]);
    }
    if let Some(src) = forge_src {
        out.extend(["--build-context".into(), format!("forge-src={src}")]);
    }
    out.extend(passthrough);
    out.push(context);
    Ok(out)
}

fn default_tag(context: &Path) -> String {
    let from_manifest = read_toml(&context.join("Cargo.toml"))
        .ok()
        .and_then(|(_, doc)| doc.get("package").and_then(|p| p.as_table_like()).and_then(|p| str_key(p, "name")).map(str::to_string));
    let name = from_manifest.or_else(|| {
        let dir = context.canonicalize().ok()?;
        dir.file_name()?.to_str().map(str::to_string)
    });
    format!("{}:latest", image_name(name.as_deref().unwrap_or("app")))
}

fn build_cmd(args: &[String]) -> i32 {
    let docker_args = match docker_build_args(args, default_tag) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("forge docker: {e}");
            return 2;
        }
    };
    let docker = std::env::var_os("FORGE_DOCKER").unwrap_or_else(|| "docker".into());
    eprintln!("forge docker: DOCKER_BUILDKIT=1 {} {}", docker.to_string_lossy(), docker_args.join(" "));
    match Command::new(&docker).args(&docker_args).env("DOCKER_BUILDKIT", "1").status() {
        Ok(s) => s.code().unwrap_or(1),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            eprintln!(
                "forge docker: `{}` not found: install Docker (https://docs.docker.com/get-docker/) \
                 or set FORGE_DOCKER to its path",
                docker.to_string_lossy()
            );
            127
        }
        Err(e) => {
            eprintln!("forge docker: could not run {}: {e}", docker.to_string_lossy());
            1
        }
    }
}

// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    struct Dir(PathBuf);

    impl Dir {
        fn new(name: &str) -> Dir {
            let d = std::env::temp_dir().join(format!("forge-docker-unit-{}-{name}", std::process::id()));
            let _ = fs::remove_dir_all(&d);
            fs::create_dir_all(&d).unwrap();
            Dir(d)
        }

        fn write(&self, files: &[(&str, &str)]) {
            for (rel, text) in files {
                let p = self.0.join(rel);
                fs::create_dir_all(p.parent().unwrap()).unwrap();
                fs::write(p, text).unwrap();
            }
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    const WORKSPACE: &[(&str, &str)] = &[
        ("Cargo.toml", "[workspace]\nmembers = [\"crates/*\", \"app\"]\nexclude = [\"crates/ignored\"]\nresolver = \"2\"\n[workspace.dependencies]\nshared = { path = \"vendor/shared\" }\n"),
        ("Cargo.lock", "# lock\nversion = 4\n"),
        (".cargo/config.toml", "[build]\nrustflags = []\n"),
        ("rust-toolchain.toml", "[toolchain]\nchannel = \"stable\"\n"),
        ("crates/core/Cargo.toml", "[package]\nname = \"my-core\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nshared.workspace = true\n"),
        ("crates/core/build.rs", "fn main() { println!(\"real\"); }\n"),
        ("crates/core/src/lib.rs", "pub fn real() {}\n"),
        ("crates/core/src/bin/tool.rs", "fn main() {}\n"),
        ("crates/core/benches/speed.rs", "fn main() {}\n"),
        ("crates/core/tests/it/main.rs", "#[test] fn t() {}\n"),
        ("crates/derive/Cargo.toml", "[package]\nname = \"derive\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[lib]\nproc-macro = true\n"),
        ("crates/derive/src/lib.rs", "// real\n"),
        ("crates/ignored/Cargo.toml", "[package]\nname = \"ignored\"\nversion = \"0.1.0\"\n"),
        ("crates/ignored/src/lib.rs", ""),
        ("crates/notacrate/README.md", "no manifest\n"),
        ("app/Cargo.toml", "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\nbuild = \"gen.rs\"\n[dependencies]\nmy-core = { path = \"../crates/core\" }\nderive = { path = \"../crates/derive\" }\nhelper = { path = \"../helper\" }\n[[bin]]\nname = \"server\"\npath = \"src/server.rs\"\n[[example]]\nname = \"demo\"\n"),
        ("app/gen.rs", "fn main() {}\n"),
        ("app/src/main.rs", "fn main() { println!(\"app\"); }\n"),
        ("app/src/server.rs", "fn main() {}\n"),
        ("app/examples/demo.rs", "fn main() {}\n"),
        ("app/examples/other.rs", "fn main() {}\n"),
        ("helper/Cargo.toml", "[package]\nname = \"helper\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
        ("helper/src/lib.rs", "pub fn h() {}\n"),
        ("vendor/shared/Cargo.toml", "[package]\nname = \"shared\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
        ("vendor/shared/src/lib.rs", ""),
    ];

    fn targets(recipe: &Recipe, pkg: &str) -> Vec<(TargetKind, String, String)> {
        let p = recipe.packages.iter().find(|p| p.name == pkg).unwrap_or_else(|| panic!("{pkg}: {recipe:?}"));
        p.targets.iter().map(|t| (t.kind, t.name.clone(), t.path.clone())).collect()
    }

    #[test]
    fn recipe_of_a_virtual_workspace() {
        let d = Dir::new("virtual");
        d.write(WORKSPACE);
        let r = prepare(&d.0.join("Cargo.toml")).unwrap();
        let names: Vec<&str> = r.packages.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, ["app", "my-core", "derive", "helper", "shared"]);
        let files: Vec<&str> = r.files.keys().map(String::as_str).collect();
        assert_eq!(
            files,
            [
                ".cargo/config.toml",
                "Cargo.lock",
                "Cargo.toml",
                "app/Cargo.toml",
                "crates/core/Cargo.toml",
                "crates/derive/Cargo.toml",
                "helper/Cargo.toml",
                "rust-toolchain.toml",
                "vendor/shared/Cargo.toml",
            ]
        );
        use TargetKind::*;
        let t = |k, n: &str, p: &str| (k, n.to_string(), p.to_string());
        assert_eq!(
            targets(&r, "my-core"),
            [
                t(BuildScript, "build-script-build", "crates/core/build.rs"),
                t(Lib, "my_core", "crates/core/src/lib.rs"),
                t(Bin, "tool", "crates/core/src/bin/tool.rs"),
                t(Test, "it", "crates/core/tests/it/main.rs"),
                t(Bench, "speed", "crates/core/benches/speed.rs"),
            ]
        );
        assert_eq!(targets(&r, "derive"), [t(ProcMacro, "derive", "crates/derive/src/lib.rs")]);
        assert_eq!(
            targets(&r, "app"),
            [
                t(BuildScript, "build-script-build", "app/gen.rs"),
                t(Bin, "app", "app/src/main.rs"),
                t(Bin, "server", "app/src/server.rs"),
                t(Example, "demo", "app/examples/demo.rs"),
                t(Example, "other", "app/examples/other.rs"),
            ]
        );
        // The recipe holds no source.
        assert!(!r.to_json().contains("real"));
        assert_eq!(Recipe::from_json(&r.to_json()).unwrap(), r);
    }

    #[test]
    fn recipe_ignores_source_contents() {
        let d = Dir::new("determinism");
        d.write(WORKSPACE);
        let before = prepare(&d.0.join("Cargo.toml")).unwrap().to_json();
        d.write(&[("app/src/main.rs", "fn main() { println!(\"changed\"); }\n"), ("crates/core/src/lib.rs", "pub fn other() {}\n")]);
        assert_eq!(prepare(&d.0.join("Cargo.toml")).unwrap().to_json(), before);
        // A manifest change is a new recipe.
        d.write(&[("helper/Cargo.toml", "[package]\nname = \"helper\"\nversion = \"0.2.0\"\nedition = \"2021\"\n")]);
        assert_ne!(prepare(&d.0.join("Cargo.toml")).unwrap().to_json(), before);
    }

    #[test]
    fn recipe_of_a_single_package_with_declared_targets() {
        let d = Dir::new("single");
        d.write(&[
            ("Cargo.toml", "[package]\nname = \"solo\"\nversion = \"0.1.0\"\nautobins = false\nbuild = false\n[lib]\nname = \"solo_lib\"\npath = \"lib/mod.rs\"\n[[bin]]\nname = \"a\"\n[[bin]]\nname = \"b\"\npath = \"tools/b.rs\"\n"),
            ("build.rs", ""),
            ("src/main.rs", ""),
            ("src/bin/a/main.rs", ""),
            ("src/bin/ignored.rs", ""),
        ]);
        let r = prepare(&d.0.join("Cargo.toml")).unwrap();
        use TargetKind::*;
        let t = |k, n: &str, p: &str| (k, n.to_string(), p.to_string());
        assert_eq!(targets(&r, "solo"), [t(Lib, "solo_lib", "lib/mod.rs"), t(Bin, "a", "src/bin/a/main.rs"), t(Bin, "b", "tools/b.rs")]);
    }

    #[test]
    fn recipe_rejects_paths_out_of_the_workspace() {
        let bad = r#"{"files": {"../x": ""}, "forge_recipe": 1, "packages": []}"#;
        assert!(Recipe::from_json(bad).unwrap_err().contains("leaves the workspace"));
        let bad = r#"{"files": {}, "forge_recipe": 1, "packages": [{"name": "a", "manifest": "/etc/Cargo.toml", "targets": []}]}"#;
        assert!(Recipe::from_json(bad).is_err());
        assert!(Recipe::from_json(r#"{"forge_recipe": 99}"#).unwrap_err().contains("version 99"));
    }

    #[test]
    fn skeleton_has_every_target_and_keeps_existing_files() {
        let src = Dir::new("skel-src");
        src.write(WORKSPACE);
        let recipe = prepare(&src.0.join("Cargo.toml")).unwrap();
        let out = Dir::new("skel-out");
        out.write(&[("helper/src/lib.rs", "pub fn mine() {}\n")]);
        let sk = materialize(&recipe, &out.0).unwrap();
        for (rel, text) in &recipe.files {
            assert_eq!(&fs::read_to_string(out.0.join(rel)).unwrap(), text, "{rel}");
        }
        assert_eq!(fs::read_to_string(out.0.join("app/src/main.rs")).unwrap(), "fn main() {}\n");
        assert_eq!(fs::read_to_string(out.0.join("crates/derive/src/lib.rs")).unwrap(), "");
        assert_eq!(fs::read_to_string(out.0.join("crates/core/build.rs")).unwrap(), "fn main() {}\n");
        assert!(fs::read_to_string(out.0.join("crates/core/benches/speed.rs")).unwrap().contains("fn main"));
        // Not replaced.
        assert_eq!(fs::read_to_string(out.0.join("helper/src/lib.rs")).unwrap(), "pub fn mine() {}\n");
        assert!(!sk.stubs.contains(&out.0.join("helper/src/lib.rs")));
        sk.remove_stubs();
        assert!(!out.0.join("app/src").exists());
        assert!(!out.0.join("crates/core/tests").exists());
        assert!(out.0.join("app/Cargo.toml").is_file());
        assert!(out.0.join("helper/src/lib.rs").is_file());
    }

    #[test]
    fn forgetting_the_workspace_keeps_the_dependencies() {
        let d = Dir::new("forget");
        let recipe = Recipe {
            files: BTreeMap::new(),
            packages: vec![Package {
                name: "my-app".into(),
                manifest: "Cargo.toml".into(),
                targets: vec![
                    Target { kind: TargetKind::Lib, name: "my_app".into(), path: "src/lib.rs".into() },
                    Target { kind: TargetKind::Bin, name: "my-app".into(), path: "src/main.rs".into() },
                    Target { kind: TargetKind::Test, name: "serde".into(), path: "tests/serde.rs".into() },
                ],
            }],
        };
        let p = "target/release";
        let kept = [
            "target/release/.fingerprint/serde-0123456789abcdef/lib-serde",
            "target/release/.fingerprint/my-app-extra-0123456789abcdef/x",
            "target/release/deps/libserde-0123456789abcdef.rlib",
            "target/release/deps/libmy_app_extra-0123456789abcdef.rlib",
            "target/release/build/serde-0123456789abcdef/output",
            "target/release/build/serde/0123456789abcdef/out/libserde-0123456789abcdef.rlib",
            "target/release/build/my-app-extra/0123456789abcdef/out/x",
        ];
        let removed = [
            "target/release/.fingerprint/my-app-0123456789abcdef/bin-my-app",
            "target/release/build/my-app-fedcba9876543210/output",
            "target/release/deps/libmy_app-0123456789abcdef.rlib",
            "target/release/deps/libmy_app-0123456789abcdef.rmeta",
            "target/release/deps/my_app-0123456789abcdef",
            "target/release/deps/my_app-0123456789abcdef.d",
            "target/release/my-app",
            "target/release/my-app.d",
            "target/release/libmy_app.rlib",
            "target/release/build/my-app/0123456789abcdef/out/libmy_app-0123456789abcdef.rlib",
        ];
        let files: Vec<(&str, &str)> = kept.iter().chain(&removed).map(|f| (*f, "")).collect();
        d.write(&files);
        assert_eq!(forget_workspace(&d.0.join(p), &recipe), removed.len());
        for f in kept {
            assert!(d.0.join(f).exists(), "{f}");
        }
        for f in removed {
            assert!(!d.0.join(f).exists(), "{f}");
        }
    }

    #[test]
    fn cook_arguments_go_to_forge_build() {
        let s = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let c = parse_cook(&s(&["--release", "--target=x86_64-unknown-linux-musl", "--bin", "app", "-p", "core", "--features", "a,b", "--locked", "--llvm", "--recipe-path", "r.json"])).unwrap();
        assert_eq!(c.recipe_path, "r.json");
        assert_eq!(c.profile_dir(), "release");
        assert_eq!(c.targets, ["x86_64-unknown-linux-musl"]);
        assert_eq!(c.build, s(&["--release", "--target", "x86_64-unknown-linux-musl", "--bin", "app", "-p", "core", "--features", "a,b", "--locked", "--llvm"]));
        assert_eq!(parse_cook(&s(&["--profile", "dev"])).unwrap().profile_dir(), "debug");
        assert_eq!(parse_cook(&s(&["--profile=dist"])).unwrap().profile_dir(), "dist");
        assert!(parse_cook(&s(&["--bogus"])).is_err());
        assert!(parse_cook(&s(&["--bin"])).is_err());
    }

    fn opts(target: &str, base: Base) -> InitOptions {
        InitOptions { bin: "srv".into(), target: TargetSpec::parse(target), base, port: Some(8080), locked: true }
    }

    #[test]
    fn dockerfiles_for_every_base_and_target() {
        for base in [Base::Scratch, Base::Distroless, Base::Alpine, Base::Debian] {
            for target in ["musl", "gnu", "aarch64-unknown-linux-musl", "x86_64-unknown-linux-gnu"] {
                let static_bin = target.contains("musl");
                let df = dockerfile(&opts(target, base));
                if !static_bin && matches!(base, Base::Scratch | Base::Alpine) {
                    assert!(df.is_err(), "{base:?} {target}");
                    continue;
                }
                let df = df.unwrap();
                assert!(df.starts_with("# syntax=docker/dockerfile:1\n"), "{df}");
                for needle in [
                    "FROM scratch AS forge-src",
                    "ARG FORGE_SRC=https://github.com/0xtlt/forge.git#main",
                    "--mount=type=bind,from=forge-src,target=/opt/forge-src",
                    "AS planner",
                    "AS builder",
                    "AS runtime",
                    "forge docker prepare --recipe-path recipe.json",
                    "COPY --from=planner /app/recipe.json recipe.json",
                    "--mount=type=cache,id=forge-store,target=/root/.forge/store",
                    "--mount=type=cache,id=cargo-registry,target=/usr/local/cargo/registry",
                    "--mount=type=cache,id=cargo-git,target=/usr/local/cargo/git",
                    "forge docker cook --release --llvm --locked",
                    "forge build --release --llvm --locked",
                    "COPY --from=forge-build /root/.forge/bin/forge /root/.forge/bin/forge",
                    "--bin srv",
                    "COPY --from=builder /out/srv /usr/local/bin/srv",
                    "EXPOSE 8080",
                    "ENTRYPOINT [\"/usr/local/bin/srv\"]",
                    "USER ",
                ] {
                    assert!(df.contains(needle), "{base:?} {target}: {needle}\n{df}");
                }
                // The recipe is cooked before the sources are copied.
                let cook = df.find("forge docker cook").unwrap();
                let copy = df[df.find("AS builder").unwrap()..].find("COPY . .").unwrap() + df.find("AS builder").unwrap();
                assert!(cook < copy);
                let runtime = df.lines().find(|l| l.ends_with("AS runtime")).unwrap();
                let expected = match (base, static_bin) {
                    (Base::Scratch, _) => "FROM scratch",
                    (Base::Distroless, true) => "FROM gcr.io/distroless/static-debian12:nonroot",
                    (Base::Distroless, false) => "FROM gcr.io/distroless/cc-debian12:nonroot",
                    (Base::Alpine, _) => "FROM alpine:",
                    (Base::Debian, _) => "FROM debian:bookworm-slim",
                };
                assert!(runtime.starts_with(expected), "{runtime}");
                match target {
                    "musl" => assert!(df.contains("--target \"$(uname -m)-unknown-linux-musl\"") && df.contains("rustup target add")),
                    "gnu" => assert!(!df.contains("--target ") && df.contains("cp target/release/srv /out/srv")),
                    t => assert!(df.contains(&format!("--target {t}")) && df.contains(&format!("cp target/{t}/release/srv"))),
                }
            }
        }
        let mut o = opts("musl", Base::Scratch);
        (o.port, o.locked) = (None, false);
        let df = dockerfile(&o).unwrap();
        assert!(!df.contains("EXPOSE") && df.contains("cook --release --llvm --target") && !df.contains("build --release --llvm --locked"));
    }

    #[test]
    fn binary_choice() {
        let d = Dir::new("bins");
        d.write(WORKSPACE);
        let r = prepare(&d.0.join("Cargo.toml")).unwrap();
        assert!(choose_bin(&r, None).unwrap_err().contains("app, server, tool"));
        assert_eq!(choose_bin(&r, Some("server")).unwrap(), "server");
        assert!(choose_bin(&r, Some("nope")).is_err());
        let d = Dir::new("bins-root");
        d.write(&[
            ("Cargo.toml", "[package]\nname = \"root\"\nversion = \"0.1.0\"\ndefault-run = \"b\"\n"),
            ("src/main.rs", ""),
            ("src/bin/b.rs", ""),
        ]);
        assert_eq!(choose_bin(&prepare(&d.0.join("Cargo.toml")).unwrap(), None).unwrap(), "b");
    }

    #[test]
    fn docker_build_arguments() {
        let d = Dir::new("build-args");
        d.write(&[("Dockerfile", "FROM scratch\n")]);
        let ctx = d.0.to_str().unwrap().to_string();
        let s = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let args = docker_build_args(&s(&["-t", "me/app:1", "--platform=linux/arm64", "--forge-src", "../forge", &ctx, "--", "--no-cache", "--build-arg", "X=1"]), |_| unreachable!()).unwrap();
        let file = format!("{ctx}/Dockerfile");
        let expected = ["build", "--file", &file, "--tag", "me/app:1", "--platform", "linux/arm64", "--build-context", "forge-src=../forge", "--no-cache", "--build-arg", "X=1", &ctx];
        assert_eq!(args, s(&expected));
        let args = docker_build_args(&s(&[&ctx]), |_| "x:latest".into()).unwrap();
        assert_eq!(args[4], "x:latest");
        assert!(docker_build_args(&s(&["/nonexistent-forge-dir"]), |_| String::new()).unwrap_err().contains("forge docker init"));
        assert_eq!(image_name("My_Crate!"), "my_crate");
        assert_eq!(image_name("--"), "app");
    }
}
