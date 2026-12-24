//! `forge docker`: container builds with cached dependency layers (`init`, `build`, `prepare`, `cook`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use serde_json::{Value, json};

const RECIPE_VERSION: u64 = 1;

fn forge_toolchain() -> &'static str {
    include_str!("../../../rust-toolchain.toml")
        .lines()
        .find_map(|l| l.trim().strip_prefix("channel"))
        .and_then(|rest| rest.split('"').nth(1))
        .unwrap_or("nightly")
}

const USAGE: &str = "usage:\n  \
forge docker init [--output PATH] [--target musl|gnu|TRIPLE] [--base scratch|distroless|alpine|debian]\n  \
\x20                 [--bin NAME] [--port PORT] [--manifest-path PATH] [--llvm] [--force]\n  \
forge docker build [-t TAG] [-f DOCKERFILE] [--platform P] [--forge-src DIR|GIT] [CONTEXT] [-- <docker args>...]\n  \
forge docker prepare [--recipe-path PATH] [--manifest-path PATH]\n  \
forge docker cook [--recipe-path PATH] [--release] [--profile P] [--target TRIPLE] [--bin NAME]\n  \
\x20                 [-p PKG] [--features F] [--all-features] [--no-default-features] [--locked]\n  \
\x20                 [--offline] [--frozen] [--target-dir DIR] [--llvm] [--no-build]";

pub fn cmd_with_toolchain(toolchain: Option<&str>, args: &[String]) -> i32 {
    if let [sub, rest @ ..] = args
        && matches!(sub.as_str(), "init" | "build" | "prepare" | "cook")
        && rest.iter().take_while(|a| *a != "--").any(|a| a == "-h" || a == "--help")
    {
        println!("{USAGE}");
        return 0;
    }
    let result = match args.first().map(String::as_str) {
        Some("prepare") => prepare_cmd(&args[1..]),
        Some("cook") => cook_cmd(toolchain, &args[1..]),
        Some("init") => init_cmd(&args[1..]),
        Some("build") => return build_cmd(&args[1..]),
        Some("-h" | "--help" | "help") => { println!("{USAGE}"); return 0; }
        _ => { eprintln!("{USAGE}"); return 2; }
    };
    match result {
        Ok(()) => 0,
        Err(e) => { eprintln!("forge docker: {e}"); 1 }
    }
}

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

const TARGET_KINDS: &[(TargetKind, &str)] = &[
    (TargetKind::BuildScript, "build-script"),
    (TargetKind::Lib, "lib"),
    (TargetKind::ProcMacro, "proc-macro"),
    (TargetKind::Bin, "bin"),
    (TargetKind::Example, "example"),
    (TargetKind::Test, "test"),
    (TargetKind::Bench, "bench"),
];

impl TargetKind {
    fn as_str(self) -> &'static str {
        TARGET_KINDS.iter().find(|(k, _)| *k == self).expect("known kind").1
    }

    fn parse(s: &str) -> Option<TargetKind> {
        TARGET_KINDS.iter().find(|(_, name)| *name == s).map(|(k, _)| *k)
    }

    fn stub(self) -> &'static str {
        match self {
            TargetKind::Lib | TargetKind::ProcMacro => "",
            TargetKind::Bin | TargetKind::Example | TargetKind::BuildScript => "fn main() {}\n",
            TargetKind::Test | TargetKind::Bench => "#![allow(dead_code)]\nfn main() {}\n",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Target {
    pub kind: TargetKind,
    pub name: String,
    /// Relative to workspace root, `/`-separated.
    pub path: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Package {
    pub name: String,
    /// Relative to workspace root, `/`-separated.
    pub manifest: String,
    pub targets: Vec<Target>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Recipe {
    /// Manifests, lockfile, and config: path -> exact content.
    pub files: BTreeMap<String, String>,
    /// Sorted by manifest path.
    pub packages: Vec<Package>,
}

impl Recipe {
    /// Deterministic pretty JSON (sorted keys/lists + trailing newline).
    pub fn to_json(&self) -> String {
        let packages: Vec<Value> = self
            .packages
            .iter()
            .map(|p| {
                let targets: Vec<Value> = p
                    .targets
                    .iter()
                    .map(|t| json!({ "kind": t.kind.as_str(), "name": t.name, "path": t.path }))
                    .collect();
                json!({ "manifest": p.manifest, "name": p.name, "targets": targets })
            })
            .collect();
        let root = json!({ "files": self.files, "forge_recipe": RECIPE_VERSION, "packages": packages });
        let mut text = serde_json::to_string_pretty(&root).expect("JSON");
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
        let str_field = |o: &Value, k: &str| o.get(k).and_then(Value::as_str).map(str::to_string).ok_or_else(bad);
        for p in v.get("packages").and_then(Value::as_array).ok_or_else(bad)? {
            let mut pkg = Package { name: str_field(p, "name")?, manifest: str_field(p, "manifest")?, targets: Vec::new() };
            check_relative(&pkg.manifest)?;
            for t in p.get("targets").and_then(Value::as_array).ok_or_else(bad)? {
                let kind = TargetKind::parse(&str_field(t, "kind")?).ok_or_else(bad)?;
                let target = Target { kind, name: str_field(t, "name")?, path: str_field(t, "path")? };
                check_relative(&target.path)?;
                pkg.targets.push(target);
            }
            recipe.packages.push(pkg);
        }
        Ok(recipe)
    }
}

/// Reject paths escaping the cooking directory.
fn check_relative(path: &str) -> Result<(), String> {
    if path.is_empty() || !Path::new(path).components().all(|c| matches!(c, Component::Normal(_))) {
        return Err(format!("invalid recipe: path {path:?} leaves the workspace"));
    }
    Ok(())
}

const ROOT_FILES: &[&str] = &["Cargo.lock", ".cargo/config.toml", ".cargo/config", "rust-toolchain.toml", "rust-toolchain"];

type Toml = toml_edit::Document<String>;

fn read_toml(path: &Path) -> Result<(String, Toml), String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let doc = Toml::parse(text.clone()).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok((text, doc))
}

fn table<'a>(t: &'a dyn toml_edit::TableLike, key: &str) -> Option<&'a dyn toml_edit::TableLike> {
    t.get(key).and_then(|v| v.as_table_like())
}

fn str_key<'a>(t: &'a dyn toml_edit::TableLike, key: &str) -> Option<&'a str> {
    t.get(key).and_then(|v| v.as_str())
}

fn bool_key(t: &dyn toml_edit::TableLike, key: &str) -> Option<bool> {
    t.get(key).and_then(|v| v.as_bool()).or_else(|| t.get(&key.replace('-', "_")).and_then(|v| v.as_bool()))
}

/// Collapse `.` and `..`; `None` if the path climbs above root or is absolute.
fn normalize(path: &Path) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    for c in path.components() {
        match c {
            Component::Normal(s) => parts.push(s.to_str()?.to_string()),
            Component::CurDir => {}
            Component::ParentDir => { parts.pop()?; }
            Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    Some(parts.join("/"))
}

fn join(dir: &str, rel: &str) -> String {
    if dir.is_empty() { rel.to_string() } else { format!("{dir}/{rel}") }
}

fn inside_root(canonical_root: Option<&Path>, path: &Path) -> bool {
    canonical_root.is_none_or(|root| fs::canonicalize(path).is_ok_and(|real| real.starts_with(root)))
}

fn wildcard(pattern: &[u8], name: &[u8]) -> bool {
    crate::util::glob_component(pattern, name, true)
}

/// Sorted `(name, is_dir)` entries of `root/dir` (`is_dir` follows symlinks, matching Cargo).
fn list_dir(root: &Path, dir: &str) -> Vec<(String, bool)> {
    let Ok(entries) = fs::read_dir(root.join(dir)) else { return Vec::new() };
    let mut v: Vec<(String, bool)> =
        entries.flatten().filter_map(|e| Some((e.file_name().into_string().ok()?, e.path().is_dir()))).collect();
    v.sort();
    v
}

fn subdirs(root: &Path, dir: &str) -> impl Iterator<Item = String> {
    list_dir(root, dir).into_iter().filter_map(|(n, is_dir)| is_dir.then_some(n))
}

/// Expand a `[workspace] members` pattern (`*`, `?`, `[...]`, `**`) under `root`, guarding symlink cycles and escapes.
fn expand_members(root: &Path, pattern: &str) -> Vec<String> {
    let canonical_root = fs::canonicalize(root).ok();
    let mut found = vec![String::new()];
    for part in pattern.split('/').filter(|p| !p.is_empty() && *p != ".") {
        let mut next = Vec::new();
        for dir in &found {
            if part == "**" {
                let (mut stack, mut visited) = (vec![dir.clone()], BTreeSet::new());
                while let Some(d) = stack.pop() {
                    let key = fs::canonicalize(root.join(&d)).unwrap_or_else(|_| root.join(&d));
                    if !visited.insert(key.clone()) {
                        continue;
                    }
                    next.push(d.clone());
                    if canonical_root.as_deref().is_some_and(|r| !key.starts_with(r)) {
                        continue;
                    }
                    let mut children: Vec<String> = subdirs(root, &d).map(|n| join(&d, &n)).collect();
                    children.reverse();
                    stack.extend(children);
                }
            } else if part.contains(['*', '?', '[']) {
                next.extend(subdirs(root, dir).filter(|n| wildcard(part.as_bytes(), n.as_bytes())).map(|n| join(dir, &n)));
            } else {
                next.push(join(dir, part));
            }
        }
        found = next;
    }
    found.sort();
    found.dedup();
    found
}

/// Cargo checks `exclude` and `members` literally (no glob expansion); an explicit member overrides `exclude`.
fn excluded(members: &[String], exclude: &[String], dir: &str) -> bool {
    let under = |list: &[String]| list.iter().any(|x| x.is_empty() || dir == x || dir.starts_with(&format!("{x}/")));
    under(exclude) && !under(members)
}

/// `[workspace.dependencies]` path entries from the nearest ancestor manifest with a `[workspace]` table.
fn workspace_dep_paths(root: &Path, dir: &str) -> BTreeMap<String, String> {
    let mut d = dir.to_string();
    loop {
        if let Ok((_, doc)) = read_toml(&root.join(join(&d, "Cargo.toml")))
            && let Some(ws) = table(doc.as_table(), "workspace")
        {
            let mut entries = Vec::new();
            entry_paths(table(ws, "dependencies"), &mut entries);
            return entries.into_iter().filter_map(|(name, p)| Some((name, normalize(&Path::new(&d).join(p))?))).collect();
        }
        match d.rsplit_once('/') {
            Some((parent, _)) => d = parent.to_string(),
            None if !d.is_empty() => d.clear(),
            None => return BTreeMap::new(),
        }
    }
}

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

fn package_targets(root: &Path, dir: &str, doc: &Toml, name: &str, ws_edition: Option<&str>) -> Vec<Target> {
    let pkg = table(doc.as_table(), "package");
    let edition = match pkg.and_then(|p| p.get("edition")) {
        None => Some("2015"),
        Some(v) => v.as_str().or_else(|| (v.get("workspace").and_then(|w| w.as_bool()) == Some(true)).then_some(ws_edition).flatten()),
    };
    // Edition 2015 disables auto-discovery for a kind when any target of that kind is manually declared.
    let auto = |key: &str, section: &str| {
        pkg.and_then(|p| p.get(key))
            .and_then(|v| v.as_bool())
            .unwrap_or_else(|| !(edition == Some("2015") && doc.get(section).is_some()))
    };
    let exists = |rel: &str| root.join(dir).join(rel).is_file();
    let mut targets = Vec::new();
    let mut push = |kind, name: String, rel: &str| {
        if let Some(path) = normalize(Path::new(&join(dir, rel))) {
            targets.push(Target { kind, name, path });
        }
    };

    match pkg.and_then(|p| p.get("build")) {
        Some(v) if v.as_bool() == Some(false) => {}
        Some(v) if v.as_str().is_some() => push(TargetKind::BuildScript, "build-script-build".into(), v.as_str().unwrap()),
        _ if exists("build.rs") => push(TargetKind::BuildScript, "build-script-build".into(), "build.rs"),
        _ => {}
    }

    let crate_name = name.replace('-', "_");
    if let Some(lib) = table(doc.as_table(), "lib") {
        let kind = if bool_key(lib, "proc-macro") == Some(true) { TargetKind::ProcMacro } else { TargetKind::Lib };
        push(kind, str_key(lib, "name").unwrap_or(&crate_name).to_string(), str_key(lib, "path").unwrap_or("src/lib.rs"));
    } else if auto("autolib", "lib") && exists("src/lib.rs") {
        push(TargetKind::Lib, crate_name, "src/lib.rs");
    }

    let kinds = [
        (TargetKind::Bin, "bin", "autobins", "src/bin"),
        (TargetKind::Example, "example", "autoexamples", "examples"),
        (TargetKind::Test, "test", "autotests", "tests"),
        (TargetKind::Bench, "bench", "autobenches", "benches"),
    ];
    for (kind, key, auto_key, auto_dir) in kinds {
        let declared: Vec<(String, String)> = target_tables(doc, key)
            .into_iter()
            .filter_map(|t| {
                let tname = str_key(t, "name")?;
                let rel = str_key(t, "path").map(str::to_string).unwrap_or_else(|| {
                    let (file, main) = (format!("{auto_dir}/{tname}.rs"), format!("{auto_dir}/{tname}/main.rs"));
                    if exists(&file) { file }
                    else if exists(&main) { main }
                    else if kind == TargetKind::Bin && (tname == name || exists("src/main.rs")) { "src/main.rs".into() }
                    else { file }
                });
                Some((tname.to_string(), rel))
            })
            .collect();
        for (n, rel) in &declared {
            push(kind, n.clone(), rel);
        }
        if auto(auto_key, key) {
            let mut found = Vec::new();
            if kind == TargetKind::Bin && exists("src/main.rs") {
                found.push((name.to_string(), "src/main.rs".to_string()));
            }
            for (n, p) in discover(root, &join(dir, auto_dir)) {
                let rel = if dir.is_empty() { p } else { p.strip_prefix(&format!("{dir}/")).unwrap_or(&p).to_string() };
                found.push((n, rel));
            }
            for (n, rel) in found {
                if !declared.iter().any(|(dn, drel)| *dn == n || normalize(Path::new(drel)) == normalize(Path::new(&rel))) {
                    push(kind, n, &rel);
                }
            }
        }
    }
    targets.sort();
    targets.dedup();
    targets
}

fn entry_paths(tbl: Option<&dyn toml_edit::TableLike>, out: &mut Vec<(String, String)>) {
    for (name, dep) in tbl.into_iter().flat_map(|t| t.iter()) {
        if let Some(p) = dep.as_table_like().and_then(|d| str_key(d, "path")) {
            out.push((name.to_string(), p.to_string()));
        }
    }
}

fn dependency_dirs(root: &Path, dir: &str, doc: &Toml, manifest_rel: &str) -> Vec<String> {
    let ws_deps = workspace_dep_paths(root, dir);
    let mut dirs = Vec::new();
    let mut add = |tbl: &dyn toml_edit::TableLike| {
        for key in ["dependencies", "dev-dependencies", "dev_dependencies", "build-dependencies", "build_dependencies"] {
            let Some(deps) = table(tbl, key) else { continue };
            for (name, dep) in deps.iter() {
                let Some(dep) = dep.as_table_like() else { continue };
                if let Some(p) = str_key(dep, "path") {
                    match normalize(&Path::new(dir).join(p)) {
                        Some(d) => dirs.push(d),
                        None => eprintln!("forge docker: warning: {p} (from {manifest_rel}) is outside the workspace; the recipe leaves it out"),
                    }
                } else if dep.get("workspace").and_then(|w| w.as_bool()) == Some(true)
                    && let Some(d) = ws_deps.get(name)
                {
                    dirs.push(d.clone());
                }
            }
        }
    };
    add(doc.as_table());
    for (_, t) in table(doc.as_table(), "target").into_iter().flat_map(|t| t.iter()) {
        if let Some(t) = t.as_table_like() {
            add(t);
        }
    }
    dirs
}

/// Include all UTF-8 source files of a patched crate, skipping hidden files, symlinks, `target/`, and nested crates.
fn package_sources(root: &Path, dir: &str, files: &mut BTreeMap<String, String>) -> Result<(), String> {
    let mut stack = vec![dir.to_string()];
    while let Some(d) = stack.pop() {
        let Ok(entries) = fs::read_dir(root.join(&d)) else { continue };
        for e in entries.flatten() {
            let (Ok(name), Ok(ty)) = (e.file_name().into_string(), e.file_type()) else { continue };
            if name.starts_with('.') || ty.is_symlink() {
                continue;
            }
            let rel = join(&d, &name);
            if ty.is_dir() {
                if !(d == dir && name == "target") && !e.path().join("Cargo.toml").is_file() {
                    stack.push(rel);
                }
            } else if ty.is_file() {
                match fs::read(e.path()).map(String::from_utf8) {
                    Ok(Ok(text)) => drop(files.insert(rel, text)),
                    Ok(Err(_)) => eprintln!("forge docker: warning: {rel} is not UTF-8 text; the recipe leaves it out"),
                    Err(err) => return Err(format!("{}: {err}", e.path().display())),
                }
            }
        }
    }
    Ok(())
}

/// Build the recipe for the workspace rooted at `manifest`; `[patch]`/`[replace]` crates are kept whole.
pub fn prepare(manifest: &Path) -> Result<Recipe, String> {
    let root = manifest.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let (root_text, root_doc) = read_toml(manifest)?;
    let ws_edition = root_doc.get("workspace").and_then(|w| w.get("package")).and_then(|p| p.get("edition")).and_then(|e| e.as_str());
    let mut recipe = Recipe::default();
    recipe.files.insert("Cargo.toml".into(), root_text);
    for file in ROOT_FILES {
        let path = root.join(file);
        if path.is_file() {
            recipe.files.insert((*file).to_string(), fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?);
        }
    }

    let mut queue: Vec<String> = root_doc.get("package").is_some().then(String::new).into_iter().collect();
    let mut root_paths = Vec::new();
    if let Some(ws) = table(root_doc.as_table(), "workspace") {
        let paths = |key: &str| -> Vec<String> {
            ws.get(key)
                .and_then(|e| e.as_array())
                .map(|a| a.iter().filter_map(|v| v.as_str()).filter_map(|s| normalize(Path::new(s))).collect())
                .unwrap_or_default()
        };
        let (member_paths, exclude) = (paths("members"), paths("exclude"));
        for pattern in ws.get("members").and_then(|m| m.as_array()).into_iter().flatten().filter_map(|v| v.as_str()) {
            for dir in expand_members(root, pattern) {
                let Some(dir) = normalize(Path::new(&dir)) else {
                    eprintln!("forge docker: warning: member {pattern} is outside the workspace; the recipe leaves it out");
                    continue;
                };
                if !excluded(&member_paths, &exclude, &dir) && root.join(&dir).join("Cargo.toml").is_file() {
                    queue.push(dir);
                }
            }
        }
        entry_paths(table(ws, "dependencies"), &mut root_paths);
    }

    let mut patches = Vec::new();
    for (_, source) in table(root_doc.as_table(), "patch").into_iter().flat_map(|p| p.iter()) {
        entry_paths(source.as_table_like(), &mut patches);
    }
    entry_paths(table(root_doc.as_table(), "replace"), &mut patches);
    for (_, p) in &root_paths {
        if normalize(Path::new(p)).is_none() {
            eprintln!("forge docker: warning: {p} is outside the workspace; the recipe leaves it out");
        }
    }
    let mut real_queue = Vec::new();
    for (_, p) in &patches {
        match normalize(Path::new(p)) {
            Some(dir) => { real_queue.push(dir.clone()); queue.push(dir); }
            None => eprintln!("forge docker: warning: {p} is outside the workspace; the recipe leaves it out"),
        }
    }

    let canonical_root = fs::canonicalize(root).ok();
    let mut real = BTreeSet::new();
    while let Some(dir) = real_queue.pop() {
        if !real.insert(dir.clone()) {
            continue;
        }
        let manifest_rel = join(&dir, "Cargo.toml");
        let path = root.join(&manifest_rel);
        if !dir.is_empty() && !inside_root(canonical_root.as_deref(), &path) {
            continue;
        }
        if let Ok((_, doc)) = read_toml(&path) {
            real_queue.extend(dependency_dirs(root, &dir, &doc, &manifest_rel));
        }
    }

    let (mut seen, mut packages) = (BTreeSet::new(), BTreeMap::new());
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
        if !dir.is_empty() && !inside_root(canonical_root.as_deref(), &path) {
            eprintln!("forge docker: warning: {dir} is outside the workspace; the recipe leaves it out");
            continue;
        }
        let (text, doc) = read_toml(&path)?;
        queue.extend(dependency_dirs(root, &dir, &doc, &manifest_rel));
        recipe.files.insert(manifest_rel.clone(), text);
        let Some(name) = table(doc.as_table(), "package").and_then(|p| str_key(p, "name")) else { continue };
        if real.contains(&dir) {
            eprintln!(
                "forge docker: note: {name} ({}) replaces a dependency ([patch] or [replace]): the recipe holds its \
                 sources, so the dependencies are compiled against it, and editing it rebuilds them",
                if dir.is_empty() { "." } else { &dir }
            );
            package_sources(root, &dir, &mut recipe.files)?;
            continue;
        }
        let targets = package_targets(root, &dir, &doc, name, ws_edition);
        packages.insert(manifest_rel.clone(), Package { name: name.to_string(), manifest: manifest_rel, targets });
    }
    recipe.packages = packages.into_values().collect();
    Ok(recipe)
}

fn take_value(args: &[String], i: &mut usize, flag: &str) -> Result<Option<String>, String> {
    let a = &args[*i];
    if a == flag {
        *i += 1;
        return args.get(*i).cloned().map(Some).ok_or_else(|| format!("{flag} needs a value"));
    }
    Ok(a.strip_prefix(flag).and_then(|r| r.strip_prefix('=')).map(str::to_string))
}

fn take_any_value(args: &[String], i: &mut usize, flags: &[&str]) -> Result<Option<String>, String> {
    for flag in flags {
        if let Some(v) = take_value(args, i, flag)? {
            return Ok(Some(v));
        }
    }
    Ok(None)
}

fn prepare_cmd(args: &[String]) -> Result<(), String> {
    let (mut recipe_path, mut manifest, mut i) = ("recipe.json".to_string(), "Cargo.toml".to_string(), 0);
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

/// Files and stubs created by [`materialize`].
#[derive(Debug, Default)]
pub struct Skeleton {
    pub files: Vec<PathBuf>,
    pub stubs: Vec<PathBuf>,
    pub dirs: Vec<PathBuf>,
}

/// Create `root/rel` without following symlinks or overwriting existing files (`None` if already present).
fn create_below(root: &Path, rel: &str, text: &str, dirs: &mut Vec<PathBuf>) -> Result<Option<PathBuf>, String> {
    use std::io::{ErrorKind, Write};
    check_relative(rel)?;
    let parts: Vec<Component> = Path::new(rel).components().collect();
    let Some((file, parents)) = parts.split_last() else { return Err(format!("invalid recipe: empty path {rel:?}")) };
    let escape = |p: &Path, what: &str| format!("{}: {what}; the recipe does not write through it", p.display());
    let mut path = root.to_path_buf();
    for c in parents {
        path.push(c);
        match fs::symlink_metadata(&path) {
            Ok(m) if m.file_type().is_symlink() => return Err(escape(&path, "a symbolic link")),
            Ok(m) if m.is_dir() => {}
            Ok(_) => return Err(escape(&path, "not a directory")),
            Err(e) if e.kind() == ErrorKind::NotFound => {
                fs::create_dir(&path).map_err(|e| format!("{}: {e}", path.display()))?;
                dirs.push(path.clone());
            }
            Err(e) => return Err(format!("{}: {e}", path.display())),
        }
    }
    path.push(file);
    match fs::symlink_metadata(&path) {
        Ok(m) if m.file_type().is_symlink() && fs::metadata(&path).is_err() => return Err(escape(&path, "a dangling symbolic link")),
        Ok(_) => return Ok(None),
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        Err(e) => return Err(format!("{}: {e}", path.display())),
    }
    let mut options = fs::OpenOptions::new();
    // `create_new` (`O_EXCL`) + `O_NOFOLLOW` prevents following a final-component symlink.
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW);
    }
    let mut f = options.open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    f.write_all(text.as_bytes()).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Some(path))
}

/// Write recipe files and target stubs under `root` without overwriting existing files or crossing symlinks.
pub fn materialize(recipe: &Recipe, root: &Path) -> Result<Skeleton, String> {
    let mut sk = Skeleton::default();
    for (rel, text) in &recipe.files {
        if let Some(path) = create_below(root, rel, text, &mut sk.dirs)? {
            sk.files.push(path);
        }
    }
    for pkg in &recipe.packages {
        for t in &pkg.targets {
            if let Some(path) = create_below(root, &t.path, t.kind.stub(), &mut sk.dirs)? {
                sk.stubs.push(path);
            }
        }
    }
    Ok(sk)
}

impl Skeleton {
    pub fn remove_stubs(&self) {
        for f in &self.stubs {
            let _ = fs::remove_file(f);
        }
        for d in self.dirs.iter().rev() {
            let _ = fs::remove_dir(d);
        }
    }
}

fn is_real_dir(p: &Path) -> bool {
    fs::symlink_metadata(p).is_ok_and(|m| m.is_dir())
}

fn hash_of<'a>(entry: &'a str, name: &str) -> Option<&'a str> {
    entry.strip_prefix(name).and_then(|r| r.strip_prefix('-')).filter(|h| h.len() >= 8 && h.bytes().all(|b| b.is_ascii_hexdigit()))
}

fn dep_info_files(text: &str) -> impl Iterator<Item = String> + '_ {
    text.lines().filter_map(|l| l.strip_suffix(':')).filter(|p| !p.is_empty()).map(|p| p.replace("\\ ", " "))
}

fn contains(haystack: &[u8], needle: &str) -> bool {
    !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle.as_bytes())
}

/// Inspect a Cargo fingerprint dir: `Some(false)` only when provably a foreign (registry/git) crate; `None` if empty.
fn compiled_from_stub(dir: &Path, needles: &[String]) -> Option<bool> {
    let Ok(rd) = fs::read_dir(dir) else { return None };
    let mut any = false;
    for e in rd.flatten() {
        let path = e.path();
        if path.extension().is_none_or(|x| x != "json") {
            continue;
        }
        any = true;
        let Some(fp) = fs::read_to_string(&path).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok()) else { return Some(true) };
        let Some(local) = fp.get("local").and_then(Value::as_array) else { return Some(true) };
        for l in local {
            if let Some(dep_info) = l.get("CheckDepInfo").and_then(|c| c.get("dep_info")).and_then(Value::as_str) {
                let Some(file) = Path::new(dep_info).file_name() else { return Some(true) };
                let Ok(bytes) = fs::read(dir.join(file)) else { return Some(true) };
                if needles.iter().any(|n| contains(&bytes, n)) {
                    return Some(true);
                }
            } else if let Some(p) = l.get("Precalculated").and_then(Value::as_str) {
                if !(p.starts_with(|c: char| c.is_ascii_digit()) && p.bytes().all(|b| b.is_ascii_alphanumeric() || b".+-".contains(&b))) {
                    return Some(true);
                }
            } else {
                return Some(true);
            }
        }
    }
    any.then_some(false)
}

/// Remove outputs compiled from workspace stubs in `profile_dir`, keeping provably foreign crates with colliding names.
fn forget_workspace(profile_dir: &Path, recipe: &Recipe, root: &Path) -> usize {
    let mut packages: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let (mut libs, mut bins, mut outputs) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
    let mut roots = vec![std::env::current_dir().map(|d| d.join(root)).unwrap_or_else(|_| root.to_path_buf())];
    if let Ok(c) = root.canonicalize() {
        roots.push(c);
    }
    let mut absolute = Vec::new();
    for p in &recipe.packages {
        let dir = p.manifest.strip_suffix("Cargo.toml").unwrap_or("");
        let needles = packages.entry(p.name.clone()).or_default();
        for t in &p.targets {
            needles.push(t.path.strip_prefix(dir).unwrap_or(&t.path).to_string());
            needles.push(t.path.clone());
            absolute.extend(roots.iter().map(|r| r.join(&t.path).to_string_lossy().into_owned()));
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
    if !is_real_dir(profile_dir) {
        return 0;
    }
    let entries = |dir: &Path| -> Vec<(String, PathBuf)> {
        if !is_real_dir(dir) {
            return Vec::new();
        }
        let mut v: Vec<(String, PathBuf)> = fs::read_dir(dir)
            .map(|rd| {
                rd.flatten()
                    .filter(|e| e.file_type().is_ok_and(|ft| !ft.is_symlink()))
                    .filter_map(|e| Some((e.file_name().into_string().ok()?, e.path())))
                    .collect()
            })
            .unwrap_or_default();
        v.sort();
        v
    };

    let mut foreign = BTreeSet::new();
    for (name, path) in entries(&profile_dir.join(".fingerprint")) {
        if let Some((hash, needles)) = packages.iter().find_map(|(p, n)| Some((hash_of(&name, p)?, n)))
            && compiled_from_stub(&path, needles) == Some(false)
        {
            foreign.insert(hash.to_string());
        }
    }
    for (pkg, needles) in &packages {
        for (hash, path) in entries(&profile_dir.join("build").join(pkg)) {
            if compiled_from_stub(&path.join("fingerprint"), needles) == Some(false) {
                foreign.insert(hash);
            }
        }
    }
    for (name, path) in entries(&profile_dir.join("deps")) {
        let Some(stem) = name.strip_suffix(".d") else { continue };
        let Some(hash) = libs.iter().chain(&bins).find_map(|c| hash_of(stem, c)) else { continue };
        let text = fs::read_to_string(&path).unwrap_or_default();
        if dep_info_files(&text).any(|f| roots.iter().any(|r| absolute.contains(&r.join(&f).to_string_lossy().into_owned()))) {
            foreign.remove(hash);
        }
    }

    let mut removed = 0;
    let mut remove = |path: PathBuf| {
        let Ok(md) = fs::symlink_metadata(&path) else { return };
        if !md.file_type().is_symlink() && (if md.is_dir() { fs::remove_dir_all(&path) } else { fs::remove_file(&path) }).is_ok() {
            removed += 1;
        }
    };
    let ours = |hash: &str| !foreign.contains(hash);
    for sub in [".fingerprint", "build"] {
        for (name, path) in entries(&profile_dir.join(sub)) {
            if sub == "build" && path.is_dir() && packages.contains_key(&name) {
                for (hash, unit) in entries(&path) {
                    if ours(&hash) { remove(unit); }
                }
                let _ = fs::remove_dir(&path);
            } else if packages.keys().any(|p| hash_of(&name, p).is_some_and(ours)) {
                remove(path);
            }
        }
    }
    let any_ours = |set: &BTreeSet<String>, stem: &str| set.iter().any(|c| hash_of(stem, c).is_some_and(ours));
    for sub in ["deps", "examples", "incremental"] {
        for (name, path) in entries(&profile_dir.join(sub)) {
            let stem = name.split('.').next().unwrap_or("");
            if stem.strip_prefix("lib").is_some_and(|s| any_ours(&libs, s))
                || any_ours(&libs, stem)
                || any_ours(&bins, stem)
                || (sub == "examples" && outputs.contains(stem))
            {
                remove(path);
            }
        }
    }
    for (name, path) in entries(profile_dir) {
        if path.is_dir() { continue; }
        let stem = name.split('.').next().unwrap_or("");
        if stem.strip_prefix("lib").is_some_and(|s| libs.contains(s)) || outputs.contains(stem) || libs.contains(stem) {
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
        config_build_key(root, "target-dir").map(|d| root.join(d)).unwrap_or_else(|| root.join("target"))
    }

    fn build_dir(&self, root: &Path) -> Option<PathBuf> {
        let Some(d) = std::env::var("CARGO_BUILD_BUILD_DIR").ok().or_else(|| config_build_key(root, "build-dir")) else {
            return Some(self.target_dir(root));
        };
        let workspace = std::env::current_dir().map(|c| c.join(root)).unwrap_or_else(|_| root.to_path_buf());
        let mut d = d.replace("{workspace-root}", &workspace.to_string_lossy());
        if d.contains("{cargo-cache-home}") {
            d = d.replace("{cargo-cache-home}", &crate::util::cargo_home(None)?.to_string_lossy());
        }
        if d.contains('{') {
            eprintln!("forge docker: warning: build.build-dir {d:?} has a template this cannot resolve; its outputs of the stubs stay");
            return None;
        }
        Some(root.join(d))
    }
}

fn config_build_key(root: &Path, key: &str) -> Option<String> {
    [".cargo/config.toml", ".cargo/config"].iter().find_map(|cfg| {
        let (_, doc) = read_toml(&root.join(cfg)).ok()?;
        table(doc.as_table(), "build").and_then(|b| str_key(b, key)).map(str::to_string)
    })
}

fn lock_dependencies(lock: &str, workspace: &BTreeSet<&str>) -> usize {
    let Ok(doc) = toml_edit::Document::parse(lock) else { return 0 };
    doc.get("package")
        .and_then(|p| p.as_array_of_tables())
        .map_or(0, |pkgs| pkgs.iter().filter(|p| p.get("name").and_then(|n| n.as_str()).is_some_and(|n| !workspace.contains(n))).count())
}

fn has_fingerprints(dirs: &[PathBuf]) -> bool {
    let non_empty = |d: &Path| fs::read_dir(d).is_ok_and(|mut rd| rd.next().is_some());
    dirs.iter().any(|d| {
        non_empty(&d.join(".fingerprint"))
            || fs::read_dir(d.join("build")).is_ok_and(|rd| {
                rd.flatten().any(|pkg| fs::read_dir(pkg.path()).is_ok_and(|units| units.flatten().any(|u| u.path().join("fingerprint").is_dir())))
            })
    })
}

fn forget_stubs(dirs: &[PathBuf], recipe: &Recipe, root: &Path) -> (bool, usize) {
    (has_fingerprints(dirs), dirs.iter().map(|d| forget_workspace(d, recipe, root)).sum())
}

fn check_cooked(recipe: &Recipe, lock: &str, cooked: bool, shown: &Path) -> Result<(), String> {
    let workspace: BTreeSet<&str> = recipe.packages.iter().map(|p| p.name.as_str()).collect();
    let deps = lock_dependencies(lock, &workspace);
    if deps == 0 || cooked {
        return Ok(());
    }
    Err(format!(
        "the build left no outputs of the {deps} dependencies in {}: the cargo that ran keeps them elsewhere, and the next build would compile them again (FORGE_CARGO selects the cargo)",
        shown.display()
    ))
}

fn cook_cmd(toolchain: Option<&str>, args: &[String]) -> Result<(), String> {
    let c = parse_cook(args)?;
    let recipe = Recipe::from_json(&fs::read_to_string(&c.recipe_path).map_err(|e| format!("{}: {e}", c.recipe_path))?)?;
    let root = Path::new(".");
    let skeleton = materialize(&recipe, root)?;
    eprintln!("forge docker: skeleton of {} packages ({} files, {} stubs)", recipe.packages.len(), skeleton.files.len(), skeleton.stubs.len());
    if c.no_build {
        return Ok(());
    }
    let mut cmd = Command::new(std::env::current_exe().map_err(|e| e.to_string())?);
    if let Some(tc) = toolchain {
        cmd.arg(format!("+{tc}"));
    }
    let status = cmd.arg("build").args(&c.build).status();
    skeleton.remove_stubs();
    let (profile, build_dir) = (c.profile_dir(), c.build_dir(root));
    let mut dirs = Vec::new();
    for base in [Some(c.target_dir(root)), build_dir.clone()].into_iter().flatten() {
        if !is_real_dir(&base) {
            continue;
        }
        let direct = base.join(&profile);
        if is_real_dir(&direct) {
            dirs.push(direct);
        }
        if let Ok(rd) = fs::read_dir(&base) {
            let mut sub: Vec<PathBuf> = rd
                .flatten()
                .filter(|e| e.file_type().is_ok_and(|ft| ft.is_dir()))
                .map(|e| e.path().join(&profile))
                .filter(|p| is_real_dir(p))
                .collect();
            sub.sort();
            dirs.extend(sub);
        }
    }
    dirs.sort();
    dirs.dedup();
    let (cooked, removed) = forget_stubs(&dirs, &recipe, root);
    let status = status.map_err(|e| format!("could not run forge build: {e}"))?;
    if !status.success() {
        return Err(format!("forge build failed ({status})"));
    }
    if build_dir.is_some() {
        let lock = fs::read_to_string(root.join("Cargo.lock")).unwrap_or_default();
        check_cooked(&recipe, &lock, cooked, &c.target_dir(root).join(&profile))?;
    }
    eprintln!("forge docker: dependencies cooked; {removed} outputs of the workspace's stubs removed");
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TargetSpec {
    Musl,
    Gnu,
    Triple(String),
}

/// Validate target triple (`[A-Za-z0-9_.-]`, no leading `-`/`.`) interpolated unquoted into Dockerfile.
fn check_triple(t: &str) -> Result<(), String> {
    if !t.is_empty() && !t.starts_with(['-', '.']) && t.bytes().all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b)) {
        Ok(())
    } else {
        Err(format!("invalid target {t:?}: a target triple is made of [A-Za-z0-9_.-]"))
    }
}

/// Validate binary name (`[A-Za-z0-9_-]`, no leading `-`) interpolated unquoted into Dockerfile.
fn check_bin(name: &str) -> Result<(), String> {
    if !name.is_empty() && !name.starts_with('-') && name.bytes().all(|b| b.is_ascii_alphanumeric() || b"_-".contains(&b)) {
        Ok(())
    } else {
        Err(format!("invalid binary name {name:?}: a binary name is made of [A-Za-z0-9_-]"))
    }
}

fn parse_port(s: &str) -> Result<u16, String> {
    s.parse::<u16>().ok().filter(|&p| p != 0).ok_or_else(|| format!("invalid port {s:?} (1-65535)"))
}

impl TargetSpec {
    fn parse(s: &str) -> Result<TargetSpec, String> {
        Ok(match s {
            "musl" => TargetSpec::Musl,
            "gnu" => TargetSpec::Gnu,
            t => { check_triple(t)?; TargetSpec::Triple(t.to_string()) }
        })
    }

    fn is_static(&self) -> bool {
        match self { TargetSpec::Musl => true, TargetSpec::Gnu => false, TargetSpec::Triple(t) => t.contains("-musl") }
    }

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
        match s {
            "scratch" => Ok(Base::Scratch),
            "distroless" => Ok(Base::Distroless),
            "alpine" => Ok(Base::Alpine),
            "debian" => Ok(Base::Debian),
            _ => Err(format!("unknown base {s:?} (scratch, distroless, alpine or debian)")),
        }
    }
}

#[derive(Clone, Debug)]
pub struct InitOptions {
    pub bin: String,
    pub target: TargetSpec,
    pub base: Base,
    pub port: Option<u16>,
    pub locked: bool,
    pub llvm: bool,
}

const CACHE_MOUNTS: &str = "--mount=type=cache,id=forge-store,target=/root/.forge/store \\\n    \
--mount=type=cache,id=cargo-registry,target=/usr/local/cargo/registry \\\n    \
--mount=type=cache,id=cargo-git,target=/usr/local/cargo/git \\\n    ";

pub fn dockerfile(o: &InitOptions) -> Result<String, String> {
    check_bin(&o.bin)?;
    if let TargetSpec::Triple(t) = &o.target {
        check_triple(t)?;
    }
    if o.port == Some(0) {
        return Err("invalid port 0 (1-65535)".into());
    }
    let runtime = match (o.base, o.target.is_static()) {
        (Base::Scratch, false) => return Err("a scratch image needs a static executable: use --target musl, or --base distroless|debian".into()),
        (Base::Alpine, false) => return Err("alpine has no glibc: use --target musl, or --base distroless|debian".into()),
        (Base::Scratch, true) => "scratch",
        (Base::Distroless, true) => "gcr.io/distroless/static-debian12:nonroot",
        (Base::Distroless, false) => "gcr.io/distroless/cc-debian12:nonroot",
        (Base::Alpine, true) => "alpine:3.20",
        (Base::Debian, _) => "debian:bookworm-slim",
    };
    let (bin, locked, llvm) = (&o.bin, if o.locked { " --locked" } else { "" }, if o.llvm { " --llvm" } else { "" });
    let shell_triple = o.target.shell_triple();
    let target_flag = shell_triple.as_ref().map(|t| format!(" --target {t}")).unwrap_or_default();
    let out_dir = shell_triple.as_ref().map_or_else(|| "target/release".into(), |t| format!("target/{}/release", t.trim_matches('"')));
    let rustup_target = match (&shell_triple, o.llvm) {
        (Some(t), true) => format!("# The target's standard library.\nRUN rustup target add {t}\n"),
        (Some(t), false) => format!("# The target's standard library, for the toolchain of the Forge backend.\nARG FORGE_TOOLCHAIN\nRUN rustup target add --toolchain \"$FORGE_TOOLCHAIN\" {t}\n"),
        (None, _) => String::new(),
    };
    let stages_doc = if o.llvm {
        "# Stages: forge (the driver) -> planner (recipe.json) -> builder (dependencies,\n\
         # cached until a manifest or Cargo.lock changes, then the workspace) -> runtime.\n\n"
    } else {
        "# Stages: forge (the driver and its backend, librustc_codegen_forge.so) -> planner\n\
         # (recipe.json) -> builder (dependencies, cached until a manifest or Cargo.lock\n\
         # changes, then the workspace) -> runtime. Compiled by Forge, not LLVM, on\n\
         # linux/arm64 and linux/amd64 (`forge docker init --llvm` for LLVM).\n\n"
    };
    let forge_build = |packages: &str, keep: &str| {
        format!(
            "RUN --mount=type=bind,from=forge-src,target=/opt/forge-src \\\n    \
             --mount=type=cache,id=cargo-registry,target=/usr/local/cargo/registry \\\n    \
             --mount=type=cache,id=cargo-git,target=/usr/local/cargo/git \\\n    \
             --mount=type=cache,id=forge-src-target,target=/opt/forge-target \\\n    \
             cargo +\"$FORGE_TOOLCHAIN\" build --release --locked --manifest-path /opt/forge-src/Cargo.toml \\\n\
             \x20       --target-dir /opt/forge-target {packages} \\\n && {keep}\n\n"
        )
    };
    let forge_stages = if o.llvm {
        format!(
            "# ---- forge: the `forge` driver ------------------------------------------------\n\
             # `forge` drives cargo with LLVM (`--llvm`), its shared store and `forge docker\n\
             # cook`: the Forge backend is not built (`forge docker init` without `--llvm`).\n\
             FROM ${{RUST_IMAGE}} AS forge-build\nARG FORGE_TOOLCHAIN\n\
             RUN rustup toolchain install \"$FORGE_TOOLCHAIN\" --profile minimal\n\
             {}\
             FROM ${{RUST_IMAGE}} AS forge\n\
             COPY --from=forge-build /root/.forge/bin/forge /root/.forge/bin/forge\n\
             ENV PATH=/root/.forge/bin:$PATH\n\n",
            forge_build("-p forge-tool", "install -D -m 755 /opt/forge-target/release/forge /root/.forge/bin/forge")
        )
    } else {
        format!(
            "# ---- forge-toolchain: the nightly rustc that loads the Forge backend -----------\n\
             FROM ${{RUST_IMAGE}} AS forge-toolchain\nARG FORGE_TOOLCHAIN\n\
             RUN rustup toolchain install \"$FORGE_TOOLCHAIN\" --profile minimal\n\n\
             # ---- forge-build: `forge` and its backend, librustc_codegen_forge.so -----------\n\
             # The backend links against rustc itself (`rustc-dev`), for the image's host:\n\
             # aarch64-unknown-linux-gnu on linux/arm64, x86_64-unknown-linux-gnu on linux/amd64.\n\
             FROM forge-toolchain AS forge-build\nARG FORGE_TOOLCHAIN\n\
             RUN rustup component add --toolchain \"$FORGE_TOOLCHAIN\" rustc-dev llvm-tools\n\
             {}\
             # ---- forge: `forge setup` installs both under /root/.forge --------------------\n\
             # `forge doctor` fails the build here if rustc cannot load the backend.\n\
             FROM forge-toolchain AS forge\nENV PATH=/root/.forge/bin:$PATH\n\
             RUN --mount=type=bind,from=forge-build,source=/opt/forge,target=/opt/forge \\\n    \
             /opt/forge/forge setup --backend /opt/forge/librustc_codegen_forge.so \\\n && forge doctor\n\n",
            forge_build(
                "-p forge-tool -p rustc_codegen_forge",
                "install -D -m 755 -t /opt/forge /opt/forge-target/release/forge \\\n        /opt/forge-target/release/librustc_codegen_forge.so"
            )
        )
    };
    let (prep, user) = match o.base {
        Base::Scratch => ("COPY --from=builder /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt\n", "65534:65534"),
        Base::Distroless => ("", "nonroot:nonroot"),
        Base::Alpine => ("RUN apk add --no-cache ca-certificates && addgroup -S app && adduser -S -G app app\n", "app"),
        Base::Debian => (
            "RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \\\n && rm -rf /var/lib/apt/lists/* && useradd --system --uid 10001 --no-create-home app\n",
            "app",
        ),
    };
    let expose = o.port.map(|p| format!("EXPOSE {p}\n")).unwrap_or_default();
    let entrypoint = Value::Array(vec![Value::String(format!("/usr/local/bin/{bin}"))]);
    Ok(format!(
        "# syntax=docker/dockerfile:1\n\
         # Generated by `forge docker init`. Build it with `forge docker build`.\n#\n\
         {stages_doc}\
         ARG RUST_IMAGE=rust:1-bookworm\nARG FORGE_TOOLCHAIN={}\n\
         # Forge's sources: a git URL and a branch, tag or commit. A private repository\n\
         # needs a token: forge docker build -- --secret id=GIT_AUTH_TOKEN,env=GITHUB_TOKEN\n\
         # A local checkout instead: forge docker build --forge-src ../forge\n\
         ARG FORGE_SRC=https://github.com/0xtlt/forge.git#main\n\n\
         # ---- forge-src (`--build-context forge-src=DIR` replaces it) -------------------\n\
         FROM scratch AS forge-src\nARG FORGE_SRC\nADD ${{FORGE_SRC}} /\n\n\
         {forge_stages}\
         # ---- planner: the recipe only changes with the manifests -----------------------\n\
         FROM forge AS planner\nWORKDIR /app\nCOPY . .\nRUN forge docker prepare --recipe-path recipe.json\n\n\
         # ---- builder ---------------------------------------------------------------\n\
         FROM forge AS builder\nWORKDIR /app\n{rustup_target}\
         ENV CARGO_PROFILE_RELEASE_STRIP=symbols\n\
         COPY --from=planner /app/recipe.json recipe.json\n\
         # Dependencies only: this layer stays cached while the manifests do not change.\n\
         RUN {CACHE_MOUNTS}forge docker cook --release{llvm}{locked}{target_flag} --bin {bin} --recipe-path recipe.json\n\
         COPY . .\n\
         RUN {CACHE_MOUNTS}forge build --release{llvm}{locked}{target_flag} --bin {bin} \\\n && mkdir -p /out && cp {out_dir}/{bin} /out/{bin}\n\n\
         # ---- runtime -----------------------------------------------------------------\n\
         FROM {runtime} AS runtime\n{prep}\
         COPY --from=builder /out/{bin} /usr/local/bin/{bin}\n\
         USER {user}\n{expose}ENTRYPOINT {entrypoint}\n",
        forge_toolchain()
    ))
}

pub const DOCKERIGNORE: &str = "# Generated by `forge docker init`: keeps the build context small.\n\
target\n**/target\n.git\n.github\n.idea\n.vscode\n.DS_Store\n*.log\n*.swp\nnode_modules\n.env\n.env.*\nDockerfile*\n.dockerignore\nrecipe.json\n";

fn choose_bin(recipe: &Recipe, asked: Option<&str>) -> Result<String, String> {
    let bins: Vec<&Target> = recipe.packages.iter().flat_map(|p| &p.targets).filter(|t| t.kind == TargetKind::Bin).collect();
    if let Some(name) = asked {
        return if bins.iter().any(|t| t.name == name) {
            Ok(name.to_string())
        } else {
            Err(format!("no binary named {name} (binaries: {})", names(&bins)))
        };
    }
    let mut unique: Vec<&str> = bins.iter().map(|t| t.name.as_str()).collect();
    unique.sort();
    unique.dedup();
    match unique.as_slice() {
        [] => return Err("the workspace has no binary to put in an image".into()),
        [one] => return Ok((*one).to_string()),
        _ => {}
    }
    if let Ok(doc) = Toml::parse(recipe.files.get("Cargo.toml").cloned().unwrap_or_default())
        && let Some(pkg) = table(doc.as_table(), "package")
    {
        for key in ["default-run", "name"] {
            if let Some(v) = str_key(pkg, key).filter(|v| unique.contains(v)) {
                return Ok(v.to_string());
            }
        }
    }
    Err(format!("several binaries ({}): choose one with --bin", names(&bins)))
}

fn names(bins: &[&Target]) -> String {
    bins.iter().map(|t| t.name.as_str()).collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>().join(", ")
}

fn init_cmd(args: &[String]) -> Result<(), String> {
    let (mut output, mut target, mut base, mut bin, mut port, mut force) = (None, "musl".to_string(), "distroless".to_string(), None, None, false);
    let (mut manifest, mut llvm, mut i) = ("Cargo.toml".to_string(), false, 0);
    while i < args.len() {
        if let Some(v) = take_value(args, &mut i, "--output")? { output = Some(v); }
        else if let Some(v) = take_value(args, &mut i, "--target")? { target = v; }
        else if let Some(v) = take_value(args, &mut i, "--base")? { base = v; }
        else if let Some(v) = take_value(args, &mut i, "--bin")? { check_bin(&v)?; bin = Some(v); }
        else if let Some(v) = take_value(args, &mut i, "--port")? { port = Some(parse_port(&v)?); }
        else if let Some(v) = take_value(args, &mut i, "--manifest-path")? { manifest = v; }
        else if args[i] == "--force" || args[i] == "-f" { force = true; }
        else if args[i] == "--llvm" { llvm = true; }
        else { return Err(format!("unexpected argument {}\n{USAGE}", args[i])); }
        i += 1;
    }
    let manifest = PathBuf::from(manifest);
    let root = manifest.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new(".")).to_path_buf();
    let recipe = prepare(&manifest)?;
    let opts = InitOptions {
        bin: choose_bin(&recipe, bin.as_deref())?,
        target: TargetSpec::parse(&target)?,
        base: Base::parse(&base)?,
        port,
        locked: recipe.files.contains_key("Cargo.lock"),
        llvm,
    };
    let text = dockerfile(&opts)?;
    let output = output.map(PathBuf::from).unwrap_or_else(|| root.join("Dockerfile"));
    if output.exists() && !force {
        return Err(format!("{} exists (--force replaces it)", output.display()));
    }
    fs::write(&output, text).map_err(|e| format!("{}: {e}", output.display()))?;
    println!("wrote {} (binary {}, {} runtime, compiled with {})", output.display(), opts.bin, base, if opts.llvm { "LLVM" } else { "the Forge backend" });
    let ignore = root.join(".dockerignore");
    if !ignore.exists() || force {
        fs::write(&ignore, DOCKERIGNORE).map_err(|e| format!("{}: {e}", ignore.display()))?;
        println!("wrote {}", ignore.display());
    }
    println!("next: forge docker build");
    Ok(())
}

fn image_name(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| {
            let c = c.to_ascii_lowercase();
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') { c } else { '-' }
        })
        .collect();
    let s = s.trim_matches(|c: char| !c.is_ascii_alphanumeric());
    if s.is_empty() { "app".into() } else { s.into() }
}

fn docker_build_args(args: &[String], default_tag: impl FnOnce(&Path) -> String) -> Result<Vec<String>, String> {
    let (mut tags, mut file, mut platform, mut context, mut forge_src, mut passthrough) = (Vec::new(), None, None, None, None, Vec::new());
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--" {
            passthrough.extend(args[i + 1..].iter().cloned());
            break;
        }
        if let Some(v) = take_any_value(args, &mut i, &["--tag", "-t"])? { tags.push(v); }
        else if let Some(v) = take_any_value(args, &mut i, &["--file", "-f"])? { file = Some(v); }
        else if let Some(v) = take_value(args, &mut i, "--platform")? { platform = Some(v); }
        else if let Some(v) = take_value(args, &mut i, "--forge-src")? { forge_src = Some(v); }
        else if !a.starts_with('-') && context.is_none() { context = Some(a.to_string()); }
        else { return Err(format!("unexpected argument {a} (docker's own options go after `--`)\n{USAGE}")); }
        i += 1;
    }
    let context = context.unwrap_or_else(|| ".".into());
    let file = file.unwrap_or_else(|| Path::new(&context).join("Dockerfile").to_string_lossy().into_owned());
    if !Path::new(&file).is_file() {
        return Err(format!("{file} not found: run `forge docker init` first"));
    }
    if tags.is_empty() {
        tags.push(default_tag(Path::new(&context)));
    }
    let mut out = vec!["build".to_string(), "--file".into(), file];
    for tag in tags {
        out.extend(["--tag".into(), tag]);
    }
    if let Some(p) = platform { out.extend(["--platform".into(), p]); }
    if let Some(src) = forge_src { out.extend(["--build-context".into(), format!("forge-src={src}")]); }
    out.extend(passthrough);
    out.push(context);
    Ok(out)
}

fn default_tag(context: &Path) -> String {
    let name = read_toml(&context.join("Cargo.toml"))
        .ok()
        .and_then(|(_, doc)| table(doc.as_table(), "package").and_then(|p| str_key(p, "name")).map(str::to_string))
        .or_else(|| context.canonicalize().ok()?.file_name()?.to_str().map(str::to_string));
    format!("{}:latest", image_name(name.as_deref().unwrap_or("app")))
}

fn build_cmd(args: &[String]) -> i32 {
    let docker_args = match docker_build_args(args, default_tag) {
        Ok(a) => a,
        Err(e) => { eprintln!("forge docker: {e}"); return 2; }
    };
    let docker = std::env::var_os("FORGE_DOCKER").unwrap_or_else(|| "docker".into());
    eprintln!("forge docker: DOCKER_BUILDKIT=1 {} {}", docker.to_string_lossy(), docker_args.join(" "));
    match Command::new(&docker).args(&docker_args).env("DOCKER_BUILDKIT", "1").status() {
        Ok(s) => s.code().unwrap_or(1),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            eprintln!("forge docker: `{}` not found: install Docker (https://docs.docker.com/get-docker/) or set FORGE_DOCKER to its path", docker.to_string_lossy());
            127
        }
        Err(e) => { eprintln!("forge docker: could not run {}: {e}", docker.to_string_lossy()); 1 }
    }
}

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
        fn write(&self, files: &[(&str, &str)]) { self.write_in("", files); }
        fn write_in(&self, prefix: &str, files: &[(&str, &str)]) {
            let base = if prefix.is_empty() { self.0.clone() } else { self.0.join(prefix) };
            for (rel, text) in files {
                let p = base.join(rel);
                fs::create_dir_all(p.parent().unwrap()).unwrap();
                fs::write(p, text).unwrap();
            }
        }
    }
    impl Drop for Dir {
        fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
    }

    const WORKSPACE: &[(&str, &str)] = &[
        ("Cargo.toml", "[workspace]\nmembers = [\"crates/*\", \"app\"]\nexclude = [\"crates/ignored\"]\nresolver = \"2\"\n[workspace.dependencies]\nshared = { path = \"vendor/shared\" }\n"),
        ("Cargo.lock", "# lock\nversion = 4\n"), (".cargo/config.toml", "[build]\nrustflags = []\n"), ("rust-toolchain.toml", "[toolchain]\nchannel = \"stable\"\n"),
        ("crates/core/Cargo.toml", "[package]\nname = \"my-core\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nshared.workspace = true\n"),
        ("crates/core/build.rs", "fn main() { println!(\"real\"); }\n"), ("crates/core/src/lib.rs", "pub fn real() {}\n"),
        ("crates/core/src/bin/tool.rs", "fn main() {}\n"), ("crates/core/benches/speed.rs", "fn main() {}\n"), ("crates/core/tests/it/main.rs", "#[test] fn t() {}\n"),
        ("crates/derive/Cargo.toml", "[package]\nname = \"derive\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[lib]\nproc-macro = true\n"), ("crates/derive/src/lib.rs", "// real\n"),
        ("crates/ignored/Cargo.toml", "[package]\nname = \"ignored\"\nversion = \"0.1.0\"\n"), ("crates/ignored/src/lib.rs", ""), ("crates/notacrate/README.md", "no manifest\n"),
        ("app/Cargo.toml", "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\nbuild = \"gen.rs\"\n[dependencies]\nmy-core = { path = \"../crates/core\" }\nderive = { path = \"../crates/derive\" }\nhelper = { path = \"../helper\" }\n[[bin]]\nname = \"server\"\npath = \"src/server.rs\"\n[[example]]\nname = \"demo\"\n"),
        ("app/gen.rs", "fn main() {}\n"), ("app/src/main.rs", "fn main() { println!(\"app\"); }\n"), ("app/src/server.rs", "fn main() {}\n"),
        ("app/examples/demo.rs", "fn main() {}\n"), ("app/examples/other.rs", "fn main() {}\n"),
        ("helper/Cargo.toml", "[package]\nname = \"helper\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"), ("helper/src/lib.rs", "pub fn h() {}\n"),
        ("vendor/shared/Cargo.toml", "[package]\nname = \"shared\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"), ("vendor/shared/src/lib.rs", ""),
    ];

    fn targets(r: &Recipe, pkg: &str) -> Vec<(TargetKind, String, String)> {
        r.packages.iter().find(|p| p.name == pkg).unwrap_or_else(|| panic!("{pkg}: {r:?}")).targets.iter().map(|t| (t.kind, t.name.clone(), t.path.clone())).collect()
    }
    fn t(k: TargetKind, n: &str, p: &str) -> (TargetKind, String, String) { (k, n.to_string(), p.to_string()) }
    fn opts(target: &str, base: Base) -> InitOptions { InitOptions { bin: "srv".into(), target: TargetSpec::parse(target).unwrap(), base, port: Some(8080), locked: true, llvm: false } }
    fn instructions(df: &str) -> Vec<String> {
        let (mut out, mut cont) = (Vec::<String>::new(), false);
        for line in df.lines().filter(|l| !l.trim_start().starts_with('#') && !l.trim().is_empty()) {
            let text = line.trim().trim_end_matches('\\').trim_end();
            match out.last_mut() { Some(last) if cont => *last = format!("{last} {text}"), _ => out.push(text.to_string()) }
            cont = line.trim_end().ends_with('\\');
        }
        out
    }
    fn assert_cargo_metadata(dir: &Path, expected_name: Option<&str>) {
        let cargo = std::env::var_os("CARGO").unwrap_or_else(|| env!("CARGO").into());
        let mut args = vec!["metadata", "--offline", "--format-version", "1", "--manifest-path"];
        if expected_name.is_some() { args.insert(1, "--no-deps"); }
        let meta = Command::new(cargo).args(args).arg(dir.join("Cargo.toml")).output().unwrap();
        let out = String::from_utf8_lossy(&meta.stdout);
        assert!(meta.status.success(), "cargo metadata failed:\n{out}{}", String::from_utf8_lossy(&meta.stderr));
        if let Some(name) = expected_name { assert!(out.contains(&format!("\"name\":\"{name}\"")), "{out}"); }
    }

    #[test]
    fn subcommand_help_and_errors() {
        let run = |s: &str| cmd_with_toolchain(None, &s.split_whitespace().map(String::from).collect::<Vec<_>>());
        for sub in ["init", "build", "prepare", "cook"] {
            assert_eq!((run(&format!("{sub} --help")), run(&format!("{sub} -h"))), (0, 0), "{sub}");
        }
        assert_eq!((run("cook --release --help"), run("cook --bogus"), run("nope --help")), (0, 1, 2));
    }

    #[test]
    fn recipe_virtual_workspace_determinism_and_validation() {
        use TargetKind::*;
        let d = Dir::new("virtual");
        d.write(WORKSPACE);
        let r = prepare(&d.0.join("Cargo.toml")).unwrap();
        assert_eq!(r.packages.iter().map(|p| p.name.as_str()).collect::<Vec<_>>(), ["app", "my-core", "derive", "helper", "shared"]);
        assert_eq!(r.files.keys().map(String::as_str).collect::<Vec<_>>(), [".cargo/config.toml", "Cargo.lock", "Cargo.toml", "app/Cargo.toml", "crates/core/Cargo.toml", "crates/derive/Cargo.toml", "helper/Cargo.toml", "rust-toolchain.toml", "vendor/shared/Cargo.toml"]);
        assert_eq!(targets(&r, "my-core"), [t(BuildScript, "build-script-build", "crates/core/build.rs"), t(Lib, "my_core", "crates/core/src/lib.rs"), t(Bin, "tool", "crates/core/src/bin/tool.rs"), t(Test, "it", "crates/core/tests/it/main.rs"), t(Bench, "speed", "crates/core/benches/speed.rs")]);
        assert_eq!(targets(&r, "derive"), [t(ProcMacro, "derive", "crates/derive/src/lib.rs")]);
        assert_eq!(targets(&r, "app"), [t(BuildScript, "build-script-build", "app/gen.rs"), t(Bin, "app", "app/src/main.rs"), t(Bin, "server", "app/src/server.rs"), t(Example, "demo", "app/examples/demo.rs"), t(Example, "other", "app/examples/other.rs")]);
        let before = r.to_json();
        assert!(!before.contains("real") && Recipe::from_json(&before).unwrap() == r);
        d.write(&[("app/src/main.rs", "fn main() { println!(\"changed\"); }\n"), ("crates/core/src/lib.rs", "pub fn other() {}\n")]);
        assert_eq!(prepare(&d.0.join("Cargo.toml")).unwrap().to_json(), before);
        d.write(&[("helper/Cargo.toml", "[package]\nname = \"helper\"\nversion = \"0.2.0\"\nedition = \"2021\"\n")]);
        assert_ne!(prepare(&d.0.join("Cargo.toml")).unwrap().to_json(), before);
        assert!(Recipe::from_json(r#"{"files": {"../x": ""}, "forge_recipe": 1, "packages": []}"#).unwrap_err().contains("leaves the workspace"));
        assert!(Recipe::from_json(r#"{"files": {}, "forge_recipe": 1, "packages": [{"name": "a", "manifest": "/etc/Cargo.toml", "targets": []}]}"#).is_err());
        assert!(Recipe::from_json(r#"{"forge_recipe": 99}"#).unwrap_err().contains("version 99"));
    }

    #[test]
    fn recipe_declared_and_edition_auto_discovery() {
        use TargetKind::*;
        let d = Dir::new("single");
        d.write(&[("Cargo.toml", "[package]\nname = \"solo\"\nversion = \"0.1.0\"\nautobins = false\nbuild = false\n[lib]\nname = \"solo_lib\"\npath = \"lib/mod.rs\"\n[[bin]]\nname = \"a\"\n[[bin]]\nname = \"b\"\npath = \"tools/b.rs\"\n"), ("build.rs", ""), ("src/main.rs", ""), ("src/bin/a/main.rs", ""), ("src/bin/ignored.rs", "")]);
        assert_eq!(targets(&prepare(&d.0.join("Cargo.toml")).unwrap(), "solo"), [t(Lib, "solo_lib", "lib/mod.rs"), t(Bin, "a", "src/bin/a/main.rs"), t(Bin, "b", "tools/b.rs")]);

        let d = Dir::new("auto-targets");
        d.write(&[("src/main.rs", ""), ("src/bin/extra.rs", ""), ("src/declared.rs", ""), ("tests/extra.rs", ""), ("tests/declared.rs", "")]);
        for (pkg, manifest, expected) in [
            ("old", "[package]\nname = \"old\"\nversion = \"0.1.0\"\n[[bin]]\nname = \"declared-bin\"\npath = \"src/declared.rs\"\n[[test]]\nname = \"declared-test\"\npath = \"tests/declared.rs\"\n", vec![t(Bin, "declared-bin", "src/declared.rs"), t(Test, "declared-test", "tests/declared.rs")]),
            ("new", "[package]\nname = \"new\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[[bin]]\nname = \"declared-bin\"\npath = \"src/declared.rs\"\n[[test]]\nname = \"declared-test\"\npath = \"tests/declared.rs\"\n", vec![t(Bin, "declared-bin", "src/declared.rs"), t(Bin, "extra", "src/bin/extra.rs"), t(Bin, "new", "src/main.rs"), t(Test, "declared-test", "tests/declared.rs"), t(Test, "extra", "tests/extra.rs")]),
            ("forced", "[package]\nname = \"forced\"\nversion = \"0.1.0\"\nautobins = true\n[[bin]]\nname = \"declared-bin\"\npath = \"src/declared.rs\"\n", vec![t(Bin, "declared-bin", "src/declared.rs"), t(Bin, "extra", "src/bin/extra.rs"), t(Bin, "forced", "src/main.rs"), t(Test, "declared", "tests/declared.rs"), t(Test, "extra", "tests/extra.rs")]),
            ("inline", "bin = [{ name = \"declared\", path = \"src/declared.rs\" }]\n[package]\nname = \"inline\"\nversion = \"0.1.0\"\n", vec![t(Bin, "declared", "src/declared.rs"), t(Test, "declared", "tests/declared.rs"), t(Test, "extra", "tests/extra.rs")]),
            ("empty", "bin = []\n[package]\nname = \"empty\"\nversion = \"0.1.0\"\n", vec![t(Test, "declared", "tests/declared.rs"), t(Test, "extra", "tests/extra.rs")]),
            ("later", "bin = []\n[package]\nname = \"later\"\nversion = \"0.1.0\"\nedition = \"2018\"\n", vec![t(Bin, "extra", "src/bin/extra.rs"), t(Bin, "later", "src/main.rs"), t(Test, "declared", "tests/declared.rs"), t(Test, "extra", "tests/extra.rs")]),
        ] {
            d.write(&[("Cargo.toml", manifest)]);
            assert_eq!(targets(&prepare(&d.0.join("Cargo.toml")).unwrap(), pkg), expected, "{pkg}");
        }

        let ws = Dir::new("inherited-edition");
        ws.write(&[("Cargo.toml", "[workspace]\nmembers = [\"m\"]\n[workspace.package]\nedition = \"2015\"\n"), ("m/Cargo.toml", "[package]\nname = \"m\"\nversion = \"0.1.0\"\nedition.workspace = true\n[[bin]]\nname = \"declared\"\npath = \"src/declared.rs\"\n"), ("m/src/main.rs", ""), ("m/src/declared.rs", ""), ("m/src/bin/extra.rs", "")]);
        assert_eq!(targets(&prepare(&ws.0.join("Cargo.toml")).unwrap(), "m"), [t(Bin, "declared", "m/src/declared.rs")]);
        ws.write(&[("Cargo.toml", "[workspace]\nmembers = [\"m\"]\n[workspace.package]\nedition = \"2021\"\n")]);
        assert_eq!(targets(&prepare(&ws.0.join("Cargo.toml")).unwrap(), "m"), [t(Bin, "declared", "m/src/declared.rs"), t(Bin, "extra", "m/src/bin/extra.rs"), t(Bin, "m", "m/src/main.rs")]);
    }

    #[test]
    fn skeleton_materializes_stubs_and_keeps_existing_files() {
        let (src, out) = (Dir::new("skel-src"), Dir::new("skel-out"));
        src.write(WORKSPACE);
        let recipe = prepare(&src.0.join("Cargo.toml")).unwrap();
        out.write(&[("helper/src/lib.rs", "pub fn mine() {}\n")]);
        let sk = materialize(&recipe, &out.0).unwrap();
        assert!(recipe.files.iter().all(|(rel, text)| fs::read_to_string(out.0.join(rel)).unwrap() == *text));
        assert_eq!((fs::read_to_string(out.0.join("app/src/main.rs")).unwrap().as_str(), fs::read_to_string(out.0.join("crates/derive/src/lib.rs")).unwrap().as_str(), fs::read_to_string(out.0.join("crates/core/build.rs")).unwrap().as_str()), ("fn main() {}\n", "", "fn main() {}\n"));
        assert!(fs::read_to_string(out.0.join("crates/core/benches/speed.rs")).unwrap().contains("fn main"));
        assert_eq!(fs::read_to_string(out.0.join("helper/src/lib.rs")).unwrap(), "pub fn mine() {}\n");
        assert!(!sk.stubs.contains(&out.0.join("helper/src/lib.rs")));
        sk.remove_stubs();
        assert!(!out.0.join("app/src").exists() && !out.0.join("crates/core/tests").exists() && out.0.join("app/Cargo.toml").is_file() && out.0.join("helper/src/lib.rs").is_file());
    }

    #[test]
    fn forgetting_workspace_keeps_deps_and_same_name_registry_crate() {
        let tgt = |kind, name: &str, path: &str| Target { kind, name: name.into(), path: path.into() };
        let pkg = |name: &str, manifest: &str, targets| Recipe { files: BTreeMap::new(), packages: vec![Package { name: name.into(), manifest: manifest.into(), targets }] };

        let d = Dir::new("forget");
        let recipe = pkg("my-app", "Cargo.toml", vec![tgt(TargetKind::Lib, "my_app", "src/lib.rs"), tgt(TargetKind::Bin, "my-app", "src/main.rs"), tgt(TargetKind::Test, "serde", "tests/serde.rs")]);
        let kept = [".fingerprint/serde-0123456789abcdef/lib-serde", ".fingerprint/my-app-extra-0123456789abcdef/x", "deps/libserde-0123456789abcdef.rlib", "deps/libmy_app_extra-0123456789abcdef.rlib", "build/serde-0123456789abcdef/output", "build/serde/0123456789abcdef/out/libserde-0123456789abcdef.rlib", "build/my-app-extra/0123456789abcdef/out/x"];
        let removed = [".fingerprint/my-app-0123456789abcdef/bin-my-app", "build/my-app-fedcba9876543210/output", "deps/libmy_app-0123456789abcdef.rlib", "deps/libmy_app-0123456789abcdef.rmeta", "deps/my_app-0123456789abcdef", "deps/my_app-0123456789abcdef.d", "my-app", "my-app.d", "libmy_app.rlib", "build/my-app/0123456789abcdef/out/libmy_app-0123456789abcdef.rlib"];
        d.write_in("target/release", &kept.iter().chain(&removed).map(|f| (*f, "")).collect::<Vec<_>>());
        let p = d.0.join("target/release");
        assert_eq!(forget_workspace(&p, &recipe, &d.0), removed.len());
        assert!(kept.iter().all(|f| p.join(f).exists()) && removed.iter().all(|f| !p.join(f).exists()));

        let d = Dir::new("forget-same-name");
        let recipe = pkg("memchr", "vendor/memchr/Cargo.toml", vec![tgt(TargetKind::BuildScript, "build-script-build", "vendor/memchr/build.rs"), tgt(TargetKind::Lib, "memchr", "vendor/memchr/src/lib.rs")]);
        let (reg, ours, unk) = ("1111111111111111", "2222222222222222", "3333333333333333");
        let fp = |h: &str| format!(r#"{{"local":[{{"CheckDepInfo":{{"dep_info":"release/.fingerprint/memchr-{h}/dep-lib-memchr","checksum":false}}}}]}}"#);
        let (reg_j, ours_j, reg_d) = (fp(reg), fp(ours), format!("/x/deps/memchr-{reg}.d: /cargo/registry/src/memchr-2.7.4/src/lib.rs\n\n/cargo/registry/src/memchr-2.7.4/src/lib.rs:\n"));
        d.write_in("target/release", &[
            (&format!(".fingerprint/memchr-{reg}/lib-memchr.json"), &reg_j), (&format!(".fingerprint/memchr-{reg}/dep-lib-memchr"), "\u{1}\0\0\0\u{ff}\u{1}\0\0\0\0\0\0\0\0"),
            (&format!("deps/libmemchr-{reg}.rlib"), ""), (&format!("deps/memchr-{reg}.d"), &reg_d),
            ("build/memchr/4444444444444444/fingerprint/run-build-script-build-script-build.json", r#"{"local":[{"Precalculated":"2.7.4"}]}"#), ("build/memchr/4444444444444444/out/x", ""),
            (&format!(".fingerprint/memchr-{ours}/lib-memchr.json"), &ours_j), (&format!(".fingerprint/memchr-{ours}/dep-lib-memchr"), "\u{1}\0\0\0\u{ff}\u{1}\u{1}\0\0\0\0\u{a}\0\0\0src/lib.rs\0\0\0\0\0"),
            (&format!("deps/libmemchr-{ours}.rlib"), ""), ("build/memchr/5555555555555555/fingerprint/run-build-script-build-script-build.json", r#"{"local":[{"Precalculated":"1796369102.205760435s (build.rs)"}]}"#),
            (&format!("deps/libmemchr-{unk}.rlib"), ""),
        ]);
        let p = d.0.join("target/release");
        assert_eq!(forget_workspace(&p, &recipe, &d.0), 4);
        assert!([format!(".fingerprint/memchr-{reg}/lib-memchr.json"), format!("deps/libmemchr-{reg}.rlib"), "build/memchr/4444444444444444/out/x".into()].iter().all(|k| p.join(k).exists()));
        assert!([format!(".fingerprint/memchr-{ours}"), format!("deps/libmemchr-{ours}.rlib"), "build/memchr/5555555555555555".into(), format!("deps/libmemchr-{unk}.rlib")].iter().all(|r| !p.join(r).exists()));
    }

    #[test]
    fn cook_args_build_dir_and_cooked_check() {
        let s = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let c = parse_cook(&s(&["--release", "--target=x86_64-unknown-linux-musl", "--bin", "app", "-p", "core", "--features", "a,b", "--locked", "--llvm", "--recipe-path", "r.json"])).unwrap();
        assert_eq!((c.recipe_path.as_str(), c.profile_dir().as_str()), ("r.json", "release"));
        assert_eq!(c.targets, ["x86_64-unknown-linux-musl"]);
        assert_eq!(c.build, s(&["--release", "--target", "x86_64-unknown-linux-musl", "--bin", "app", "-p", "core", "--features", "a,b", "--locked", "--llvm"]));
        assert_eq!((parse_cook(&s(&["--profile", "dev"])).unwrap().profile_dir(), parse_cook(&s(&["--profile=dist"])).unwrap().profile_dir()), ("debug".into(), "dist".into()));
        assert!(parse_cook(&s(&["--bogus"])).is_err() && parse_cook(&s(&["--bin"])).is_err());

        let d = Dir::new("cooked");
        let recipe = Recipe { packages: vec![Package { name: "app".into(), manifest: "Cargo.toml".into(), targets: Vec::new() }], ..Default::default() };
        let lock = "version = 4\n[[package]]\nname = \"app\"\nversion = \"0.1.0\"\n[[package]]\nname = \"tinydep\"\nversion = \"0.1.0\"\n";
        let release = d.0.join("target/release");
        fs::create_dir_all(&release).unwrap();
        let cook = |lock: &str| check_cooked(&recipe, lock, forget_stubs(std::slice::from_ref(&release), &recipe, &d.0).0, &release);
        d.write_in("target/release", &[(".cargo-lock", "")]);
        let err = cook(lock).unwrap_err();
        assert!(err.contains("1 dependencies") && err.contains("FORGE_CARGO") && cook("version = 4\n[[package]]\nname = \"app\"\nversion = \"0.1.0\"\n").is_ok());
        d.write_in("target/release", &[(".fingerprint/app-0123456789abcdef/bin-app.json", "{}")]);
        assert!(cook(lock).is_ok() && !release.join(".fingerprint/app-0123456789abcdef").exists());
        d.write_in("target/release", &[("build/tinydep/0123456789abcdef/fingerprint/run.json", "{}")]);
        assert!(cook(lock).is_ok());
        fs::remove_dir_all(release.join("build")).unwrap();
        d.write_in("target/release", &[(".fingerprint/tinydep-0123456789abcdef/lib-tinydep.json", "{}")]);
        assert!(cook(lock).is_ok());

        if std::env::var_os("CARGO_BUILD_BUILD_DIR").is_none() {
            let (d, c) = (Dir::new("build-dir"), CookArgs { target_dir: Some("out".into()), ..Default::default() });
            assert_eq!(c.build_dir(&d.0), Some(d.0.join("out")));
            for (cfg, exp) in [("{workspace-root}/inter", Some(d.0.join("inter"))), ("inter", Some(d.0.join("inter"))), ("/b/{workspace-path-hash}", None)] {
                d.write(&[(".cargo/config.toml", &format!("[build]\nbuild-dir = \"{cfg}\"\n"))]);
                assert_eq!(c.build_dir(&d.0), exp, "{cfg}");
            }
        }
    }

    #[test]
    fn dockerfiles_for_every_base_target_and_backend() {
        for (llvm, base) in [false, true].into_iter().flat_map(|l| [Base::Scratch, Base::Distroless, Base::Alpine, Base::Debian].map(|b| (l, b))) {
            for target in ["musl", "gnu", "aarch64-unknown-linux-musl", "x86_64-unknown-linux-gnu"] {
                let static_bin = target.contains("musl");
                let df = dockerfile(&InitOptions { llvm, ..opts(target, base) });
                if !static_bin && matches!(base, Base::Scratch | Base::Alpine) { assert!(df.is_err(), "{base:?} {target}"); continue; }
                let (df, flag) = (df.unwrap(), if llvm { " --llvm" } else { "" });
                assert!(df.starts_with("# syntax=docker/dockerfile:1\n"));
                for needle in ["FROM scratch AS forge-src", "ARG FORGE_SRC=https://github.com/0xtlt/forge.git#main", "--mount=type=bind,from=forge-src,target=/opt/forge-src", "AS planner", "AS builder", "AS runtime", "forge docker prepare --recipe-path recipe.json", "COPY --from=planner /app/recipe.json recipe.json", &format!("forge docker cook --release{flag} --locked"), &format!("forge build --release{flag} --locked"), "ENV PATH=/root/.forge/bin:$PATH", "--bin srv", "COPY --from=builder /out/srv /usr/local/bin/srv", "EXPOSE 8080", "ENTRYPOINT [\"/usr/local/bin/srv\"]", "USER "] {
                    assert!(df.contains(needle), "{base:?} {target} llvm={llvm}: {needle}");
                }
                let builder_pos = df.find("AS builder").unwrap();
                assert!(df.find("forge docker cook").unwrap() < df[builder_pos..].find("COPY . .").unwrap() + builder_pos);
                let runs = instructions(&df);
                for cmd in ["forge docker cook", "forge build"] {
                    let run = runs.iter().find(|r| r.contains(cmd)).unwrap();
                    assert!(["forge-store", "cargo-registry", "cargo-git"].iter().all(|id| run.contains(&format!("--mount=type=cache,id={id},"))));
                }
                let expected = match (base, static_bin) { (Base::Scratch, _) => "FROM scratch", (Base::Distroless, true) => "FROM gcr.io/distroless/static-debian12:nonroot", (Base::Distroless, false) => "FROM gcr.io/distroless/cc-debian12:nonroot", (Base::Alpine, _) => "FROM alpine:", (Base::Debian, _) => "FROM debian:bookworm-slim" };
                assert!(df.lines().find(|l| l.ends_with("AS runtime")).unwrap().starts_with(expected));
                let add = if llvm { "RUN rustup target add " } else { "RUN rustup target add --toolchain \"$FORGE_TOOLCHAIN\" " };
                match target {
                    "musl" => assert!(df.contains("--target \"$(uname -m)-unknown-linux-musl\"") && df.contains(&format!("{add}\"$(uname -m)-unknown-linux-musl\"\n"))),
                    "gnu" => assert!(!df.contains("--target ") && !df.contains("rustup target add") && df.contains("cp target/release/srv /out/srv")),
                    t => assert!(df.contains(&format!("--target {t}")) && df.contains(&format!("{add}{t}\n")) && df.contains(&format!("cp target/{t}/release/srv"))),
                }
            }
        }
        let df = dockerfile(&opts("musl", Base::Distroless)).unwrap();
        let runs = instructions(&df);
        assert!(runs.iter().all(|r| !r.contains("--llvm") && !r.contains("x86_64") && !r.contains("--platform") && !r.starts_with("COPY --from=forge-build")) && df.lines().filter(|l| l.contains("aarch64")).all(|l| l.starts_with('#')));
        let pos = |n: &str| runs.iter().position(|r| r.contains(n)).unwrap_or_else(|| panic!("{n}\n{df}"));
        let (tc, stage, comp, build, setup, forge) = (pos("FROM ${RUST_IMAGE} AS forge-toolchain"), pos("FROM forge-toolchain AS forge-build"), pos("rustup component add --toolchain \"$FORGE_TOOLCHAIN\" rustc-dev llvm-tools"), pos("cargo +\"$FORGE_TOOLCHAIN\" build --release --locked"), pos("/opt/forge/forge setup --backend /opt/forge/librustc_codegen_forge.so"), runs.iter().position(|r| r == "FROM forge-toolchain AS forge").unwrap());
        assert!(tc < stage && stage < comp && comp < build && build < forge && forge < setup && pos("ENV PATH=/root/.forge/bin:$PATH") < setup && runs.iter().filter(|r| r.contains("rustup toolchain install")).count() == 1 && runs[build].contains("-p forge-tool -p rustc_codegen_forge") && runs[setup].ends_with("&& forge doctor"));
        let target = pos("RUN rustup target add --toolchain \"$FORGE_TOOLCHAIN\"");
        assert!(pos("FROM forge AS builder") < target && runs[target - 1] == "ARG FORGE_TOOLCHAIN" && target < pos("forge docker cook"));
        let llvm_df = dockerfile(&InitOptions { llvm: true, ..opts("musl", Base::Distroless) }).unwrap();
        let llvm_runs = instructions(&llvm_df);
        assert!(["rustc_codegen_forge", "forge setup", "forge doctor", "rustc-dev", "forge-toolchain"].into_iter().all(|a| llvm_runs.iter().all(|r| !r.contains(a))) && llvm_df.contains("--target-dir /opt/forge-target -p forge-tool \\\n") && llvm_df.contains("COPY --from=forge-build /root/.forge/bin/forge /root/.forge/bin/forge") && llvm_runs.iter().filter(|r| r.contains(" --llvm ")).count() == 2);
        for llvm in [false, true] {
            let (df, flag) = (dockerfile(&InitOptions { port: None, locked: false, llvm, ..opts("musl", Base::Scratch) }).unwrap(), if llvm { " --llvm" } else { "" });
            assert!(!df.contains("EXPOSE") && !df.contains("--locked --target") && df.contains(&format!("cook --release{flag} --target")) && df.contains(&format!("forge build --release{flag} --target")));
        }
    }

    #[test]
    fn member_globs_exclude_ws_deps_patches_and_nested_workspaces() {
        let pkg = |n: &str| format!("[package]\nname = \"{n}\"\nversion = \"0.1.0\"\n");
        let names = |d: &Dir| prepare(&d.0.join("Cargo.toml")).unwrap().packages.into_iter().map(|p| p.name).collect::<Vec<_>>();

        let d = Dir::new("globs");
        d.write(&[("Cargo.toml", "[workspace]\nmembers = [\"crates/**\", \"tools/tool[0-5]\"]\nexclude = [\"crates/legacy/*\", \"crates/b\"]\n"), ("crates/a/Cargo.toml", &pkg("a")), ("crates/nested/deep/c/Cargo.toml", &pkg("c")), ("crates/b/Cargo.toml", &pkg("b")), ("crates/legacy/x/Cargo.toml", &pkg("x")), ("tools/tool1/Cargo.toml", &pkg("tool1")), ("tools/tool9/Cargo.toml", &pkg("tool9"))]);
        assert_eq!(names(&d).iter().map(String::as_str).collect::<BTreeSet<_>>(), BTreeSet::from(["a", "c", "x", "tool1"]));
        assert!(wildcard(b"[!a-c]x?", b"dxy") && !wildcard(b"[!a-c]x?", b"bxy") && wildcard(b"[ab]*", b"b1"));

        let d = Dir::new("exclude-literal");
        d.write(&[("Cargo.toml", "[workspace]\nmembers = [\"crates/*\", \"crates/a\"]\nexclude = [\"crates/a\", \"crates/b*\"]\n"), ("crates/a/Cargo.toml", &pkg("a")), ("crates/b/Cargo.toml", &pkg("b")), ("crates/bb/Cargo.toml", &pkg("bb"))]);
        assert_eq!(names(&d), ["a", "b", "bb"]);
        d.write(&[("Cargo.toml", "[workspace]\nmembers = [\"crates/*\"]\nexclude = [\"crates/a\", \"crates/b*\"]\n")]);
        assert_eq!(names(&d), ["b", "bb"]);

        let d = Dir::new("ws-deps");
        d.write(&[("Cargo.toml", "[workspace]\nmembers = [\"app\"]\nresolver = \"2\"\n[workspace.dependencies]\nhelper = { path = \"helper\" }\n"), ("app/Cargo.toml", &pkg("app")), ("app/src/main.rs", "fn main() {}\n"), ("helper/Cargo.toml", &pkg("helper")), ("helper/src/bin/helperbin.rs", "fn main() {}\n")]);
        let r = prepare(&d.0.join("Cargo.toml")).unwrap();
        assert_eq!((r.packages.len(), r.files.contains_key("helper/Cargo.toml"), choose_bin(&r, None).unwrap().as_str()), (1, false, "app"));
        d.write(&[("app/Cargo.toml", "[package]\nname = \"app\"\nversion = \"0.1.0\"\n[dev_dependencies]\nhelper = { workspace = true }\n")]);
        assert_eq!(names(&d).iter().map(String::as_str).collect::<BTreeSet<_>>(), BTreeSet::from(["app", "helper"]));

        let (d, out) = (Dir::new("patch"), Dir::new("patch-out"));
        d.write(&[("Cargo.toml", "[package]\nname = \"app\"\nversion = \"0.1.0\"\n[dependencies]\nserde = \"1\"\n[patch.crates-io]\nserde = { path = \"patches/serde\" }\n"), ("src/main.rs", "fn main() {}\n"), ("patches/serde/Cargo.toml", "[package]\nname = \"serde\"\nversion = \"1.0.999\"\n[dependencies]\nhelper = { path = \"../helper\" }\n"), ("patches/serde/src/lib.rs", "pub trait Serialize {}\n"), ("patches/serde/target/junk", "x"), ("patches/helper/Cargo.toml", &pkg("helper")), ("patches/helper/src/lib.rs", "pub fn help() {}\n")]);
        let r = prepare(&d.0.join("Cargo.toml")).unwrap();
        assert_eq!(r.packages.iter().map(|p| p.name.as_str()).collect::<Vec<_>>(), ["app"]);
        assert_eq!((r.files["patches/serde/src/lib.rs"].as_str(), r.files["patches/helper/src/lib.rs"].as_str(), r.files.contains_key("patches/serde/target/junk")), ("pub trait Serialize {}\n", "pub fn help() {}\n", false));
        materialize(&r, &out.0).unwrap().remove_stubs();
        assert_eq!(fs::read_to_string(out.0.join("patches/serde/src/lib.rs")).unwrap(), "pub trait Serialize {}\n");

        let (d, out) = (Dir::new("nested-ws"), Dir::new("nested-ws-out"));
        d.write(&[("Cargo.toml", "[package]\nname = \"app\"\nversion = \"0.1.0\"\n[dependencies]\nfoo = { path = \"vendor/foo\" }\n"), ("src/main.rs", "fn main() {}\n"), ("vendor/foo/Cargo.toml", "[package]\nname = \"foo\"\nversion = \"0.1.0\"\n[workspace]\n[workspace.dependencies]\nbar = { path = \"bar\" }\nunused = { path = \"unused\" }\n[dependencies]\nbar.workspace = true\n"), ("vendor/foo/src/lib.rs", ""), ("vendor/foo/bar/Cargo.toml", &pkg("bar")), ("vendor/foo/bar/src/lib.rs", ""), ("vendor/foo/unused/Cargo.toml", &pkg("unused")), ("vendor/foo/unused/src/lib.rs", "")]);
        let r = prepare(&d.0.join("Cargo.toml")).unwrap();
        let pkg_names: Vec<&str> = r.packages.iter().map(|p| p.name.as_str()).collect();
        assert!(pkg_names.contains(&"bar") && !pkg_names.contains(&"unused"));
        materialize(&r, &out.0).unwrap();
        assert_cargo_metadata(&out.0, None);
    }

    #[test]
    fn dockerfile_validation_binary_choice_and_build_args() {
        for bad in ["a b", "a;rm -rf /", "$(id)", "../x", "a/b", "-x", "a\"b", "", "a\nRUN x"] {
            assert!(dockerfile(&InitOptions { bin: bad.into(), ..opts("musl", Base::Distroless) }).is_err() && check_bin(bad).is_err(), "{bad:?}");
        }
        for bad in ["x86_64 linux", "$(uname)", "a;b", "a/b", "../x", "-x", "", "x\"y", "a`b`"] {
            assert!(TargetSpec::parse(bad).is_err() && dockerfile(&InitOptions { target: TargetSpec::Triple(bad.into()), ..opts("gnu", Base::Debian) }).is_err(), "{bad:?}");
        }
        assert!(TargetSpec::parse("thumbv7em-none-eabihf").is_ok() && check_bin("my-app_2").is_ok() && parse_port("0").is_err() && parse_port("70000").is_err() && parse_port("8080") == Ok(8080) && dockerfile(&InitOptions { port: Some(0), ..opts("gnu", Base::Debian) }).is_err());

        let (d, root, bd) = (Dir::new("bins"), Dir::new("bins-root"), Dir::new("build-args"));
        d.write(WORKSPACE);
        let r = prepare(&d.0.join("Cargo.toml")).unwrap();
        assert!(choose_bin(&r, None).unwrap_err().contains("app, server, tool") && choose_bin(&r, Some("server")).unwrap() == "server" && choose_bin(&r, Some("nope")).is_err());
        root.write(&[("Cargo.toml", "[package]\nname = \"root\"\nversion = \"0.1.0\"\ndefault-run = \"b\"\n"), ("src/main.rs", ""), ("src/bin/b.rs", "")]);
        assert_eq!(choose_bin(&prepare(&root.0.join("Cargo.toml")).unwrap(), None).unwrap(), "b");

        bd.write(&[("Dockerfile", "FROM scratch\n")]);
        let (ctx, file) = (bd.0.to_str().unwrap().to_string(), bd.0.join("Dockerfile").display().to_string());
        let s = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(docker_build_args(&s(&["-t", "me/app:1", "--platform=linux/arm64", "--forge-src", "../forge", &ctx, "--", "--no-cache", "--build-arg", "X=1"]), |_| unreachable!()).unwrap(), s(&["build", "--file", &file, "--tag", "me/app:1", "--platform", "linux/arm64", "--build-context", "forge-src=../forge", "--no-cache", "--build-arg", "X=1", &ctx]));
        assert_eq!(docker_build_args(&s(&[&ctx]), |_| "x:latest".into()).unwrap()[4], "x:latest");
        assert_eq!(docker_build_args(&s(&["-t", "me/app:1", "--tag=me/app:2", &ctx]), |_| unreachable!()).unwrap(), s(&["build", "--file", &file, "--tag", "me/app:1", "--tag", "me/app:2", &ctx]));
        assert!(docker_build_args(&s(&["/nonexistent-forge-dir"]), |_| String::new()).unwrap_err().contains("forge docker init"));
        assert_eq!((image_name("My_Crate!").as_str(), image_name("--").as_str()), ("my_crate", "app"));
    }

    #[test]
    fn globs_match_reference_and_resist_backtracking() {
        fn class(pat: &[u8], c: u8) -> Option<(bool, &[u8])> {
            let (neg, mut i) = match pat.first() { Some(b'!' | b'^') => (true, 1), _ => (false, 0) };
            let (mut found, mut first) = (false, true);
            loop {
                let &lo = pat.get(i)?;
                if lo == b']' && !first { return Some((found != neg, &pat[i + 1..])); }
                first = false;
                if pat.get(i + 1) == Some(&b'-') && pat.get(i + 2).is_some_and(|&hi| hi != b']') { found |= lo <= c && c <= pat[i + 2]; i += 3; } else { found |= lo == c; i += 1; }
            }
        }
        fn reference(p: &[u8], n: &[u8]) -> bool {
            match (p.first(), n.first()) {
                (None, None) => true,
                (Some(b'*'), _) => reference(&p[1..], n) || (!n.is_empty() && reference(p, &n[1..])),
                (Some(b'?'), Some(_)) => reference(&p[1..], &n[1..]),
                (Some(b'['), Some(&c)) => match class(&p[1..], c) { Some((true, r)) => reference(r, &n[1..]), Some((false, _)) => false, None => c == b'[' && reference(&p[1..], &n[1..]) },
                (Some(a), Some(b)) if a == b => reference(&p[1..], &n[1..]),
                _ => false,
            }
        }
        let mut rng = crate::fuzz::Rng::new(0x610b);
        let word = |rng: &mut crate::fuzz::Rng, n: usize, from: &[u8]| -> String { (0..rng.below(n)).map(|_| from[rng.below(from.len())] as char).collect() };
        for _ in 0..20_000 * crate::fuzz::scale() {
            let (p, n) = (word(&mut rng, 9, b"ab*?[]!^-/"), word(&mut rng, 7, b"ab[]-"));
            assert_eq!(wildcard(p.as_bytes(), n.as_bytes()), reference(p.as_bytes(), n.as_bytes()), "{p:?} {n:?}");
        }
        assert!(!wildcard(("*a".repeat(5_000) + "b").as_bytes(), "a".repeat(10_000).as_bytes()) && wildcard(&b"*".repeat(1 << 20), b"x"));
    }

    #[cfg(unix)]
    #[test]
    fn symlink_security_and_member_traversal() {
        use std::os::unix::fs::symlink;
        let (src, outside) = (Dir::new("link-src"), Dir::new("link-outside"));
        src.write(WORKSPACE);
        let recipe = prepare(&src.0.join("Cargo.toml")).unwrap();
        let (out1, out2, out3) = (Dir::new("link-parent"), Dir::new("link-dangling"), Dir::new("link-deep"));
        symlink(&outside.0, out1.0.join("app")).unwrap();
        assert!(materialize(&recipe, &out1.0).unwrap_err().contains("symbolic link") && fs::read_dir(&outside.0).unwrap().next().is_none());
        symlink(outside.0.join("evil"), out2.0.join("Cargo.lock")).unwrap();
        assert!(materialize(&recipe, &out2.0).unwrap_err().contains("dangling") && !outside.0.join("evil").exists());
        fs::create_dir_all(out3.0.join("crates/core")).unwrap();
        symlink(&outside.0, out3.0.join("crates/core/src")).unwrap();
        assert!(materialize(&recipe, &out3.0).is_err() && fs::read_dir(&outside.0).unwrap().next().is_none());

        for (tag, pat, lsrc, ldst, key) in [("literal", "crates/x", "shared/x", "crates/x", "crates/x/Cargo.toml"), ("glob", "crates/*", "shared/x", "crates/x", "crates/x/Cargo.toml"), ("globstar", "crates/**/x", "shared", "crates/link", "crates/link/x/Cargo.toml")] {
            let (d, out) = (Dir::new(&format!("sym-{tag}")), Dir::new(&format!("sym-out-{tag}")));
            d.write(&[("Cargo.toml", &format!("[workspace]\nmembers = [\"{pat}\"]\n")), ("shared/x/Cargo.toml", "[package]\nname = \"x\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"), ("shared/x/src/lib.rs", "")]);
            fs::create_dir_all(d.0.join("crates")).unwrap();
            symlink(d.0.join(lsrc), d.0.join(ldst)).unwrap();
            let r = prepare(&d.0.join("Cargo.toml")).unwrap();
            assert_eq!(r.packages.iter().map(|p| p.name.as_str()).collect::<Vec<_>>(), ["x"], "{tag}");
            assert!(r.files.contains_key(key) && !r.files.contains_key("shared/x/Cargo.toml"), "{tag}");
            materialize(&r, &out.0).unwrap();
            assert_cargo_metadata(&out.0, Some("x"));
        }

        let (ext, d) = (Dir::new("sym-ext"), Dir::new("sym-cycle"));
        ext.write(&[("Cargo.toml", "[package]\nname = \"ext\"\nversion = \"0.1.0\"\n"), ("src/lib.rs", "")]);
        d.write(&[("Cargo.toml", "[workspace]\nmembers = [\"crates/**\"]\n"), ("crates/a/Cargo.toml", "[package]\nname = \"a\"\nversion = \"0.1.0\"\n"), ("crates/a/src/lib.rs", "")]);
        symlink(&d.0, d.0.join("crates/loop")).unwrap();
        symlink(d.0.join("does-not-exist"), d.0.join("crates/broken")).unwrap();
        symlink(&ext.0, d.0.join("crates/ext")).unwrap();
        let found = expand_members(&d.0, "crates/**");
        assert!(found.contains(&"crates/a".to_string()) && !found.contains(&"crates/broken".to_string()) && found.len() < 20);
        for pat in ["crates/*", "crates/**", "crates/broken", "crates/ext"] {
            fs::write(d.0.join("Cargo.toml"), format!("[workspace]\nmembers = [\"crates/a\", \"{pat}\"]\n")).unwrap();
            let r = prepare(&d.0.join("Cargo.toml")).unwrap();
            assert_eq!(r.packages.iter().map(|p| p.name.as_str()).collect::<Vec<_>>(), ["a"], "{pat}");
            assert!(!r.files.contains_key("crates/ext/Cargo.toml"), "{pat}");
        }
    }
}
