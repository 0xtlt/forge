//! `forge unused` (unused dependency scanner) and `forge outdated` (crates.io sparse-index version check).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{Value, json};

use crate::audit::{Lockfile, Paint, cargo_home, find_upwards, is_crates_io_registry_dir, pad, parse_lockfile, valid_crate_name};
use crate::semver::{Version, VersionReq};
use crate::util::{Cfg, parse_cfg};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Kind {
    Normal,
    Dev,
    Build,
}

impl Kind {
    fn table(self) -> &'static str {
        match self {
            Kind::Normal => "dependencies",
            Kind::Dev => "dev-dependencies",
            Kind::Build => "build-dependencies",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Kind::Normal => "normal",
            Kind::Dev => "dev",
            Kind::Build => "build",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    Registry,
    OtherRegistry,
    Path,
    Git,
}

#[derive(Clone, Debug)]
pub struct Dep {
    pub key: String,
    pub package: String,
    pub kind: Kind,
    pub req: Option<String>,
    pub source: Source,
    pub path: Option<PathBuf>,
    pub target: Option<String>,
    pub line: usize,
    pub ignored: bool,
}

impl Dep {
    pub fn renamed(&self) -> bool {
        self.key != self.package
    }
}

#[derive(Debug)]
pub struct Package {
    pub name: String,
    pub version: Option<String>,
    pub manifest: PathBuf,
    pub deps: Vec<Dep>,
    pub build_script: Option<PathBuf>,
    pub dev_targets: Vec<PathBuf>,
    pub ignored: HashSet<String>,
}

#[derive(Debug, Default)]
pub struct Workspace {
    pub manifest: PathBuf,
    pub deps: BTreeMap<String, Dep>,
    pub ignored: HashSet<String>,
    pub members: Vec<PathBuf>,
}

fn line_of(text: &str, offset: usize) -> usize {
    text[..offset.min(text.len())].bytes().filter(|&b| b == b'\n').count() + 1
}

fn has_ignore_comment(lines: &[&str], line: usize) -> bool {
    let marked = |n: usize| n >= 1 && lines.get(n - 1).is_some_and(|l| l.contains("forge-unused: ignore") || l.contains("forge-unused:ignore"));
    marked(line) || (marked(line.wrapping_sub(1)) && lines.get(line.wrapping_sub(2)).is_some_and(|l| l.trim_start().starts_with('#')))
}

fn string_list(item: Option<&toml_edit::Item>) -> Vec<String> {
    item.and_then(|i| i.as_array()).map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect()).unwrap_or_default()
}

fn metadata_ignores(table: Option<&toml_edit::Item>) -> HashSet<String> {
    let Some(meta) = table.and_then(|t| t.get("metadata")) else { return HashSet::new() };
    let mut out = HashSet::new();
    for path in [&["forge", "unused"][..], &["cargo-machete"][..]] {
        let item = path.iter().try_fold(meta, |acc, p| acc.get(p));
        out.extend(string_list(item.and_then(|i| i.get("ignored"))));
        out.extend(string_list(item.and_then(|i| i.get("ignore"))));
    }
    out
}

fn parse_dep(key: &str, item: &toml_edit::Item, kind: Kind, target: Option<&str>, line: usize, ws: Option<&Workspace>, base: &Path) -> Dep {
    let mut dep = Dep {
        key: key.to_string(), package: key.to_string(), kind, req: None,
        source: Source::Registry, path: None, target: target.map(str::to_string), line, ignored: false,
    };
    if let Some(req) = item.as_str() {
        dep.req = Some(req.to_string());
        return dep;
    }
    let Some(t) = item.as_table_like() else { return dep };
    let s = |k: &str| t.get(k).and_then(|v| v.as_str()).map(str::to_string);
    if t.get("workspace").and_then(|v| v.as_bool()) == Some(true)
        && let Some(w) = ws.and_then(|w| w.deps.get(key))
    {
        // Cargo inherits workspace entry verbatim; member-local source/version/package keys are ignored.
        dep.package = w.package.clone();
        dep.req = w.req.clone();
        dep.source = w.source.clone();
        dep.path = w.path.clone();
        return dep;
    }
    if let Some(p) = s("package") {
        dep.package = p;
    }
    if let Some(v) = s("version") {
        dep.req = Some(v);
    }
    if let Some(p) = s("path") {
        dep.source = Source::Path;
        dep.path = Some(workspace_path(base, Path::new(&p)));
    } else if t.get("git").is_some() {
        dep.source = Source::Git;
    } else if let Some(name) = s("registry")
        && name != "crates-io"
    {
        dep.source = Source::OtherRegistry;
    } else if let Some(url) = s("registry-index") {
        let bare = url.strip_prefix("sparse+").unwrap_or(&url).trim_end_matches('/');
        if bare != "https://github.com/rust-lang/crates.io-index" && bare != "https://index.crates.io" {
            dep.source = Source::OtherRegistry;
        }
    }
    dep
}

fn dep_tables(doc: &toml_edit::Document<String>) -> Vec<(Kind, Option<String>, &dyn toml_edit::TableLike)> {
    const TABLES: &[(Kind, &[&str])] = &[
        (Kind::Normal, &["dependencies"]),
        (Kind::Dev, &["dev-dependencies", "dev_dependencies"]),
        (Kind::Build, &["build-dependencies", "build_dependencies"]),
    ];
    let mut out = Vec::new();
    let targets = doc.get("target").and_then(|t| t.as_table_like());
    for &(kind, names) in TABLES {
        for &n in names {
            if let Some(t) = doc.get(n).and_then(|t| t.as_table_like()) {
                out.push((kind, None, t));
            }
        }
        if let Some(targets) = targets {
            for (cfg, item) in targets.iter() {
                for &n in names {
                    if let Some(t) = item.get(n).and_then(|t| t.as_table_like()) {
                        out.push((kind, Some(cfg.to_string()), t));
                    }
                }
            }
        }
    }
    out
}

fn read_doc(path: &Path) -> Result<(String, toml_edit::Document<String>), String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", shown(path)))?;
    let doc = toml_edit::Document::parse(text.clone()).map_err(|e| format!("{}: {e}", shown(path)))?;
    Ok((text, doc))
}

fn table_deps(text: &str, table: &dyn toml_edit::TableLike, kind: Kind, target: Option<&str>, ws: Option<&Workspace>, base: &Path) -> Vec<Dep> {
    let lines: Vec<&str> = text.lines().collect();
    table
        .iter()
        .map(|(key, item)| {
            let line = table.get_key_value(key).and_then(|(k, _)| k.span()).or_else(|| item.span()).map_or(0, |s| line_of(text, s.start));
            let mut dep = parse_dep(key, item, kind, target, line, ws, base);
            dep.ignored = line > 0 && has_ignore_comment(&lines, line);
            dep
        })
        .collect()
}

fn item_tables<'a>(doc: &'a toml_edit::Document<String>, key: &str) -> Vec<&'a dyn toml_edit::TableLike> {
    match doc.get(key) {
        Some(toml_edit::Item::ArrayOfTables(a)) => a.iter().map(|t| t as &dyn toml_edit::TableLike).collect(),
        Some(item) => item.as_array().map(|a| a.iter().filter_map(|v| v.as_inline_table()).map(|t| t as &dyn toml_edit::TableLike).collect()).unwrap_or_default(),
        None => Vec::new(),
    }
}

pub fn load_package(manifest: &Path, ws: Option<&Workspace>) -> Result<Package, String> {
    let (text, doc) = read_doc(manifest)?;
    let pkg = doc.get("package").ok_or_else(|| format!("{}: no [package]", shown(manifest)))?;
    let name = pkg.get("name").and_then(|n| n.as_str()).unwrap_or("?").to_string();
    let dir = manifest.parent().unwrap_or(Path::new("."));
    let mut deps = Vec::new();
    for (kind, target, table) in dep_tables(&doc) {
        deps.extend(table_deps(&text, table, kind, target.as_deref(), ws, dir));
    }
    let mut ignored = metadata_ignores(Some(pkg));
    if let Some(w) = ws {
        ignored.extend(w.ignored.iter().cloned());
    }
    let build_script = match pkg.get("build") {
        Some(b) if b.as_bool() == Some(false) => None,
        Some(b) if b.as_str().is_some() => b.as_str().map(|p| dir.join(p)),
        _ => Some(dir.join("build.rs")).filter(|p| p.is_file()),
    };
    let dev_targets = ["test", "bench", "example"]
        .into_iter()
        .flat_map(|s| item_tables(&doc, s))
        .filter_map(|t| t.get("path")?.as_str().map(|p| dir.join(p)))
        .collect();
    let version = pkg.get("version").and_then(|v| v.as_str()).map(str::to_string);
    Ok(Package { name, version, manifest: manifest.to_path_buf(), deps, build_script, dev_targets, ignored })
}

/// Expands a Cargo workspace `members` glob (`*`, `?`, `[...]`, `**`), falling back to a literal path if nothing matches.
fn glob(root: &Path, pattern: &str) -> Vec<PathBuf> {
    fn below(dir: &Path, ancestors: &mut Vec<PathBuf>, out: &mut Vec<PathBuf>) {
        let Ok(entries) = fs::read_dir(dir) else { return };
        let mut found: Vec<PathBuf> = entries.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
        found.sort();
        for path in found {
            out.push(path.clone());
            let id = path.canonicalize().unwrap_or_else(|_| path.clone());
            if ancestors.contains(&id) {
                continue;
            }
            ancestors.push(id);
            below(&path, ancestors, out);
            ancestors.pop();
        }
    }
    let parts: Vec<&str> = pattern.split('/').filter(|p| !p.is_empty() && *p != ".").collect();
    let mut dirs = vec![root.to_path_buf()];
    for (i, part) in parts.iter().enumerate() {
        let mut next = Vec::new();
        if *part == "**" {
            let last = i + 1 == parts.len();
            for d in &dirs {
                if !last {
                    next.push(d.clone());
                }
                let mut ancestors = vec![d.canonicalize().unwrap_or_else(|_| d.clone())];
                below(d, &mut ancestors, &mut next);
            }
            next.sort();
            next.dedup();
        } else {
            for d in &dirs {
                if part.contains(['*', '?', '[']) {
                    let Ok(entries) = fs::read_dir(d) else { continue };
                    let mut found: Vec<PathBuf> = entries
                        .flatten()
                        .filter(|e| e.path().is_dir() && crate::util::glob_component(part.as_bytes(), e.file_name().as_encoded_bytes(), false))
                        .map(|e| e.path())
                        .collect();
                    found.sort();
                    next.extend(found);
                } else {
                    next.push(d.join(part));
                }
            }
        }
        dirs = next;
    }
    if dirs.is_empty() { vec![root.join(pattern)] } else { dirs }
}

fn load_workspace(manifest: &Path, with_members: bool) -> Result<Workspace, String> {
    let (text, doc) = read_doc(manifest)?;
    let root = manifest.parent().unwrap_or(Path::new("."));
    let mut w = Workspace { manifest: manifest.to_path_buf(), ..Default::default() };
    let Some(ws) = doc.get("workspace") else { return Ok(w) };
    if let Some(t) = ws.get("dependencies").and_then(|t| t.as_table_like()) {
        for d in table_deps(&text, t, Kind::Normal, None, None, root) {
            w.deps.insert(d.key.clone(), d);
        }
    }
    w.ignored = metadata_ignores(Some(ws));
    if !with_members {
        return Ok(w);
    }
    let mut members = Vec::new();
    if doc.get("package").is_some() {
        members.push(manifest.to_path_buf());
    }
    for pattern in string_list(ws.get("members")) {
        for dir in glob(root, &pattern) {
            let m = dir.join("Cargo.toml");
            if m.is_file() && !is_excluded(root, ws, &m) && !members.contains(&m) {
                members.push(m);
            }
        }
    }
    add_path_members(&mut members, root, ws);
    w.members = members;
    Ok(w)
}

/// Transitively adds implicit path-dependency workspace members (inherited paths resolve against `root`).
fn add_path_members(members: &mut Vec<PathBuf>, root: &Path, ws: &toml_edit::Item) {
    let mut seen: HashSet<_> = members.iter().filter_map(|m| m.canonicalize().ok()).collect();
    let mut next = 0;
    while next < members.len() {
        let member = members[next].clone();
        next += 1;
        let Ok((_, package)) = read_doc(&member) else { continue };
        let dir = member.parent().unwrap_or(root);
        for (_, _, table) in dep_tables(&package) {
            for (name, dep) in table.iter() {
                let (base, spec) = if dep.get("workspace").and_then(|v| v.as_bool()) == Some(true) {
                    let Some(shared) = ws.get("dependencies").and_then(|t| t.get(name)) else { continue };
                    (root, shared)
                } else {
                    (dir, dep)
                };
                let Some(path) = spec.get("path").and_then(|v| v.as_str()) else { continue };
                let m = workspace_path(base, Path::new(path)).join("Cargo.toml");
                let Ok(id) = m.canonicalize() else { continue };
                if seen.contains(&id) || is_excluded(root, ws, &m) {
                    continue;
                }
                if !m.starts_with(root) {
                    let Ok((_, external)) = read_doc(&m) else { continue };
                    let owner = external.get("package").and_then(|p| p.get("workspace")).and_then(|v| v.as_str());
                    if owner.and_then(|p| m.parent()?.join(p).canonicalize().ok()).as_deref() != Some(root) {
                        continue;
                    }
                }
                seen.insert(id);
                members.push(m);
            }
        }
    }
}

/// Cargo literal prefix exclusion: excluded if under `exclude` and not under an explicit `members` prefix.
fn is_excluded(root: &Path, ws: &toml_edit::Item, manifest: &Path) -> bool {
    let under = |key: &str| string_list(ws.get(key)).iter().any(|p| manifest.starts_with(workspace_path(root, Path::new(p))));
    under("exclude") && !under("members")
}

pub(crate) fn workspace_path(base: &Path, path: &Path) -> PathBuf {
    let joined = crate::normalized_path(&base.join(path));
    #[cfg(windows)]
    if path.is_absolute()
        && let Some(volume) = joined.ancestors().last()
        && let Ok(prefix) = volume.canonicalize()
    {
        return prefix.join(joined.strip_prefix(volume).unwrap());
    }
    joined
}

fn workspace_root(manifest: &Path) -> Option<PathBuf> {
    let start = manifest.parent()?;
    if let Some(path) = read_doc(manifest).ok().and_then(|(_, doc)| doc.get("package")?.get("workspace")?.as_str().map(str::to_string)) {
        return Some(workspace_path(start, Path::new(&path)).join("Cargo.toml"));
    }
    start.ancestors().map(|d| d.join("Cargo.toml")).find(|m| m.is_file() && read_doc(m).is_ok_and(|(_, d)| d.get("workspace").is_some()))
}

pub fn targets(manifest_path: Option<&Path>, workspace: bool) -> Result<(Option<Workspace>, Vec<Package>), String> {
    let manifest = match manifest_path {
        Some(p) => p.to_path_buf(),
        None => {
            let cwd = std::env::current_dir().map_err(|e| e.to_string())?;
            find_upwards(&cwd, "Cargo.toml").ok_or("no Cargo.toml here or in a parent directory")?
        }
    };
    let manifest = manifest.canonicalize().map_err(|e| format!("{}: {e}", manifest.display()))?;
    let (_, doc) = read_doc(&manifest)?;
    let virtual_manifest = doc.get("package").is_none();
    let ws = workspace_root(&manifest).map(|m| load_workspace(&m, workspace || m == manifest)).transpose()?;
    let manifests = if workspace || virtual_manifest {
        ws.as_ref().map_or_else(|| vec![manifest.clone()], |w| w.members.clone())
    } else {
        vec![manifest.clone()]
    };
    let packages = manifests.iter().map(|m| load_package(m, ws.as_ref())).collect::<Result<Vec<_>, _>>()?;
    if packages.is_empty() {
        return Err(format!("{}: no packages (a workspace without members?)", shown(&manifest)));
    }
    Ok((ws, packages))
}

/// Blanks non-doc comments while preserving newlines, byte offsets, doc comments, and string/char literals.
pub fn strip_comments(src: &str) -> String {
    scan_comments(src).0
}

fn scan_comments(src: &str) -> (String, Vec<std::ops::Range<usize>>) {
    let (b, mut docs) = (src.as_bytes(), Vec::new());
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    let blank = |out: &mut Vec<u8>, s: &[u8]| out.extend(s.iter().map(|&c| if c == b'\n' { b'\n' } else { b' ' }));
    while i < b.len() {
        if b[i] == b'/' && b.get(i + 1) == Some(&b'/') {
            let end = b[i..].iter().position(|&c| c == b'\n').map_or(b.len(), |p| i + p);
            let doc = (b.get(i + 2) == Some(&b'/') && b.get(i + 3) != Some(&b'/')) || b.get(i + 2) == Some(&b'!');
            if doc {
                out.extend_from_slice(b"   ");
                out.extend_from_slice(&b[i + 3..end]);
                docs.push(i..end);
            } else {
                blank(&mut out, &b[i..end]);
            }
            i = end;
        } else if b[i] == b'/' && b.get(i + 1) == Some(&b'*') {
            let doc = matches!(b.get(i + 2), Some(b'!')) || (b.get(i + 2) == Some(&b'*') && !matches!(b.get(i + 3), Some(b'*' | b'/')));
            let (mut depth, mut j) = (0, i);
            while j < b.len() {
                if b[j] == b'/' && b.get(j + 1) == Some(&b'*') {
                    depth += 1;
                    j += 2;
                } else if b[j] == b'*' && b.get(j + 1) == Some(&b'/') {
                    depth -= 1;
                    j += 2;
                    if depth == 0 {
                        break;
                    }
                } else {
                    j += 1;
                }
            }
            let j = j.min(b.len());
            if doc {
                let start = out.len();
                out.extend_from_slice(b"   ");
                out.extend_from_slice(&b[(i + 3).min(j)..j.saturating_sub(2).max(i + 3).min(j)]);
                out.extend_from_slice(b"  ");
                out.resize(start + (j - i), b' ');
                docs.push(i..j);
            } else {
                blank(&mut out, &b[i..j]);
            }
            i = j;
        } else if let Some(end) = skip_string(b, i) {
            out.extend_from_slice(&b[i..end]);
            i = end;
        } else if b[i] == b'\'' {
            let end = skip_char(b, i);
            out.extend_from_slice(&b[i..end]);
            i = end;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    (String::from_utf8(out).unwrap_or_default(), docs)
}

fn item_end(b: &[u8], mut i: usize) -> usize {
    let mut depth = 0usize;
    while i < b.len() {
        if let Some(end) = skip_string(b, i) {
            i = end;
            continue;
        }
        match b[i] {
            b'\'' => {
                i = skip_char(b, i);
                continue;
            }
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' => depth = depth.saturating_sub(1),
            b'}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return i + 1;
                }
            }
            b';' if depth == 0 => return i + 1,
            _ => {}
        }
        i += 1;
    }
    b.len()
}

/// Retains only test-only `#[cfg(...)]` items and doc comments, blanking everything else while preserving offsets.
pub fn test_only_text(src: &str) -> String {
    let (stripped, docs) = scan_comments(src);
    let b = stripped.as_bytes();
    let mut keep = vec![false; b.len()];
    for r in docs {
        keep[r.start.min(b.len())..r.end.min(b.len())].fill(true);
    }
    let mut i = 0;
    while let Some(p) = b[i..].iter().position(|&c| c == b'#') {
        let at = i + p;
        i = at + 1;
        let mut j = at + 1;
        if b.get(j) == Some(&b'!') {
            continue;
        }
        while j < b.len() && b[j].is_ascii_whitespace() {
            j += 1;
        }
        if b.get(j) != Some(&b'[') {
            continue;
        }
        let Some(end) = attr_end(b, j) else { continue };
        let Some(cfg) = cfg_attr(&stripped[j + 1..end]) else { continue };
        let cfgs = [cfg];
        if !(possible(&cfgs, true) && !possible(&cfgs, false)) {
            continue;
        }
        let stop = item_end(b, (end + 1).min(b.len()));
        keep[at..stop].fill(true);
        i = stop.max(at + 1);
    }
    b.iter().zip(&keep).map(|(&c, &k)| if k || c == b'\n' { c as char } else { ' ' }).collect()
}

const KEYWORDS: &[&[u8]] = &[b"use", b"pub", b"in", b"as", b"return", b"let", b"mut", b"ref", b"const", b"static", b"type", b"impl", b"for", b"where", b"dyn", b"match", b"if", b"else", b"move", b"crate", b"self", b"super", b"Self"];

fn is_ident(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_' || c >= 0x80
}

/// Over-approximates crate names referenced in `src` (path/`use` roots, `extern crate`, quoted attribute paths).
pub fn referenced_names(src: &str, into: &mut HashMap<String, usize>) {
    let text = strip_comments(src);
    let b = text.as_bytes();
    let skip_ws = |mut i: usize| {
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        i
    };
    let back_ws = |mut i: usize| {
        while i > 0 && b[i - 1].is_ascii_whitespace() {
            i -= 1;
        }
        i
    };
    let ident_at = |i: usize| -> Option<(usize, usize)> {
        let i = skip_ws(i);
        let i = if b.get(i..i + 2) == Some(b"r#") { i + 2 } else { i };
        let end = b[i..].iter().position(|&c| !is_ident(c)).map_or(b.len(), |p| i + p);
        (end > i && !b[i].is_ascii_digit()).then_some((i, end))
    };
    let newlines: Vec<usize> = b.iter().enumerate().filter(|(_, c)| **c == b'\n').map(|(i, _)| i).collect();
    let add = |name: &[u8], at: usize, into: &mut HashMap<String, usize>| {
        if let Ok(n) = std::str::from_utf8(name) {
            into.entry(n.to_string()).or_insert_with(|| newlines.partition_point(|&nl| nl < at) + 1);
        }
    };
    let (mut i, mut prev_word): (usize, &[u8]) = (0, b"");
    while i < b.len() {
        if !is_ident(b[i]) || (i > 0 && is_ident(b[i - 1])) || b[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        let end = b[i..].iter().position(|&c| !is_ident(c)).map_or(b.len(), |p| i + p);
        let word = &b[i..end];
        let after = skip_ws(end);
        if b.get(after..after + 2) == Some(b"::") && b.get(skip_ws(after + 2)) != Some(&b'<') && !KEYWORDS.contains(&word) {
            let before = back_ws(i);
            let root = if before >= 1 && b[before - 1] == b'.' && !b[before..i].contains(&b'\n') {
                before >= 2 && b[before - 2] == b'.'
            } else if before >= 2 && &b[before - 2..before] == b"::" {
                let p = back_ws(before - 2);
                p == 0 || !(is_ident(b[p - 1]) || matches!(b[p - 1], b'>' | b')'))
            } else {
                true
            };
            if root {
                add(word, i, into);
            }
        }
        if i > 0 && b[i - 1] == b'"' && b.get(end) == Some(&b'"') {
            add(word, i, into);
        }
        if word == b"crate"
            && prev_word == b"extern"
            && let Some((s, e)) = ident_at(end)
        {
            add(&b[s..e], s, into);
        }
        if word == b"use" {
            let mut j = skip_ws(end);
            if b.get(j..j + 2) == Some(b"::") {
                j = skip_ws(j + 2);
            }
            if b.get(j) == Some(&b'{') {
                let (mut depth, mut expect) = (0, true);
                while j < b.len() {
                    match b[j] {
                        b'{' => {
                            depth += 1;
                            expect = depth == 1;
                        }
                        b'}' => {
                            depth -= 1;
                            if depth == 0 {
                                break;
                            }
                        }
                        b',' if depth == 1 => expect = true,
                        b';' => break,
                        c if expect && depth == 1 && is_ident(c) => {
                            if let Some((s, e)) = ident_at(j) {
                                add(&b[s..e], s, into);
                                j = e;
                                expect = false;
                                continue;
                            }
                        }
                        c if !c.is_ascii_whitespace() && c != b':' => expect = false,
                        _ => {}
                    }
                    j += 1;
                }
            } else if let Some((s, e)) = ident_at(j) {
                add(&b[s..e], s, into);
            }
        }
        prev_word = word;
        i = end;
    }
}

fn rust_files(dir: &Path) -> Vec<PathBuf> {
    fn walk(d: &Path, ancestors: &mut Vec<PathBuf>, out: &mut Vec<PathBuf>) {
        let id = d.canonicalize().unwrap_or_else(|_| d.to_path_buf());
        if ancestors.contains(&id) {
            return;
        }
        ancestors.push(id);
        for e in fs::read_dir(d).into_iter().flatten().flatten() {
            let (path, name) = (e.path(), e.file_name());
            let name = name.to_string_lossy();
            if path.is_dir() {
                if !name.starts_with('.') && name != "target" && !path.join("Cargo.toml").is_file() {
                    walk(&path, ancestors, out);
                }
            } else if name.ends_with(".rs") {
                out.push(path);
            }
        }
        ancestors.pop();
    }
    let mut out = Vec::new();
    walk(dir, &mut Vec::new(), &mut out);
    out.sort();
    out
}

struct ModuleDecl {
    inline: Vec<String>,
    name: String,
    cfgs: Vec<Cfg>,
}

/// Skips a plain, byte, C, or raw string literal at `i`; returns `None` if no string starts at `i`.
fn skip_string(b: &[u8], i: usize) -> Option<usize> {
    let (raw, hashes, start) = if b[i] == b'"' {
        (false, 0, i + 1)
    } else {
        if i > 0 && is_ident(b[i - 1]) {
            return None;
        }
        let mut j = i;
        if matches!(b.get(j), Some(b'b' | b'c')) {
            j += 1;
        }
        let raw = b.get(j) == Some(&b'r');
        if raw {
            j += 1;
        }
        let hashes = if raw { b[j..].iter().take_while(|&&c| c == b'#').count() } else { 0 };
        if b.get(j + hashes) != Some(&b'"') {
            return None;
        }
        (raw, hashes, j + hashes + 1)
    };
    if !raw {
        let mut k = start;
        while k < b.len() {
            match b[k] {
                b'\\' => k += 2,
                b'"' => return Some(k + 1),
                _ => k += 1,
            }
        }
        return Some(b.len());
    }
    if hashes == 0 {
        return Some(b[start..].iter().position(|&c| c == b'"').map_or(b.len(), |p| start + p + 1));
    }
    let close: Vec<u8> = std::iter::once(b'"').chain(std::iter::repeat_n(b'#', hashes)).collect();
    Some(b[start..].windows(close.len()).position(|w| w == close.as_slice()).map_or(b.len(), |p| start + p + close.len()))
}

fn skip_char(b: &[u8], i: usize) -> usize {
    if b.get(i + 1) == Some(&b'\\') {
        return b.get(i + 3..).and_then(|s| s.iter().position(|&c| c == b'\'')).map_or(i + 1, |p| i + 4 + p);
    }
    let rest = b.get(i + 1..).and_then(|s| std::str::from_utf8(s).ok()).unwrap_or_default();
    let len = rest.chars().next().map_or(1, char::len_utf8);
    if b.get(i + 1 + len) == Some(&b'\'') { i + 2 + len } else { i + 1 }
}

fn cfg_attr(attr: &str) -> Option<Cfg> {
    parse_cfg(attr.trim().strip_prefix("cfg")?.trim_start().strip_prefix('(')?.strip_suffix(')')?)
}

fn cfg_keys<'a>(cfg: &'a Cfg, keys: &mut Vec<(&'a str, Option<&'a str>)>) {
    fn add<'a>(key: (&'a str, Option<&'a str>), keys: &mut Vec<(&'a str, Option<&'a str>)>) {
        if !keys.contains(&key) {
            keys.push(key);
        }
    }
    match cfg {
        Cfg::Atom(n) if n != "test" => add((n, None), keys),
        Cfg::Atom(_) => {}
        Cfg::KeyValue(k, v) => add((k, Some(v)), keys),
        Cfg::All(cs) | Cfg::Any(cs) => cs.iter().for_each(|c| cfg_keys(c, keys)),
        Cfg::Not(c) => cfg_keys(c, keys),
    }
}

/// Whether all `cfgs` are simultaneously satisfiable when `cfg(test)` is `test`.
fn possible(cfgs: &[Cfg], test: bool) -> bool {
    let mut keys = Vec::new();
    for cfg in cfgs {
        cfg_keys(cfg, &mut keys);
    }
    if keys.len() > 12 {
        return true;
    }
    (0..1u32 << keys.len()).any(|mask| {
        let atom = |name: &str, value: Option<&str>| {
            if name == "test" && value.is_none() {
                return test;
            }
            keys.iter().position(|&(k, v)| k == name && v == value).is_some_and(|p| mask >> p & 1 == 1)
        };
        cfgs.iter().all(|c| c.eval(&atom))
    })
}

fn module_decls(text: &str) -> Vec<ModuleDecl> {
    let b = text.as_bytes();
    let (mut out, mut braces, mut inline, mut inline_cfgs, mut pending): (Vec<ModuleDecl>, Vec<bool>, Vec<(String, usize)>, Vec<Cfg>, Vec<Cfg>) = Default::default();
    let mut open_inline: Option<(String, Vec<Cfg>)> = None;
    let mut i = 0;
    let scope = |braces: &[bool]| braces.iter().all(|&in_mod| in_mod);
    while i < b.len() {
        if let Some(end) = skip_string(b, i) {
            i = end;
            continue;
        }
        match b[i] {
            b'\'' => i = skip_char(b, i),
            b'#' if scope(&braces) => {
                if b.get(i + 1) == Some(&b'[')
                    && let Some(end) = attr_end(b, i + 1)
                {
                    if let Some(cfg) = cfg_attr(&text[i + 2..end]) {
                        pending.push(cfg);
                    }
                    i = end + 1;
                    continue;
                }
                i += 1;
            }
            b'{' => {
                let item = open_inline.take();
                braces.push(item.is_some());
                if let Some((name, cfgs)) = item {
                    inline.push((name, cfgs.len()));
                    inline_cfgs.extend(cfgs);
                }
                pending.clear();
                i += 1;
            }
            b'}' => {
                if braces.pop() == Some(true)
                    && let Some((_, added)) = inline.pop()
                {
                    inline_cfgs.truncate(inline_cfgs.len() - added);
                }
                pending.clear();
                i += 1;
            }
            b';' if scope(&braces) => {
                pending.clear();
                i += 1;
            }
            c if is_ident(c) => {
                let start = i;
                while b.get(i).is_some_and(|&c| is_ident(c)) {
                    i += 1;
                }
                if &b[start..i] != b"mod" || !scope(&braces) {
                    continue;
                }
                let mut j = i;
                while b.get(j).is_some_and(u8::is_ascii_whitespace) {
                    j += 1;
                }
                if b.get(j) == Some(&b'r') && b.get(j + 1) == Some(&b'#') && b.get(j + 2).is_some_and(|&c| is_ident(c)) {
                    j += 2;
                }
                let name_start = j;
                while b.get(j).is_some_and(|&c| is_ident(c)) {
                    j += 1;
                }
                let Some(name) = text.get(name_start..j) else { continue };
                while b.get(j).is_some_and(u8::is_ascii_whitespace) {
                    j += 1;
                }
                match b.get(j) {
                    Some(b';') if !name.is_empty() => {
                        let cfgs = inline_cfgs.iter().chain(&pending).cloned().collect();
                        out.push(ModuleDecl { inline: inline.iter().map(|(n, _)| n.clone()).collect(), name: name.to_string(), cfgs });
                        pending.clear();
                        i = j + 1;
                    }
                    Some(b'{') if !name.is_empty() => {
                        open_inline = Some((name.to_string(), std::mem::take(&mut pending)));
                        i = j;
                    }
                    _ => {}
                }
            }
            _ => i += 1,
        }
    }
    out
}

fn attr_end(b: &[u8], mut i: usize) -> Option<usize> {
    let mut depth = 0usize;
    while i < b.len() {
        if let Some(end) = skip_string(b, i) {
            i = end;
            continue;
        }
        match b[i] {
            b'\'' => {
                i = skip_char(b, i);
                continue;
            }
            b'[' => depth += 1,
            b']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn resolve_module(base: &Path, decl: &ModuleDecl) -> Vec<PathBuf> {
    let dir = decl.inline.iter().fold(base.to_path_buf(), |d, part| d.join(part));
    [dir.join(format!("{}.rs", decl.name)), dir.join(&decl.name).join("mod.rs")].into_iter().filter(|p| p.is_file()).collect()
}

fn module_bases(file: &Path, root: &Path) -> Vec<PathBuf> {
    let dir = file.parent().unwrap_or(Path::new("."));
    if matches!(file.file_name().and_then(|n| n.to_str()), Some("lib.rs" | "main.rs" | "build.rs" | "mod.rs")) {
        return vec![dir.to_path_buf()];
    }
    let mut bases = vec![dir.join(file.file_stem().unwrap_or_default())];
    let target_dir = (dir.parent() == Some(root) && matches!(dir.file_name().and_then(|d| d.to_str()), Some("tests" | "benches" | "examples")))
        || dir == root.join("src").join("bin");
    if target_dir {
        bases.push(dir.to_path_buf());
    }
    bases
}

/// Source files reachable from crate roots only when `cfg(test)` is enabled.
fn test_only_files(files: &[PathBuf], root: &Path) -> HashSet<PathBuf> {
    let (mut test_edges, mut normal_edges): (HashMap<PathBuf, Vec<PathBuf>>, HashMap<PathBuf, Vec<PathBuf>>) = Default::default();
    for f in files {
        let Ok(src) = fs::read_to_string(f) else { continue };
        let bases = module_bases(f, root);
        let (mut test, mut normal) = (Vec::new(), Vec::new());
        // Blank doc comments so doctest `mod` examples are not treated as real module declarations.
        let (code, docs) = scan_comments(&src);
        let mut code = code.into_bytes();
        for range in docs {
            code[range].iter_mut().filter(|c| **c != b'\n').for_each(|c| *c = b' ');
        }
        let code = String::from_utf8(code).unwrap_or_default();
        for decl in module_decls(&code) {
            let (in_test, in_normal) = (possible(&decl.cfgs, true), possible(&decl.cfgs, false));
            for path in bases.iter().flat_map(|b| resolve_module(b, &decl)) {
                if in_test && !test.contains(&path) {
                    test.push(path.clone());
                }
                if in_normal && !normal.contains(&path) {
                    normal.push(path);
                }
            }
        }
        test_edges.insert(f.clone(), test);
        normal_edges.insert(f.clone(), normal);
    }
    let reach = |edges: &HashMap<PathBuf, Vec<PathBuf>>, mut queue: Vec<PathBuf>| {
        let mut seen = HashSet::new();
        while let Some(f) = queue.pop() {
            if seen.insert(f.clone())
                && let Some(next) = edges.get(&f)
            {
                queue.extend(next.iter().filter(|n| !seen.contains(*n)).cloned());
            }
        }
        seen
    };
    let (src_dir, build) = (root.join("src"), root.join("build.rs"));
    let (bin_dir, lib, main) = (src_dir.join("bin"), src_dir.join("lib.rs"), src_dir.join("main.rs"));
    let target = |f: &&PathBuf| {
        let p = f.as_path();
        p == lib.as_path() || p == main.as_path() || p.parent() == Some(bin_dir.as_path())
            || (p.file_name().and_then(|n| n.to_str()) == Some("main.rs") && p.parent().and_then(Path::parent) == Some(bin_dir.as_path()))
    };
    let test_roots: Vec<PathBuf> = files.iter().filter(target).cloned().collect();
    let normal_roots: Vec<PathBuf> = files.iter().filter(|f| target(f) || f.as_path() == build.as_path()).cloned().collect();
    reach(&test_edges, test_roots).difference(&reach(&normal_edges, normal_roots)).cloned().collect()
}

fn registry_lib_names(package: &str, registries: &[PathBuf]) -> HashSet<String> {
    let mut out = HashSet::new();
    let prefix = format!("{package}-");
    for r in registries {
        for e in fs::read_dir(r).into_iter().flatten().flatten() {
            let n = e.file_name();
            if n.to_string_lossy().strip_prefix(&prefix).is_some_and(|v| v.starts_with(|c: char| c.is_ascii_digit()))
                && let Ok((_, doc)) = read_doc(&e.path().join("Cargo.toml"))
                && let Some(lib) = doc.get("lib").and_then(|l| l.get("name")).and_then(|n| n.as_str())
            {
                out.insert(lib.replace('-', "_"));
            }
        }
    }
    out
}

fn path_lib_name(dir: &Path) -> Option<String> {
    Some(read_doc(&dir.join("Cargo.toml")).ok()?.1.get("lib")?.get("name")?.as_str()?.replace('-', "_"))
}

#[derive(Debug)]
pub struct Unused<'a> {
    pub package: &'a Package,
    pub deps: Vec<&'a Dep>,
}

fn file_kind(pkg: &Package, dir: &Path, file: &Path) -> Kind {
    let same = |a: &Path, b: &Path| a == b || a.canonicalize().ok().zip(b.canonicalize().ok()).is_some_and(|(a, b)| a == b);
    if pkg.build_script.as_deref().is_some_and(|b| same(b, file)) {
        return Kind::Build;
    }
    if pkg.dev_targets.iter().any(|t| same(t, file)) {
        return Kind::Dev;
    }
    let first = file.strip_prefix(dir).ok().and_then(|r| r.components().next()).map(|c| c.as_os_str().to_string_lossy().into_owned());
    match first.as_deref() {
        Some("tests" | "benches" | "examples") => Kind::Dev,
        _ => Kind::Normal,
    }
}

pub fn find_unused(pkg: &Package) -> Vec<&Dep> {
    let dir = pkg.manifest.parent().unwrap_or(Path::new("."));
    let mut used: HashMap<Kind, HashMap<String, usize>> = HashMap::new();
    let files = rust_files(dir);
    let test_only = test_only_files(&files, dir);
    for f in files {
        let Ok(src) = fs::read_to_string(&f) else { continue };
        let is_test_only = test_only.contains(&f);
        let kind = if is_test_only { Kind::Dev } else { file_kind(pkg, dir, &f) };
        referenced_names(&src, used.entry(kind).or_default());
        if is_test_only {
            referenced_names(&src, used.entry(Kind::Normal).or_default());
        } else if kind == Kind::Normal {
            referenced_names(&test_only_text(&src), used.entry(Kind::Dev).or_default());
        }
    }
    let empty = HashMap::new();
    let names = |k: Kind| used.get(&k).unwrap_or(&empty);
    let normal_keys: HashSet<&str> = pkg.deps.iter().filter(|d| d.kind == Kind::Normal).map(|d| d.key.as_str()).collect();
    let mut registries: Option<Vec<PathBuf>> = None;
    let mut out = Vec::new();
    for d in &pkg.deps {
        if d.ignored || pkg.ignored.contains(&d.key) || pkg.ignored.contains(&d.package) {
            continue;
        }
        let mut scopes = vec![names(d.kind)];
        if d.kind == Kind::Dev && normal_keys.contains(d.key.as_str()) {
            scopes.push(names(Kind::Normal));
        }
        let name = d.key.replace('-', "_");
        if scopes.iter().any(|u| u.contains_key(&name)) {
            continue;
        }
        if !d.renamed() {
            let libs = match &d.path {
                Some(p) => path_lib_name(p).into_iter().collect(),
                None => {
                    let regs = registries.get_or_insert_with(|| fs::read_dir(cargo_home().join("registry/src")).map(|d| d.flatten().map(|e| e.path()).collect()).unwrap_or_default());
                    registry_lib_names(&d.package, regs)
                }
            };
            if libs.iter().any(|lib| scopes.iter().any(|u| u.contains_key(lib))) {
                continue;
            }
        }
        out.push(d);
    }
    out
}

#[derive(Default)]
struct UnusedOpts {
    manifest: Option<PathBuf>,
    workspace: bool,
    json: bool,
}

const UNUSED_USAGE: &str = "usage: forge unused [--manifest-path PATH] [--workspace] [--json]\n\n\
\x20 Lists dependencies that no Rust source of the package names. Silence one with\n\
\x20 `# forge-unused: ignore` on its line, or [package.metadata.forge.unused] ignored = [..].\n\
\x20 exit status: 1 when unused dependencies are found";

pub fn unused_cmd(args: &[String]) -> i32 {
    let mut o = UnusedOpts::default();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if let Some(p) = a.strip_prefix("--manifest-path=") {
            o.manifest = Some(p.into());
            continue;
        }
        match a.as_str() {
            "--manifest-path" => match it.next() {
                Some(p) => o.manifest = Some(p.into()),
                None => return usage_error(UNUSED_USAGE, "--manifest-path needs a value"),
            },
            "--workspace" | "--all" => o.workspace = true,
            "--json" => o.json = true,
            "-h" | "--help" => {
                println!("{UNUSED_USAGE}");
                return 0;
            }
            _ => return usage_error(UNUSED_USAGE, &format!("unknown option {a}")),
        }
    }
    unused(&o).unwrap_or_else(|e| {
        eprintln!("forge unused: {e}");
        2
    })
}

fn usage_error(usage: &str, msg: &str) -> i32 {
    eprintln!("forge: {msg}\n{usage}");
    2
}

fn relative(path: &Path) -> String {
    std::env::current_dir()
        .ok()
        .and_then(|c| c.canonicalize().ok())
        .and_then(|c| path.strip_prefix(c).ok().map(|p| p.display().to_string()))
        .unwrap_or_else(|| shown(path))
}

/// Strips Windows `\\?\` / `\\?\UNC\` verbatim prefixes added by `canonicalize`.
fn shown(path: &Path) -> String {
    let s = path.display().to_string();
    #[cfg(windows)]
    {
        if let Some(share) = s.strip_prefix(r"\\?\UNC\") {
            return format!(r"\\{share}");
        }
        if let Some(disk) = s.strip_prefix(r"\\?\")
            && disk.as_bytes().get(1) == Some(&b':')
        {
            return disk.to_string();
        }
    }
    s
}

fn unused(o: &UnusedOpts) -> Result<i32, String> {
    let (ws, packages) = targets(o.manifest.as_deref(), o.workspace)?;
    let results: Vec<Unused> = packages.iter().map(|p| Unused { package: p, deps: find_unused(p) }).collect();
    let mut ws_unused: Vec<&Dep> = Vec::new();
    if let Some(w) = &ws
        && (o.workspace || packages.len() > 1 || packages.iter().any(|p| p.manifest == w.manifest))
        && packages.len() == w.members.len()
    {
        let docs: Vec<toml_edit::Document<String>> = w.members.iter().filter_map(|m| fs::read_to_string(m).ok()).filter_map(|t| toml_edit::Document::parse(t).ok()).collect();
        for d in w.deps.values().filter(|d| !d.ignored && !w.ignored.contains(&d.key)) {
            let inherited = docs.iter().any(|doc| {
                dep_tables(doc).iter().any(|(_, _, t)| t.get(&d.key).and_then(|i| i.as_table_like()).and_then(|t| t.get("workspace")).and_then(|v| v.as_bool()) == Some(true))
            });
            if !inherited {
                ws_unused.push(d);
            }
        }
    }
    let total: usize = results.iter().map(|r| r.deps.len()).sum::<usize>() + ws_unused.len();
    if o.json {
        let dep = |d: &Dep, m: &Path| json!({ "name": d.key, "package": d.package, "kind": d.kind.table(), "target": d.target, "manifest": shown(m), "line": d.line });
        let out = json!({
            "packages": results.iter().map(|r| json!({
                "name": r.package.name, "manifest": shown(&r.package.manifest),
                "unused": r.deps.iter().map(|d| dep(d, &r.package.manifest)).collect::<Vec<_>>(),
            })).collect::<Vec<_>>(),
            "workspace_unused": ws.as_ref().map(|w| ws_unused.iter().map(|d| dep(d, &w.manifest)).collect::<Vec<_>>()).unwrap_or_default(),
            "unused_count": total,
        });
        println!("{}", serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?);
        return Ok(i32::from(total > 0));
    }
    let (c, mut out) = (Paint::stdout(), String::new());
    let width = results.iter().flat_map(|r| &r.deps).chain(&ws_unused).map(|d| d.key.len()).max().unwrap_or(0);
    let row = |out: &mut String, d: &Dep, manifest: &Path| {
        let kind = match &d.target {
            Some(t) => format!("{} ({t})", d.kind.table()),
            None => d.kind.table().to_string(),
        };
        let _ = writeln!(out, "  {}  {}  {}", pad(&c.yellow(&d.key), d.key.len(), width), pad(&kind, kind.len(), 20), c.dim(&format!("{}:{}", relative(manifest), d.line)));
    };
    for r in results.iter().filter(|r| !r.deps.is_empty()) {
        let _ = writeln!(out, "{} {}", c.bold(&r.package.name), c.dim(&relative(&r.package.manifest)));
        for d in &r.deps {
            row(&mut out, d, &r.package.manifest);
        }
    }
    if let (Some(w), false) = (&ws, ws_unused.is_empty()) {
        let _ = writeln!(out, "{} {}", c.bold("[workspace.dependencies]"), c.dim("not inherited by any member"));
        for d in &ws_unused {
            row(&mut out, d, &w.manifest);
        }
    }
    let pkg_word = if packages.len() == 1 { "package" } else { "packages" };
    if total == 0 {
        let _ = writeln!(out, "{}", c.green(&format!("ok: no unused dependencies in {} {pkg_word}", packages.len())));
    } else {
        let hit = results.iter().filter(|r| !r.deps.is_empty()).count();
        let dep_word = if total == 1 { "dependency" } else { "dependencies" };
        let _ = writeln!(out, "\n{}", c.yellow(&format!("{total} unused {dep_word} in {hit} of {} {pkg_word}", packages.len())));
        let _ = writeln!(out, "{}", c.dim("false positive? add `# forge-unused: ignore` to its line, or list it in [package.metadata.forge.unused] ignored"));
    }
    print!("{out}");
    Ok(i32::from(total > 0))
}

/// Sparse index path (`1/a`, `2/ab`, `3/a/abc`, `se/rd/serde`), validated via `valid_crate_name`.
pub fn index_path(name: &str) -> Option<String> {
    if !valid_crate_name(name) {
        return None;
    }
    let n = name.to_ascii_lowercase();
    Some(match n.len() {
        1 => format!("1/{n}"),
        2 => format!("2/{n}"),
        3 => format!("3/{}/{n}", &n[..1]),
        _ => format!("{}/{}/{n}", &n[..2], &n[2..4]),
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Release {
    pub version: Version,
    pub yanked: bool,
}

pub fn parse_index(text: &str) -> Vec<Release> {
    let mut out: Vec<Release> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| {
            let v: Value = serde_json::from_str(l).ok()?;
            Some(Release { version: Version::parse(v.get("vers")?.as_str()?)?, yanked: v.get("yanked").and_then(Value::as_bool).unwrap_or(false) })
        })
        .collect();
    out.sort_by(|a, b| a.version.cmp(&b.version));
    out
}

/// Validates that a downloaded sparse index file is newline-terminated and every line is JSON with a string `vers`.
pub fn complete_index(text: &str) -> bool {
    text.ends_with('\n')
        && text.lines().filter(|l| !l.trim().is_empty()).all(|l| serde_json::from_str::<Value>(l).is_ok_and(|v| v.get("vers").is_some_and(Value::is_string)))
}

/// Parses Cargo's binary sparse index cache (cache version 3, index version 2).
pub fn parse_cargo_cache(data: &[u8]) -> Option<String> {
    if *data.first()? != 3 || u32::from_le_bytes(data.get(1..5)?.try_into().ok()?) != 2 {
        return None;
    }
    let mut parts = data.get(5..)?.split(|&b| b == 0);
    parts.next()?;
    let mut text = String::new();
    while let (Some(_vers), Some(line)) = (parts.next(), parts.next()) {
        if line.is_empty() {
            continue;
        }
        text.push_str(std::str::from_utf8(line).ok()?);
        text.push('\n');
    }
    (!text.is_empty()).then_some(text)
}

fn cargo_cache_files(name: &str) -> Vec<PathBuf> {
    let Some(rel) = index_path(name) else { return Vec::new() };
    fs::read_dir(cargo_home().join("registry/index"))
        .map(|d| d.flatten().filter(|e| is_crates_io_registry_dir(&e.file_name().to_string_lossy())).map(|e| e.path().join(".cache").join(&rel)).filter(|p| p.is_file()).collect())
        .unwrap_or_default()
}

fn forge_cache(name: &str) -> Option<PathBuf> {
    Some(crate::store::forge_home().join("index-cache").join(index_path(name)?))
}

fn cached_index(name: &str) -> Option<Vec<Release>> {
    let mtime = |p: &Path| fs::metadata(p).and_then(|m| m.modified()).ok();
    let mut candidates: Vec<(Option<std::time::SystemTime>, bool, PathBuf)> = Vec::new();
    if let Some(own) = forge_cache(name).filter(|p| p.is_file()) {
        candidates.push((mtime(&own), false, own));
    }
    candidates.extend(cargo_cache_files(name).into_iter().map(|p| (mtime(&p), true, p)));
    candidates.sort_by_key(|c| std::cmp::Reverse(c.0));
    candidates.into_iter().find_map(|(_, cargo, p)| {
        let data = fs::read(&p).ok()?;
        let text = if cargo { parse_cargo_cache(&data)? } else { String::from_utf8(data).ok()? };
        let r = parse_index(&text);
        (!r.is_empty()).then_some(r)
    })
}

fn index_base_url(configured: Option<String>) -> Result<String, String> {
    let base = configured.unwrap_or_else(|| "https://index.crates.io".into()).trim_end_matches('/').to_string();
    let scheme_ok = ["https://", "http://", "file://"].iter().any(|s| base.len() > s.len() && base.as_bytes()[..s.len()].eq_ignore_ascii_case(s.as_bytes()));
    if !scheme_ok || base.chars().any(|c| c.is_whitespace() || c.is_control() || matches!(c, '"' | '\'' | '\\')) {
        return Err(format!("invalid index URL {base:?} (FORGE_INDEX_URL must be an https, http or file URL)"));
    }
    Ok(base)
}

/// Builds `curl --parallel` argv with `-q` (skip `~/.curlrc`), per-transfer `--output`, `--write-out`, and `--` before URLs.
fn curl_args(base: &str, jobs: &[(PathBuf, String)]) -> Vec<std::ffi::OsString> {
    let mut args: Vec<std::ffi::OsString> = ["-q", "--silent", "--fail", "--location", "--compressed", "--max-time", "60", "--parallel", "--parallel-max", "16"]
        .into_iter()
        .map(std::ffi::OsString::from)
        .collect();
    let valid: Vec<(&PathBuf, String)> = jobs.iter().filter_map(|(out, n)| Some((out, index_path(n)?))).collect();
    for (out, _) in &valid {
        args.push("--output".into());
        args.push(out.as_os_str().to_owned());
    }
    args.extend(["--write-out".into(), "%{exitcode} %{filename_effective}\n".into(), "--".into()]);
    args.extend(valid.iter().map(|(_, rel)| format!("{base}/{rel}").into()));
    args
}

fn completed_transfer_path(line: &[u8]) -> Option<PathBuf> {
    let file = line.strip_suffix(b"\r").unwrap_or(line).strip_prefix(b"0 ")?;
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        Some(PathBuf::from(std::ffi::OsStr::from_bytes(file)))
    }
    #[cfg(not(unix))]
    {
        std::str::from_utf8(file).ok().map(PathBuf::from)
    }
}

fn fetch_index(names: &[String]) -> Result<(), String> {
    let names: Vec<&String> = names.iter().filter(|n| valid_crate_name(n)).collect();
    if names.is_empty() {
        return Ok(());
    }
    let base = index_base_url(std::env::var("FORGE_INDEX_URL").ok())?;
    let dir = crate::private_tmp::PrivateDir::new("index").map_err(|e| e.to_string())?;
    let jobs: Vec<(PathBuf, String)> = names.iter().enumerate().map(|(i, n)| (dir.path().join(format!("{i}")), n.to_string())).collect();
    let (mut failure, mut done) = (None, HashSet::new());
    for chunk in jobs.chunks(200) {
        let out = Command::new("curl").args(curl_args(&base, chunk)).stderr(std::process::Stdio::inherit()).output().map_err(|e| format!("curl: {e}"))?;
        if out.status.success() {
            done.extend(chunk.iter().map(|(tmp, _)| tmp.clone()));
        } else {
            failure = Some(out.status);
        }
        done.extend(out.stdout.split(|&b| b == b'\n').filter_map(completed_transfer_path));
    }
    let (mut fetched, mut stale) = (0, Vec::new());
    for (tmp, n) in &jobs {
        let text = fs::read_to_string(tmp).unwrap_or_default();
        if !done.contains(tmp) || !complete_index(&text) || parse_index(&text).is_empty() {
            stale.push(n.as_str());
            continue;
        }
        let Some(dest) = forge_cache(n) else { continue };
        if let Some(p) = dest.parent() {
            let _ = crate::store::create_private_dir_all(p);
        }
        let staged = dest.with_extension(format!("tmp-{}", std::process::id()));
        if fs::write(&staged, &text).is_ok() && fs::rename(&staged, &dest).is_err() {
            let _ = fs::remove_file(&staged);
        }
        fetched += 1;
    }
    match failure {
        Some(status) if fetched == 0 => Err(format!("could not reach {base} (curl exited with {status})")),
        _ => {
            if !stale.is_empty() {
                eprintln!("forge: could not refresh the index of {}: using what was cached", stale.join(", "));
            }
            Ok(())
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Outdated {
    pub name: String,
    pub project: Option<Version>,
    pub compat: Option<Version>,
    pub latest: Option<Version>,
}

impl Outdated {
    pub fn is_outdated(&self) -> bool {
        self.project.as_ref().is_some_and(|p| self.latest.as_ref().is_some_and(|l| l > p) || self.compat.as_ref().is_some_and(|c| c > p))
    }
}

pub fn classify(name: &str, project: Option<Version>, req: &VersionReq, releases: &[Release]) -> Outdated {
    let live = || releases.iter().filter(|r| !r.yanked).map(|r| &r.version);
    let compat = live().filter(|v| req.matches(v)).max().cloned();
    let latest = live().filter(|v| !v.is_pre()).max().or_else(|| live().max()).cloned();
    Outdated { name: name.to_string(), project, compat, latest }
}

fn locked_version(lock: &Lockfile, edges: &[Vec<usize>], owner: Option<usize>, package: &str, req: &VersionReq) -> Option<Version> {
    let unambiguous = |candidates: &mut dyn Iterator<Item = usize>| -> Option<Version> {
        let mut versions: Vec<Version> = candidates.filter(|&i| lock.packages[i].name == package && lock.packages[i].is_crates_io()).filter_map(|i| Version::parse(&lock.packages[i].version)).collect();
        versions.sort();
        versions.dedup();
        if versions.len() > 1 {
            versions.retain(|v| req.matches(v));
        }
        (versions.len() == 1).then(|| versions.remove(0))
    };
    match owner {
        Some(o) if edges[o].iter().any(|&i| lock.packages[i].name == package) => unambiguous(&mut edges[o].iter().copied()),
        _ => unambiguous(&mut (0..lock.packages.len())),
    }
}

#[derive(Default)]
struct OutdatedOpts {
    manifest: Option<PathBuf>,
    workspace: bool,
    root_only: bool,
    offline: bool,
    json: bool,
}

const OUTDATED_USAGE: &str = "usage: forge outdated [--manifest-path PATH] [--workspace] [--root-deps-only] [--offline] [--json]\n\n\
\x20 Compares the locked version of each crates.io dependency (Project) with the newest\n\
\x20 release its requirement accepts (Compat) and the newest stable release, or the newest\n\
\x20 pre-release if the crate has no stable release (Latest).\n\
\x20 --root-deps-only  leave out the transitive dependencies from Cargo.lock\n\
\x20 --offline         use the cached index only ($FORGE_HOME/index-cache, Cargo's cache)";

pub fn outdated_cmd(args: &[String]) -> i32 {
    let mut o = OutdatedOpts::default();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if let Some(p) = a.strip_prefix("--manifest-path=") {
            o.manifest = Some(p.into());
            continue;
        }
        match a.as_str() {
            "--manifest-path" => match it.next() {
                Some(p) => o.manifest = Some(p.into()),
                None => return usage_error(OUTDATED_USAGE, "--manifest-path needs a value"),
            },
            "--workspace" | "-w" => o.workspace = true,
            "--root-deps-only" | "-R" => o.root_only = true,
            "--offline" | "-o" => o.offline = true,
            "--json" => o.json = true,
            "-h" | "--help" => {
                println!("{OUTDATED_USAGE}");
                return 0;
            }
            _ => return usage_error(OUTDATED_USAGE, &format!("unknown option {a}")),
        }
    }
    outdated(&o).unwrap_or_else(|e| {
        eprintln!("forge outdated: {e}");
        2
    })
}

struct Row {
    package: Option<String>,
    kind: Option<Kind>,
    target: Option<String>,
    result: Outdated,
}

fn outdated(o: &OutdatedOpts) -> Result<i32, String> {
    let (ws, packages) = targets(o.manifest.as_deref(), o.workspace)?;
    let lock_dir = ws.as_ref().map(|w| w.manifest.clone()).unwrap_or_else(|| packages[0].manifest.clone());
    let lock = lock_dir.parent().map(|d| d.join("Cargo.lock")).and_then(|p| fs::read_to_string(p).ok()).map(|t| parse_lockfile(&t)).transpose()?;
    let local: HashSet<&str> = lock.iter().flat_map(|l| &l.packages).filter(|p| p.source.is_none()).map(|p| p.name.as_str()).collect();

    let mut names: BTreeSet<String> = packages.iter().flat_map(|p| p.deps.iter().filter(|d| d.source == Source::Registry).map(|d| d.package.clone())).collect();
    let lock_edges = lock.as_ref().map(|l| l.edges()).unwrap_or_default();
    let mut transitive = BTreeSet::new();
    if !o.root_only
        && let Some(l) = &lock
    {
        let selected: HashSet<&str> = packages.iter().map(|p| p.name.as_str()).collect();
        let mut stack: Vec<usize> = l.packages.iter().enumerate().filter(|(_, p)| p.source.is_none() && selected.contains(p.name.as_str())).map(|(i, _)| i).collect();
        let mut seen: HashSet<usize> = stack.iter().copied().collect();
        while let Some(i) = stack.pop() {
            for &d in &lock_edges[i] {
                if seen.insert(d) {
                    stack.push(d);
                }
            }
        }
        transitive.extend(seen.iter().map(|&i| &l.packages[i]).filter(|p| p.is_crates_io()).filter_map(|p| Some((p.name.clone(), Version::parse(&p.version)?))));
        names.extend(transitive.iter().map(|(n, _)| n.clone()));
    }
    let names: Vec<String> = names.into_iter().filter(|n| !local.contains(n.as_str())).collect();
    if !o.offline
        && !crate::front::offline_mode()
        && let Err(e) = fetch_index(&names)
    {
        eprintln!("forge outdated: warning: {e}; using the cached index");
    }
    let (mut index, mut missing) = (HashMap::new(), Vec::new());
    for n in &names {
        match cached_index(n) {
            Some(r) => {
                index.insert(n.as_str(), r);
            }
            None => missing.push(n.clone()),
        }
    }

    let mut rows = Vec::new();
    for p in &packages {
        let owner = lock.as_ref().and_then(|l| l.local_package(&p.name, p.version.as_deref()));
        let mut seen = HashSet::new();
        for d in p.deps.iter().filter(|d| d.source == Source::Registry) {
            if !seen.insert((d.key.clone(), d.package.clone(), d.kind, d.target.clone(), d.req.clone())) {
                continue;
            }
            let Some(releases) = index.get(d.package.as_str()) else { continue };
            let req = d.req.as_deref().and_then(VersionReq::parse).unwrap_or_else(|| VersionReq::parse("*").unwrap());
            let project = lock.as_ref().and_then(|l| locked_version(l, &lock_edges, owner, &d.package, &req));
            if let Some(version) = &project {
                transitive.remove(&(d.package.clone(), version.clone()));
            }
            let mut result = classify(&d.key, project, &req, releases);
            if lock.is_none() {
                result.project.clone_from(&result.compat);
            }
            rows.push(Row { package: Some(p.name.clone()), kind: Some(d.kind), target: d.target.clone(), result });
        }
    }
    for (name, v) in &transitive {
        let Some(releases) = index.get(name.as_str()) else { continue };
        let req = VersionReq::parse(&format!("^{v}")).unwrap_or_else(|| VersionReq::parse("*").unwrap());
        rows.push(Row { package: None, kind: None, target: None, result: classify(name, Some(v.clone()), &req, releases) });
    }

    let outdated_count = rows.iter().filter(|r| r.result.is_outdated()).count();
    let vs = |v: &Option<Version>| v.as_ref().map(ToString::to_string);
    if o.json {
        let out = json!({
            "dependencies": rows.iter().map(|r| json!({
                "name": r.result.name, "package": r.package, "kind": r.kind.map(Kind::label), "target": r.target,
                "transitive": r.package.is_none(), "project": vs(&r.result.project), "compat": vs(&r.result.compat),
                "latest": vs(&r.result.latest), "outdated": r.result.is_outdated(),
            })).collect::<Vec<_>>(),
            "outdated_count": outdated_count,
            "not_in_index": missing,
        });
        println!("{}", serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?);
        return Ok(0);
    }

    let (c, mut out) = (Paint::stdout(), String::new());
    if !missing.is_empty() {
        eprintln!("forge outdated: warning: no index data for {} (offline and not cached?)", missing.join(", "));
    }
    let shown: Vec<&Row> = rows.iter().filter(|r| r.result.is_outdated()).collect();
    if shown.is_empty() {
        let _ = writeln!(out, "{}", c.green(&format!("ok: all {} dependencies are up to date", rows.len())));
        print!("{out}");
        return Ok(0);
    }
    let cell = |v: &Option<Version>, project: &Option<Version>| match v {
        Some(v) if Some(v) != project.as_ref() => v.to_string(),
        _ => "---".to_string(),
    };
    let mut groups: Vec<(String, Vec<&Row>)> = Vec::new();
    for r in &shown {
        let title = r.package.clone().unwrap_or_else(|| "transitive dependencies (Cargo.lock)".into());
        match groups.iter_mut().find(|(t, _)| *t == title) {
            Some((_, g)) => g.push(r),
            None => groups.push((title, vec![r])),
        }
    }
    let w_name = shown.iter().map(|r| r.result.name.len()).max().unwrap_or(0).max(4);
    let w_ver = shown.iter().flat_map(|r| [&r.result.project, &r.result.compat, &r.result.latest]).map(|v| v.as_ref().map_or(3, |v| v.to_string().len())).max().unwrap_or(0).max(7);
    for (gi, (title, group)) in groups.iter().enumerate() {
        if gi > 0 {
            out.push('\n');
        }
        let _ = writeln!(out, "{}", c.bold(title));
        let _ = writeln!(out, "{}", c.dim(&format!("{:w_name$}  {:w_ver$}  {:w_ver$}  {:w_ver$}  Kind", "Name", "Project", "Compat", "Latest")));
        for r in group {
            let project = r.result.project.as_ref().map_or_else(|| "---".to_string(), ToString::to_string);
            let (compat, latest) = (cell(&r.result.compat, &r.result.project), cell(&r.result.latest, &r.result.project));
            let compat_c = if compat == "---" { c.dim(&compat) } else { c.green(&compat) };
            let latest_c = if latest == "---" { c.dim(&latest) } else if r.result.latest != r.result.compat { c.red(&latest) } else { c.yellow(&latest) };
            let kind = match (r.kind, &r.target) {
                (None, _) => "transitive".to_string(),
                (Some(k), None) => k.label().to_string(),
                (Some(k), Some(t)) => format!("{} ({t})", k.label()),
            };
            let _ = writeln!(
                out,
                "{}  {}  {}  {}  {}",
                pad(&r.result.name, r.result.name.len(), w_name),
                pad(&project, project.len(), w_ver),
                pad(&compat_c, compat.len(), w_ver),
                pad(&latest_c, latest.len(), w_ver),
                c.dim(&kind),
            );
        }
    }
    let _ = writeln!(out, "\n{}", c.yellow(&format!("{outdated_count} of {} dependencies can be updated (Compat: `forge update`; Latest: edit Cargo.toml)", rows.len())));
    print!("{out}");
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fx(crate::private_tmp::PrivateDir);
    impl Fx {
        fn new(name: &str, files: &[(&str, &str)]) -> Self {
            let fx = Self(crate::private_tmp::PrivateDir::new(name).unwrap());
            for &(rel, text) in files {
                fx.write(rel, text);
            }
            fx
        }
        fn path(&self) -> &Path {
            self.0.path()
        }
        fn write(&self, rel: &str, text: &str) {
            let p = self.path().join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, text).unwrap();
        }
        fn unused_keys(&self) -> Vec<String> {
            let pkg = load_package(&self.path().join("Cargo.toml"), None).unwrap();
            find_unused(&pkg).iter().map(|d| d.key.clone()).collect()
        }
    }

    fn names(src: &str) -> BTreeSet<String> {
        let mut m = HashMap::new();
        referenced_names(src, &mut m);
        m.into_keys().collect()
    }
    fn set(list: &[&str]) -> BTreeSet<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn referenced_names_comments_and_literals() {
        let src = r#"
use serde::Deserialize;
use anyhow;
use ::log as logging;
use {rand::Rng, regex::Regex};
extern crate libc;
#[tokio::main]
async fn main() {
    let _ = std::collections::HashMap::<u8, u8>::new();
    let _: Vec<u8> = itertools::repeat_n(0, 3).collect();
    <Vec<u8>>::new();
    foo.bar::<u8>();
    #[serde(with = "humantime_serde")]
    let _ = "not_a_crate here";
    once_cell :: sync::Lazy::new(|| 0);
}
"#;
        assert_eq!(names(src), set(&["anyhow", "humantime_serde", "itertools", "libc", "log", "once_cell", "rand", "regex", "serde", "std", "tokio"]));
        for (code, want) in [
            ("//! Keys.\n\nbitflags::bitflags! {}\n", &["bitflags"][..]),
            ("for _ in 0..num_cpus::get() {}\n", &["num_cpus"][..]),
            ("for _ in 0..=num_cpus::get() {}\n", &["num_cpus"][..]),
            ("foo.bar::baz();\n", &[][..]),
            ("foo\n::bar::baz();\n", &["foo"][..]),
            ("a::\n inner::f();\n", &["a"][..]),
            ("let a = br#\"<a href=\"http://x\">\"#; dep_b::f();\n", &["dep_b"][..]),
            ("let a = cr\"C:\\\"; let u = \"http://x\"; dep_c::f();\n", &["dep_c"][..]),
            ("let q = ['\\'','\"'];\nlet u = \"http://x\"; dep_q::f();\n", &["dep_q"][..]),
        ] {
            assert_eq!(names(code), set(want), "{code}");
        }
        let commented = "// uses fake_one::x\n/* fake_two::y /* nested */ fake_three::z */\n/// ```\n/// doc_crate::run();\n/// ```\n//! inner_doc::x\n/** block_doc::x */\nfn f() { let _ = '\"'; let _ = \"a // b\"; real::x(); }\n";
        let mut m = HashMap::new();
        referenced_names(commented, &mut m);
        assert_eq!(m.keys().cloned().collect::<BTreeSet<_>>(), set(&["block_doc", "doc_crate", "inner_doc", "real"]));
        assert_eq!(m["real"], 8);
        assert_eq!([skip_char(b"'\\''", 0), skip_char(b"'\\\\'", 0), skip_char(b"'\\n'", 0), skip_char(b"'x'", 0)], [4, 4, 4, 3]);
    }

    #[test]
    fn test_only_text_keeps_cfg_test_and_docs_with_literals() {
        let src = "/// doc_a::x\nfn f() { real_b::x(); }\n#[cfg(test)]\nmod t { fn g() { test_c::x(); } }\n#[cfg(not(test))]\nfn h() { not_test_d::x(); }\n#[cfg(all(test, unix))]\nuse test_e::Y;\nfn z() { after_f::x(); }\n";
        let t = test_only_text(src);
        assert_eq!((t.len(), t.lines().count(), names(&t)), (src.len(), src.lines().count(), set(&["doc_a", "test_c", "test_e"])));
        let lit = "#[cfg(test)]\nmod t {\n    const A: &str = r#\"a \" } mod nope;\"#;\n    const B: char = '\"';\n    fn g() { test_c::x(); }\n}\nfn after() { real_d::x(); }\n";
        let tl = test_only_text(lit);
        assert_eq!((tl.len(), names(&tl)), (lit.len(), set(&["test_c"])));
        for s in [
            "#[cfg(test)]\nmod t { fn g() -> char {'x'} }\nfn after() { real_after::x(); }\n",
            "#[cfg(test)]\nmod t { fn g() { let a = ['x']; } }\nfn after() { real_after::x(); }\n",
            "#[cfg(test)]\nmod t { fn g() { f('x'); } }\nfn after() { real_after::x(); }\n",
        ] {
            let out = test_only_text(s);
            assert!(out.len() == s.len() && names(&out).is_empty(), "{out}");
        }
    }

    #[test]
    fn unused_scopes_modules_and_targets() {
        let fx = Fx::new("unused-scope", &[
            ("Cargo.toml", "[package]\nname = \"scoped\"\nversion = \"0.1.0\"\n[dependencies]\nfx-only-build = \"1\"\nfx-lib = \"1\"\nfx-test-only = \"1\"\nfx-shared = \"1\"\n[dev-dependencies]\nfx-cfg-test = \"1\"\nfx-doc = \"1\"\nfx-dev-in-lib = \"1\"\nfx-shared = { version = \"1\", features = [\"x\"] }\nfx-example = \"1\"\n[build-dependencies]\nfx-cc = \"1\"\nfx-lib-in-build = \"1\"\n"),
            ("build.rs", "fn main() { fx_cc::Build::new(); fx_only_build::go(); }\n"),
            ("src/lib.rs", "//! ```\n//! fx_doc::run();\n//! ```\npub fn f() { fx_lib::x(); fx_dev_in_lib::x(); fx_lib_in_build::x(); fx_shared::x(); }\n#[cfg(test)]\nmod tests { use fx_cfg_test::Thing; #[test] fn t() { let _ = \"}\"; } }\n"),
            ("tests/it.rs", "use fx_test_only::*;\n"),
            ("examples/demo.rs", "fn main() { fx_example::run(); }\n"),
        ]);
        let pkg = load_package(&fx.path().join("Cargo.toml"), None).unwrap();
        assert_eq!(pkg.build_script, Some(fx.path().join("build.rs")));
        let got: Vec<String> = find_unused(&pkg).iter().map(|d| format!("{} {}", d.key, d.kind.label())).collect();
        assert_eq!(got, ["fx-only-build normal", "fx-test-only normal", "fx-dev-in-lib dev", "fx-lib-in-build build"]);

        // Table-driven file-module, cfg, doc-comment, inline-target, and bin-root scenarios (all deps used).
        let cases: &[(&str, &[(&str, &str)])] = &[
            ("cfg-files", &[
                ("Cargo.toml", "[package]\nname = \"p\"\nversion = \"0.1.0\"\n[dev-dependencies]\nfx-unit = \"1\"\nfx-nested = \"1\"\nfx-mod-rs = \"1\"\n"),
                ("src/lib.rs", "mod nested;\n#[cfg(test)]\nmod tests;\n"),
                ("src/tests.rs", "mod helpers;\n#[test]\nfn t() { fx_unit::x(); }\n"),
                ("src/tests/helpers.rs", "mod data;\n"), ("src/tests/helpers/data.rs", "fn d() { fx_nested::x(); }\n"),
                ("src/nested/mod.rs", "#[cfg(test)]\nmod tests;\n"), ("src/nested/tests.rs", "fn t() { fx_mod_rs::x(); }\n"),
            ]),
            ("cfg-normal", &[
                ("Cargo.toml", "[package]\nname = \"p\"\nversion = \"0.1.0\"\n[dependencies]\nfx-normal = \"1\"\n[dev-dependencies]\nfx-dev = \"1\"\n"),
                ("src/lib.rs", "#[cfg(test)]\nmod tests;\n"), ("src/tests.rs", "#[test]\nfn t() { fx_normal::x(); fx_dev::x(); }\n"),
            ]),
            ("cfg-bin", &[
                ("Cargo.toml", "[package]\nname = \"p\"\nversion = \"0.1.0\"\n[dev-dependencies]\nfx-direct = \"1\"\nfx-nested = \"1\"\nfx-bin-data = \"1\"\n"),
                ("src/bin/direct.rs", "#[cfg(test)]\nmod tests;\n"), ("src/bin/direct/tests.rs", "fn t() { fx_direct::x(); }\n"),
                ("src/bin/tool/main.rs", "#[cfg(test)]\nmod tests;\n"), ("src/bin/tool/tests.rs", "mod helpers;\nfn t() { fx_nested::x(); }\n"),
                ("src/bin/tool/tests/helpers.rs", "mod data;\n"), ("src/bin/tool/tests/helpers/data.rs", "fn d() { fx_bin_data::x(); }\n"),
            ]),
            ("both-cfg", &[
                ("Cargo.toml", "[package]\nname = \"p\"\nversion = \"0.1.0\"\n[dependencies]\nfx-both = \"1\"\nfx-unix = \"1\"\nfx-feat = \"1\"\n"),
                ("src/lib.rs", "#[cfg(test)]\nmod imp;\n#[cfg(not(test))]\nmod imp;\n#[cfg(any(test, unix))]\nmod a;\n#[cfg(any(test, feature = \"x\"))]\nmod b;\n"),
                ("src/imp.rs", "fn f() { fx_both::x(); }\n"), ("src/a.rs", "fn f() { fx_unix::x(); }\n"), ("src/b.rs", "fn f() { fx_feat::x(); }\n"),
            ]),
            ("inline-raw", &[
                ("Cargo.toml", "[package]\nname = \"p\"\nversion = \"0.1.0\"\n[dev-dependencies]\nfx-inline = \"1\"\nfx-raw = \"1\"\n"),
                ("src/lib.rs", "#[cfg(test)]\nmod outer { mod helper; }\n#[cfg(test)]\nmod r#foo;\n"),
                ("src/outer/helper.rs", "fn h() { fx_inline::x(); }\n"), ("src/foo.rs", "fn f() { fx_raw::x(); }\n"),
            ]),
            ("nested-cfg", &[
                ("Cargo.toml", "[package]\nname = \"p\"\nversion = \"0.1.0\"\n[dependencies]\nfx-never = \"1\"\nfx-never2 = \"1\"\n"),
                ("src/lib.rs", "#[cfg(test)]\nmod a { #[cfg(not(test))]\nmod b; }\n#[cfg(test)]\nmod c;\n"),
                ("src/a/b.rs", "fn f() { fx_never::x(); }\n"), ("src/c.rs", "#[cfg(not(test))]\nmod d;\n"), ("src/c/d.rs", "fn f() { fx_never2::x(); }\n"),
            ]),
            ("doc-mods", &[
                ("Cargo.toml", "[package]\nname = \"p\"\nversion = \"0.1.0\"\n[dependencies]\nfx-normal = \"1\"\n[dev-dependencies]\nfx-dev = \"1\"\n"),
                ("src/lib.rs", "/// mod tests;\n#[cfg(test)]\nmod tests;\n"),
                ("src/tests.rs", "/// ```\n/// mod ghost;\n/// ```\nfn t() { fx_dev::x(); }\n"), ("src/tests/ghost.rs", "fn f() { fx_normal::x(); }\n"),
            ]),
            ("inline-targets", &[
                ("Cargo.toml", "test = [{ name = \"it\", path = \"checks/it.rs\" }]\nbench = [{ name = \"perf\", path = \"perf/bench.rs\" }]\n[package]\nname = \"p\"\nversion = \"0.1.0\"\n[dev-dependencies]\nfx-inline = \"1\"\n"),
                ("src/lib.rs", "pub fn f() {}\n"), ("checks/it.rs", "fn t() { fx_inline::go(); }\n"), ("perf/bench.rs", "fn b() { fx_inline::go(); }\n"),
            ]),
        ];
        for &(name, files) in cases {
            let fx = Fx::new(&format!("unused-{name}"), files);
            assert!(fx.unused_keys().is_empty(), "{name}: {:?}", fx.unused_keys());
        }

        // Prefixed raw strings don't hide test modules, and nested main.rs/lib.rs aren't crate roots.
        let raw_fx = Fx::new("unused-prefixed-raw", &[
            ("Cargo.toml", "[package]\nname = \"p\"\nversion = \"0.1.0\"\n[dev-dependencies]\nfx-raw = \"1\"\n"),
            ("src/tests.rs", "fn t() { fx_raw::x(); }\n"),
        ]);
        for (prefix, ty) in [("br", "&[u8]"), ("cr", "&std::ffi::CStr"), ("r", "&str")] {
            let lib = format!("const S: {ty} = {prefix}#\"a \" // not a comment \"#;\n#[cfg(test)]\nmod tests;\n");
            raw_fx.write("src/lib.rs", &lib);
            assert!(strip_comments(&lib) == lib && raw_fx.unused_keys().is_empty(), "{prefix}");
        }
        let nested = Fx::new("unused-nested-roots", &[
            ("Cargo.toml", "[package]\nname = \"p\"\nversion = \"0.1.0\"\n[dev-dependencies]\nfx-main = \"1\"\nfx-lib = \"1\"\n"),
            ("src/lib.rs", "#[cfg(test)]\nmod foo;\n"), ("src/foo.rs", "mod lib;\nmod main;\n"),
            ("src/foo/main.rs", "#[test]\nfn t() { fx_main::x(); }\n"), ("src/foo/lib.rs", "#[test]\nfn t() { fx_lib::x(); }\n"),
        ]);
        let to = test_only_files(&["src/lib.rs", "src/foo.rs", "src/foo/main.rs", "src/foo/lib.rs"].map(|f| nested.path().join(f)), nested.path());
        assert!(to.contains(&nested.path().join("src/foo/main.rs")) && to.contains(&nested.path().join("src/foo/lib.rs")) && nested.unused_keys().is_empty());

        #[cfg(unix)]
        {
            let sym = Fx::new("unused-sym", &[
                ("pkg/Cargo.toml", "[package]\nname = \"pkg\"\nversion = \"0.1.0\"\n[dependencies]\nfx-linked = \"1\"\n"),
                ("pkg/src/lib.rs", "mod shared;\n"), ("shared/mod.rs", "pub fn f() { fx_linked::x(); }\n"),
            ]);
            std::os::unix::fs::symlink(sym.path().join("shared"), sym.path().join("pkg/src/shared")).unwrap();
            std::os::unix::fs::symlink(sym.path().join("pkg/src"), sym.path().join("pkg/src/loop")).unwrap();
            assert!(find_unused(&load_package(&sym.path().join("pkg/Cargo.toml"), None).unwrap()).is_empty());
        }
    }

    #[test]
    fn workspace_globs_excludes_and_inheritance() {
        let fx = Fx::new("ws-inherit", &[
            ("ws/Cargo.toml", "[workspace]\nmembers = [\"../member\", \"shared\"]\n[workspace.dependencies]\nshared = { path = \"shared\", version = \"1\" }\nplain = \"1\"\n[workspace.metadata.forge.unused]\nignored = [\"plain\"]\n"),
            ("ws/shared/Cargo.toml", "[package]\nname = \"shared\"\nversion = \"0.1.0\"\n"), ("ws/shared/src/lib.rs", ""),
            ("member/Cargo.toml", "[package]\nname = \"member\"\nversion = \"0.1.0\"\nworkspace = \"../ws\"\n[dependencies]\nshared = { workspace = true, version = \"9\", path = \"../elsewhere\" }\nplain = { workspace = true, git = \"https://example.com/plain.git\", package = \"other\" }\n"),
            ("member/src/lib.rs", "pub fn f() { shared::x(); }\n"),
        ]);
        let (ws, pkgs) = targets(Some(&fx.path().join("member/Cargo.toml").canonicalize().unwrap()), false).unwrap();
        assert_eq!((ws.unwrap().manifest, pkgs.len()), (fx.path().join("ws/Cargo.toml").canonicalize().unwrap(), 1));
        let shared = pkgs[0].deps.iter().find(|d| d.key == "shared").unwrap();
        let plain = pkgs[0].deps.iter().find(|d| d.key == "plain").unwrap();
        assert_eq!((shared.req.as_deref(), &shared.source, shared.path.as_deref().map(|p| p.canonicalize().unwrap())),
            (Some("1"), &Source::Path, Some(fx.path().join("ws/shared").canonicalize().unwrap())));
        assert_eq!((plain.package.as_str(), &plain.source, plain.req.as_deref()), ("plain", &Source::Registry, Some("1")));
        assert!(pkgs[0].ignored.contains("plain") && find_unused(&pkgs[0]).is_empty());

        let reg = Fx::new("explicit-reg", &[("Cargo.toml", "[package]\nname = \"app\"\nversion = \"0.1.0\"\n[dependencies]\nby-name = { version = \"1\", registry = \"crates-io\" }\nby-index = { version = \"1\", registry-index = \"https://github.com/rust-lang/crates.io-index\" }\nby-sparse = { version = \"1\", registry-index = \"sparse+https://index.crates.io/\" }\nmirror = { version = \"1\", registry = \"my-mirror\" }\nother = { version = \"1\", registry-index = \"https://example.com/index\" }\n")]);
        let rpkg = load_package(&reg.path().join("Cargo.toml"), None).unwrap();
        let src = |k: &str| rpkg.deps.iter().find(|d| d.key == k).unwrap().source.clone();
        assert_eq!([src("by-name"), src("by-index"), src("by-sparse"), src("mirror"), src("other")], [Source::Registry, Source::Registry, Source::Registry, Source::OtherRegistry, Source::OtherRegistry]);

        let g = Fx::new("glob-all", &[]);
        for d in ["crates/a", "crates/b", "crates/bb", "crates/c", "crates/[x]", "crates/sub/b1", "crates/sub/c1", "crates/deep/z/a2", "tools/x"] {
            g.write(&format!("{d}/Cargo.toml"), "[package]\nname = \"p\"\nversion = \"0.1.0\"\n");
        }
        let rel = |pat: &str| glob(g.path(), pat).into_iter().map(|p| p.strip_prefix(g.path()).unwrap().to_string_lossy().replace('\\', "/")).collect::<Vec<_>>();
        let mems = |pat: &str| { let mut v: Vec<String> = glob(g.path(), pat).into_iter().filter(|d| d.join("Cargo.toml").is_file()).map(|p| p.strip_prefix(g.path()).unwrap().to_string_lossy().replace('\\', "/")).collect(); v.sort(); v };
        assert_eq!(rel("crates/b?"), ["crates/bb"]);
        assert_eq!(rel("tools/x"), ["tools/x"]);
        assert_eq!(rel("crates/[ab]"), ["crates/a", "crates/b"]);
        assert_eq!(rel("crates/[a-c]"), ["crates/a", "crates/b", "crates/c"]);
        assert_eq!(rel("crates/[!a]"), ["crates/b", "crates/c"]);
        assert_eq!(rel("crates/[^a]"), ["crates/a"]);
        assert_eq!(rel("crates/[x]"), ["crates/[x]"]);
        assert_eq!(mems("crates/**/b*"), ["crates/b", "crates/bb", "crates/sub/b1"]);
        assert_eq!(mems("**/b*"), ["crates/b", "crates/bb", "crates/sub/b1"]);
        assert_eq!(mems("crates/**/**"), mems("crates/**"));
        assert_eq!(mems("crates/**/[ab]*"), ["crates/a", "crates/b", "crates/bb", "crates/deep/z/a2", "crates/sub/b1"]);
        assert_eq!(mems("crates/**/[!ab]*"), ["crates/[x]", "crates/c", "crates/sub/c1"]);
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(g.path().join("tools/x"), g.path().join("crates/linked")).unwrap();
            assert!(rel("crates/*").contains(&"crates/linked".to_string()));
        }

        let ex = Fx::new("exclude-test", &[("crates/a/Cargo.toml", "[package]\nname = \"a\"\nversion = \"0.1.0\"\n"), ("crates/b/Cargo.toml", "[package]\nname = \"b\"\nversion = \"0.1.0\"\n"), ("crates/bb/Cargo.toml", "[package]\nname = \"bb\"\nversion = \"0.1.0\"\n")]);
        let ws_mems = |toml: &str| { ex.write("Cargo.toml", toml); load_workspace(&ex.path().join("Cargo.toml"), true).unwrap().members.iter().map(|m| m.parent().unwrap().file_name().unwrap().to_string_lossy().into_owned()).collect::<Vec<_>>() };
        assert_eq!(ws_mems("[workspace]\nmembers = [\"crates/*\"]\nexclude = [\"crates/b*\"]\n"), ["a", "b", "bb"]);
        assert!(ws_mems("[workspace]\nmembers = [\"crates/*\"]\nexclude = [\"crates\"]\n").is_empty());
        assert_eq!(ws_mems("[workspace]\nmembers = [\"crates/*\"]\nexclude = [\"crates/b\"]\n"), ["a", "bb"]);
        assert_eq!(ws_mems("[workspace]\nmembers = [\"crates/a\"]\nexclude = [\"crates\"]\n"), ["a"]);
    }

    #[test]
    fn sparse_index_security_cache_and_classification() {
        assert_eq!(
            [index_path("a"), index_path("ab"), index_path("abc"), index_path("Serde_JSON")],
            [Some(String::from("1/a")), Some(String::from("2/ab")), Some(String::from("3/a/abc")), Some(String::from("se/rd/serde_json"))]
        );
        let (one, two) = (r#"{"name":"a","vers":"1.0.0","deps":[],"cksum":"x","features":{},"yanked":false}"#, r#"{"name":"a","vers":"2.0.0","deps":[],"cksum":"y","features":{},"yanked":false}"#);
        assert!(complete_index(&format!("{one}\n{two}\n")));
        assert!([format!("{one}\n{}", &two[..30]), format!("{one}\n{two}"), format!("{one}\n<html></html>\n"), format!("{one}\n{{\"name\":\"a\"}}\n")].iter().all(|s| !complete_index(s)));

        let crafted = ["", "..", "../../etc/passwd", "a/b", "x\"\noutput = \"/tmp/pwned", "foo bar", "-o", "a\\b", "caf\u{e9}"];
        assert!(crafted.iter().all(|&n| index_path(n).is_none() && forge_cache(n).is_none() && cargo_cache_files(n).is_empty()));
        let jobs: Vec<(PathBuf, String)> = ["serde"].iter().chain(crafted.iter()).enumerate().map(|(i, n)| (PathBuf::from(format!("/out/{i}")), n.to_string())).collect();
        let args: Vec<String> = curl_args("https://index.example", &jobs).iter().map(|a| a.to_string_lossy().into_owned()).collect();
        let dash = args.iter().position(|a| a == "--").unwrap();
        assert_eq!((args[0].as_str(), args.iter().filter(|a| *a == "--output").count()), ("-q", 1));
        assert_eq!(args[dash - 2..dash], ["--write-out", "%{exitcode} %{filename_effective}\n"]);
        assert_eq!(args[dash + 1..], ["https://index.example/se/rd/serde"]);
        assert!(!args.iter().any(|a| a.contains("pwned") || a.contains("passwd") || a.contains("--config")));

        assert_eq!((completed_transfer_path(b"0 /tmp/index/0"), completed_transfer_path(b"0 /tmp/index/0\r"), completed_transfer_path(b"22 /tmp/index/1")),
            (Some(PathBuf::from("/tmp/index/0")), Some(PathBuf::from("/tmp/index/0")), None));
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let raw = b"/tmp/dir-\xff/0";
            let mut line = b"0 ".to_vec();
            line.extend_from_slice(raw);
            assert_eq!(completed_transfer_path(&line), Some(PathBuf::from(std::ffi::OsStr::from_bytes(raw))));
        }

        assert_eq!(index_base_url(None).unwrap(), "https://index.crates.io");
        assert_eq!(index_base_url(Some("https://index.crates.io/".into())).unwrap(), "https://index.crates.io");
        assert!(index_base_url(Some("file:///tmp/index".into())).is_ok() && index_base_url(Some("https://example.com/caf\u{e9}".into())).is_ok());
        assert!(["ftp://x", "-K/etc/passwd", "https://x\"\nurl = \"y", "https://a b", "index.crates.io", "https:/\u{e9}"].iter().all(|&b| index_base_url(Some(b.into())).is_err()));

        let index = concat!(
            "{\"name\":\"rand\",\"vers\":\"0.8.4\",\"deps\":[],\"cksum\":\"x\",\"features\":{},\"yanked\":false}\n",
            "{\"name\":\"rand\",\"vers\":\"0.8.5\",\"deps\":[],\"cksum\":\"x\",\"features\":{},\"yanked\":false}\n",
            "{\"name\":\"rand\",\"vers\":\"0.8.6\",\"deps\":[],\"cksum\":\"x\",\"features\":{},\"yanked\":true}\n",
            "{\"name\":\"rand\",\"vers\":\"0.9.0\",\"deps\":[],\"cksum\":\"x\",\"features\":{},\"yanked\":false}\n",
            "{\"name\":\"rand\",\"vers\":\"0.9.1\",\"deps\":[],\"cksum\":\"x\",\"features\":{},\"yanked\":false}\n",
            "{\"name\":\"rand\",\"vers\":\"0.10.0-rc.1\",\"deps\":[],\"cksum\":\"x\",\"features\":{},\"yanked\":false}\n",
        );
        let r = parse_index(index);
        let (v, req) = (|s: &str| Some(Version::parse(s).unwrap()), |s: &str| VersionReq::parse(s).unwrap());
        assert!(r.len() == 6 && r[2].yanked);
        let c1 = classify("rand", v("0.8.4"), &req("0.8"), &r);
        let c2 = classify("rand", v("0.9.1"), &req("0.9"), &r);
        assert!(c1.is_outdated() && (c1.compat, c1.latest) == (v("0.8.5"), v("0.9.1")) && !c2.is_outdated() && (c2.compat, c2.latest) == (v("0.9.1"), v("0.9.1")));
        assert_eq!((classify("rand", v("0.10.0-rc.1"), &req("^0.10.0-rc.1"), &r).compat, classify("x", None, &req("*"), &parse_index("{\"vers\":\"1.0.0-alpha\"}\n")).latest), (v("0.10.0-rc.1"), v("1.0.0-alpha")));

        let mut cache = vec![3u8, 2, 0, 0, 0];
        cache.extend_from_slice(b"etag: \"abc\"\0");
        for line in index.lines().take(2) {
            cache.extend_from_slice(serde_json::from_str::<Value>(line).unwrap()["vers"].as_str().unwrap().as_bytes());
            cache.push(0);
            cache.extend_from_slice(line.as_bytes());
            cache.push(0);
        }
        assert_eq!(parse_index(&parse_cargo_cache(&cache).unwrap()).len(), 2);
        let (mut bad_v, mut bad_idx) = (cache.clone(), cache.clone());
        (bad_v[0], bad_idx[1]) = (4, 1);
        assert!(parse_cargo_cache(&[3, 2]).is_none() && parse_cargo_cache(&bad_v).is_none() && parse_cargo_cache(&bad_idx).is_none());

        const CRATES_IO: &str = "registry+https://github.com/rust-lang/crates.io-index";
        let lock = parse_lockfile(&format!(
            "version = 4\n[[package]]\nname = \"app\"\nversion = \"0.1.0\"\ndependencies = [\"foo 0.1.5\", \"foo 0.2.3\", \"bar\"]\n\
             [[package]]\nname = \"other\"\nversion = \"0.1.0\"\ndependencies = [\"bar 2.0.0\"]\n\
             [[package]]\nname = \"foo\"\nversion = \"0.1.5\"\nsource = \"{CRATES_IO}\"\n\
             [[package]]\nname = \"foo\"\nversion = \"0.2.3\"\nsource = \"{CRATES_IO}\"\n\
             [[package]]\nname = \"foo\"\nversion = \"0.2.9\"\nsource = \"{CRATES_IO}\"\n\
             [[package]]\nname = \"bar\"\nversion = \"1.0.0\"\nsource = \"{CRATES_IO}\"\n\
             [[package]]\nname = \"bar\"\nversion = \"2.0.0\"\nsource = \"{CRATES_IO}\"\n"
        )).unwrap();
        let edges = lock.edges();
        for (owner, name, r_str, want) in [
            (Some(0), "foo", "0.1", v("0.1.5")), (Some(0), "foo", "0.2", v("0.2.3")),
            (Some(0), "bar", "*", v("1.0.0")), (Some(1), "bar", "*", v("2.0.0")),
            (None, "bar", "*", None), (None, "bar", "1", v("1.0.0")), (None, "foo", "0.2", None),
        ] {
            assert_eq!(locked_version(&lock, &edges, owner, name, &req(r_str)), want, "{owner:?}/{name}/{r_str}");
        }
    }
}
