//! `forge audit`: RustSec security advisories, SPDX license auditing, and CycloneDX 1.5 / SPDX 2.3 SBOMs for `Cargo.lock`.
//! Clones/refreshes RustSec's advisory DB into `$FORGE_HOME/advisory-db` (hourly) unless `--db` or `--no-fetch` is given.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::fs;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use crate::semver::{Version, VersionReq};

const DB_URL: &str = "https://github.com/rustsec/advisory-db.git";
const REFRESH: Duration = Duration::from_secs(3600);

// ---------------------------------------------------------------- output

/// ANSI colors when stdout is a terminal and `NO_COLOR` is unset.
#[derive(Clone, Copy)]
pub struct Paint(pub bool);

impl Paint {
    pub fn stdout() -> Paint {
        Paint(std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty()))
    }

    pub fn paint(self, code: &str, s: &str) -> String {
        if self.0 { format!("\x1b[{code}m{s}\x1b[0m") } else { s.to_string() }
    }

    pub fn bold(self, s: &str) -> String { self.paint("1", s) }
    pub fn dim(self, s: &str) -> String { self.paint("2", s) }
    pub fn red(self, s: &str) -> String { self.paint("1;31", s) }
    pub fn yellow(self, s: &str) -> String { self.paint("33", s) }
    pub fn green(self, s: &str) -> String { self.paint("32", s) }
    pub fn cyan(self, s: &str) -> String { self.paint("36", s) }
}

/// Pads `colored` to `width` ASCII display columns using `plain_len`.
pub fn pad(colored: &str, plain_len: usize, width: usize) -> String {
    format!("{colored}{}", " ".repeat(width.saturating_sub(plain_len)))
}

pub fn cargo_home() -> PathBuf {
    crate::util::cargo_home(None).unwrap_or_else(|| std::env::temp_dir().join(".cargo"))
}

pub fn find_upwards(start: &Path, name: &str) -> Option<PathBuf> {
    start.ancestors().map(|d| d.join(name)).find(|p| p.is_file())
}

// ---------------------------------------------------------------- Cargo.lock

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LockPackage {
    pub name: String,
    pub version: String,
    pub source: Option<String>,
    pub checksum: Option<String>,
    pub dependencies: Vec<String>,
}

impl LockPackage {
    pub fn is_crates_io(&self) -> bool {
        self.source.as_deref().is_some_and(is_crates_io)
    }

    pub fn purl(&self) -> String {
        let mut p = format!("pkg:cargo/{}@{}", purl_escape(&self.name), purl_escape(&self.version));
        if let Some(src) = self.source.as_deref().filter(|s| !is_crates_io(s)) {
            if let Some(git) = src.strip_prefix("git+") {
                let url = git.split(['?', '#']).next().unwrap_or(git);
                let vcs = match git.rsplit_once('#').map(|(_, r)| r).filter(|r| !r.is_empty()) {
                    Some(rev) => format!("git+{url}@{rev}"),
                    None => format!("git+{url}"),
                };
                let _ = write!(p, "?vcs_url={}", purl_escape(&vcs));
            } else if let Some((_, reg)) = src.split_once('+') {
                let _ = write!(p, "?repository_url={}", purl_escape(reg));
            }
        }
        p
    }
}

pub fn is_crates_io(source: &str) -> bool {
    matches!(source, "registry+https://github.com/rust-lang/crates.io-index" | "sparse+https://index.crates.io/")
}

pub fn is_crates_io_registry_dir(name: &str) -> bool {
    name.starts_with("index.crates.io-") || name.starts_with("github.com-")
}

fn purl_escape(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || b".-_~".contains(&b) {
            out.push(b as char);
        } else {
            let _ = write!(out, "%{b:02X}");
        }
    }
    out
}

#[derive(Debug)]
pub struct Lockfile {
    pub version: u32,
    pub packages: Vec<LockPackage>,
}

/// Parses Cargo.lock v1 (including `[root]` and `[metadata]` checksums) through v4.
pub fn parse_lockfile(text: &str) -> Result<Lockfile, String> {
    let doc = toml_edit::Document::parse(text).map_err(|e| e.to_string())?;
    let root = doc.as_table();
    let explicit = root.get("version").and_then(|v| v.as_integer());
    let metadata = root.get("metadata").and_then(|m| m.as_table_like());
    let root_package = root.get("root").and_then(|p| p.as_table());
    let list = root.get("package").and_then(|p| p.as_array_of_tables());
    let mut packages = Vec::new();
    for t in root_package.into_iter().chain(list.into_iter().flatten()) {
        let s = |k: &str| t.get(k).and_then(|v| v.as_str()).map(str::to_string);
        let (Some(name), Some(version)) = (s("name"), s("version")) else {
            return Err("a lockfile package without a name or version".into());
        };
        let dependencies = t.get("dependencies").and_then(|d| d.as_array()).map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect()).unwrap_or_default();
        packages.push(LockPackage { checksum: s("checksum"), source: s("source"), name, version, dependencies });
    }
    if let Some(meta) = metadata {
        for (key, value) in meta.iter() {
            let Some(rest) = key.strip_prefix("checksum ") else { continue };
            let Some(hash) = value.as_str().filter(|h| *h != "<none>") else { continue };
            let mut parts = rest.splitn(3, ' ');
            let (Some(name), Some(version)) = (parts.next(), parts.next()) else { continue };
            let source = parts.next().map(|s| s.trim_start_matches('(').trim_end_matches(')'));
            if let Some(p) = packages.iter_mut().find(|p| p.name == name && p.version == version && p.source.as_deref() == source) {
                p.checksum = Some(hash.to_string());
            }
        }
    }
    let version = match explicit {
        Some(v) => v as u32,
        None if root_package.is_some()
            || metadata.is_some_and(|m| m.iter().any(|(k, _)| k.starts_with("checksum ")))
            || packages.iter().any(|p| p.dependencies.iter().any(|d| d.contains(" ("))) =>
        {
            1
        }
        None => 2,
    };
    Ok(Lockfile { version, packages })
}

impl Lockfile {
    fn resolve(&self, entry: &str) -> Option<usize> {
        let mut parts = entry.splitn(3, ' ');
        let name = parts.next()?;
        let version = parts.next();
        let source = match parts.next() {
            Some(s) => Some(s.strip_prefix('(')?.strip_suffix(')')?),
            None => None,
        };
        let matches_source = |p: &LockPackage| match (source, p.source.as_deref()) {
            (None, _) => true,
            (Some(wanted), Some(locked)) => {
                // Cargo omits `#<rev>` on git dependency refs but includes it in package `source`.
                locked == wanted || (wanted.starts_with("git+") && locked.split_once('#').is_some_and(|(url, _)| url == wanted))
            }
            _ => false,
        };
        self.packages.iter().position(|p| p.name == name && version.is_none_or(|v| p.version == v) && matches_source(p))
    }

    pub fn edges(&self) -> Vec<Vec<usize>> {
        self.packages.iter().map(|p| p.dependencies.iter().filter_map(|d| self.resolve(d)).collect()).collect()
    }

    /// Shortest chain from package `i` up to a root package with no parents.
    pub fn path_to_root(&self, i: usize, edges: &[Vec<usize>]) -> Vec<usize> {
        let mut parents = vec![Vec::new(); self.packages.len()];
        for (from, deps) in edges.iter().enumerate() {
            for &to in deps {
                parents[to].push(from);
            }
        }
        let (mut prev, mut seen) = (vec![usize::MAX; self.packages.len()], vec![false; self.packages.len()]);
        let mut queue = VecDeque::from([i]);
        seen[i] = true;
        while let Some(n) = queue.pop_front() {
            if parents[n].is_empty() {
                let mut chain = vec![n];
                while let Some(&last) = chain.last().filter(|&&l| prev[l] != usize::MAX) {
                    chain.push(prev[last]);
                }
                chain.reverse();
                return chain;
            }
            for &p in &parents[n] {
                if !seen[p] {
                    seen[p] = true;
                    prev[p] = n;
                    queue.push_back(p);
                }
            }
        }
        vec![i]
    }

    pub fn local_package(&self, name: &str, version: Option<&str>) -> Option<usize> {
        let local: Vec<usize> = self.packages.iter().enumerate().filter(|(_, p)| p.source.is_none() && p.name == name).map(|(i, _)| i).collect();
        match local.as_slice() {
            [i] => Some(*i),
            _ => local.into_iter().find(|&i| version == Some(self.packages[i].version.as_str())),
        }
    }
}

// ---------------------------------------------------------------- advisories

#[derive(Debug, Clone)]
pub struct Advisory {
    pub id: String,
    pub package: String,
    pub title: String,
    pub date: String,
    pub url: Option<String>,
    pub aliases: Vec<String>,
    pub cvss: Option<String>,
    pub informational: Option<String>,
    pub withdrawn: bool,
    pub patched: Vec<VersionReq>,
    pub unaffected: Vec<VersionReq>,
}

impl Advisory {
    pub fn affects(&self, v: &Version) -> bool {
        !self.withdrawn && !self.patched.iter().chain(&self.unaffected).any(|r| r.rustsec_contains(v))
    }
}

/// Extracts fenced ```` ```toml ```` front matter (only closing on a fence-only line) and trailing Markdown.
fn markdown_front_matter(text: &str) -> Result<(&str, &str), String> {
    let (mut offset, mut start) = (0, None);
    for line in text.split_inclusive('\n') {
        let end = offset + line.len();
        let bare = line.trim_end_matches(['\n', '\r']).trim_end();
        match start {
            None if bare.trim_start() == "```toml" => start = Some(end),
            None if !bare.trim().is_empty() => return Err("the file does not start with a ```toml front matter block".into()),
            Some(s) if bare.trim_start() == "```" => return Ok((&text[s..offset], &text[end..])),
            _ => {}
        }
        offset = end;
    }
    Err(if start.is_some() { "unterminated ```toml front matter (no closing ``` line)".into() } else { "no ```toml front matter".into() })
}

pub fn parse_advisory(text: &str, markdown: bool) -> Result<Advisory, String> {
    let (toml, body) = if markdown { markdown_front_matter(text)? } else { (text, "") };
    let doc = toml_edit::Document::parse(toml).map_err(|e| e.to_string())?;
    let adv = doc.get("advisory").and_then(|a| a.as_table_like()).ok_or("no [advisory] table")?;
    let s = |k: &str| adv.get(k).and_then(|v| v.as_str()).map(str::to_string);
    let list = |t: Option<&dyn toml_edit::TableLike>, k: &str| -> Vec<String> {
        t.and_then(|t| t.get(k)).and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect()).unwrap_or_default()
    };
    let versions = doc.get("versions").and_then(|v| v.as_table_like());
    let reqs = |k: &str| -> Result<Vec<VersionReq>, String> {
        list(versions, k).iter().map(|r| VersionReq::parse(r).ok_or_else(|| format!("bad version range {r:?}"))).collect()
    };
    let title = body.lines().find_map(|l| l.trim().strip_prefix("# ")).map(|t| t.trim().to_string()).or_else(|| s("title")).unwrap_or_default();
    let withdrawn = adv.get("withdrawn").and_then(|v| v.as_value()).is_some_and(|v| match v {
        toml_edit::Value::Datetime(_) => true,
        toml_edit::Value::String(s) => !s.value().trim().is_empty(),
        toml_edit::Value::Boolean(b) => *b.value(),
        _ => false,
    });
    Ok(Advisory {
        id: s("id").ok_or("no advisory id")?,
        package: s("package").ok_or("no advisory package")?,
        title,
        date: s("date").unwrap_or_default(),
        url: s("url"),
        aliases: list(Some(adv), "aliases"),
        cvss: s("cvss"),
        informational: s("informational"),
        withdrawn,
        patched: reqs("patched")?,
        unaffected: reqs("unaffected")?,
    })
}

pub struct Database {
    pub advisories: Vec<Advisory>,
    pub errors: Vec<String>,
}

/// Loads all crate advisories under `<dir>/crates/<name>/`.
pub fn load_database(dir: &Path) -> Result<Database, String> {
    let crates = dir.join("crates");
    let entries = fs::read_dir(&crates).map_err(|e| format!("{}: {e} (not a RustSec advisory database?)", crates.display()))?;
    let mut db = Database { advisories: Vec::new(), errors: Vec::new() };
    let mut files = Vec::new();
    for entry in entries {
        let Ok(entry) = entry.inspect_err(|e| db.errors.push(format!("{}: {e}", crates.display()))) else { continue };
        if !entry.file_type().is_ok_and(|t| t.is_dir()) {
            continue;
        }
        match fs::read_dir(entry.path()) {
            Ok(inner) => {
                for e in inner {
                    match e {
                        Ok(e) => files.push(e.path()),
                        Err(e) => db.errors.push(format!("{}: {e}", entry.path().display())),
                    }
                }
            }
            Err(e) => db.errors.push(format!("{}: {e}", entry.path().display())),
        }
    }
    files.sort();
    for path in files {
        let Some(markdown) = (match path.extension().and_then(|e| e.to_str()) {
            Some("md") => Some(true),
            Some("toml") => Some(false),
            _ => None,
        }) else {
            continue;
        };
        match fs::read_to_string(&path).map_err(|e| e.to_string()).and_then(|t| parse_advisory(&t, markdown)) {
            Ok(a) => db.advisories.push(a),
            Err(e) => db.errors.push(format!("{}: {e}", path.display())),
        }
    }
    Ok(db)
}

/// Shallowly clones or refreshes the advisory database in `dir` (at most hourly).
pub fn fetch_database(dir: &Path, url: &str) -> Result<(), String> {
    // Reject option-like or control-character URLs even with `--`.
    if url.is_empty() || url.starts_with('-') || url.chars().any(char::is_control) {
        return Err(format!("invalid advisory database URL {url:?}"));
    }
    let git = |args: &[&str], cwd: Option<&Path>| -> Result<(), String> {
        let mut cmd = Command::new("git");
        if let Some(d) = cwd {
            cmd.arg("-C").arg(d);
        }
        let out = cmd.args(args).env("GIT_TERMINAL_PROMPT", "0").output().map_err(|e| format!("git: {e}"))?;
        if out.status.success() { Ok(()) } else { Err(format!("git {}: {}", args.join(" "), String::from_utf8_lossy(&out.stderr).trim())) }
    };
    let stamp = dir.join(".git/forge-fetched");
    if dir.join(".git").is_dir() {
        if fs::metadata(&stamp).and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).is_some_and(|age| age < REFRESH) {
            return Ok(());
        }
        git(&["fetch", "--quiet", "--depth", "1", "--", url, "HEAD"], Some(dir))?;
        git(&["reset", "--quiet", "--hard", "FETCH_HEAD"], Some(dir))?;
    } else {
        if dir.exists() {
            return Err(format!("{} exists but is not a git checkout", dir.display()));
        }
        let parent = dir.parent().ok_or("advisory db path has no parent")?;
        fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        let tmp = parent.join(format!(".advisory-db.tmp-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let tmp_str = tmp.to_str().ok_or("non-UTF-8 path")?;
        if let Err(e) = git(&["clone", "--quiet", "--depth", "1", "--", url, tmp_str], None) {
            let _ = fs::remove_dir_all(&tmp);
            return Err(e);
        }
        fs::rename(&tmp, dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let _ = fs::write(&stamp, b"");
    Ok(())
}

// ---------------------------------------------------------------- CVSS

/// CVSS v3.x base score (`None` for v4.0 or malformed vectors).
pub fn cvss3_score(vector: &str) -> Option<f64> {
    let mut parts = vector.split('/');
    if !matches!(parts.next()?, "CVSS:3.0" | "CVSS:3.1") {
        return None;
    }
    let mut metrics = HashMap::new();
    for part in parts {
        let (name, value) = part.split_once(':')?;
        if metrics.insert(name, value).is_some() {
            return None;
        }
    }
    let m = |k: &str| metrics.get(k).copied();
    let changed = match m("S")? { "U" => false, "C" => true, _ => return None };
    let av = match m("AV")? { "N" => 0.85, "A" => 0.62, "L" => 0.55, "P" => 0.2, _ => return None };
    let ac = match m("AC")? { "L" => 0.77, "H" => 0.44, _ => return None };
    let pr = match (m("PR")?, changed) {
        ("N", _) => 0.85, ("L", false) => 0.62, ("L", true) => 0.68, ("H", false) => 0.27, ("H", true) => 0.5, _ => return None,
    };
    let ui = match m("UI")? { "N" => 0.85, "R" => 0.62, _ => return None };
    let cia = |k: &str| match m(k)? { "H" => Some(0.56), "L" => Some(0.22), "N" => Some(0.0), _ => None };
    let iss = 1.0 - (1.0 - cia("C")?) * (1.0 - cia("I")?) * (1.0 - cia("A")?);
    let impact = if changed { 7.52 * (iss - 0.029) - 3.25 * (iss - 0.02f64).powi(15) } else { 6.42 * iss };
    if impact <= 0.0 {
        return Some(0.0);
    }
    let exploitability = 8.22 * av * ac * pr * ui;
    let raw = if changed { (1.08 * (impact + exploitability)).min(10.0) } else { (impact + exploitability).min(10.0) };
    // CVSS 3.1 Roundup: smallest one-decimal value >= raw.
    let int = (raw * 100_000.0).round() as i64;
    Some(if int % 10_000 == 0 { int as f64 / 100_000.0 } else { ((int / 10_000) + 1) as f64 / 10.0 })
}

pub fn severity(score: Option<f64>) -> &'static str {
    match score {
        None => "unknown",
        Some(0.0) => "none",
        Some(s) if s < 4.0 => "low",
        Some(s) if s < 7.0 => "medium",
        Some(s) if s < 9.0 => "high",
        Some(_) => "critical",
    }
}

// ---------------------------------------------------------------- licenses

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum LicenseKind {
    Permissive,
    WeakCopyleft,
    Unknown,
    Copyleft,
}

impl LicenseKind {
    fn label(self) -> &'static str {
        match self {
            LicenseKind::Permissive => "permissive",
            LicenseKind::WeakCopyleft => "weak copyleft",
            LicenseKind::Unknown => "unknown",
            LicenseKind::Copyleft => "copyleft",
        }
    }
}

const PERMISSIVE: &[&str] = &[
    "MIT", "MIT-0", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "BSD-3-Clause-Clear", "0BSD", "ISC", "Zlib", "Unlicense", "CC0-1.0", "BSL-1.0", "Unicode-DFS-2016", "Unicode-3.0",
    "CDLA-Permissive-2.0", "BlueOak-1.0.0", "NCSA", "Python-2.0", "PSF-2.0", "X11", "curl", "OpenSSL", "WTFPL", "Apache-1.1", "PostgreSQL", "MIT-CMU", "bzip2-1.0.6", "libpng-2.0",
    "Zlib-acknowledgement", "UPL-1.0", "CC-BY-4.0", "CC-BY-3.0", "Artistic-2.0", "BSD-1-Clause", "BSD-2-Clause-Patent", "BSD-3-Clause-LBNL", "Apache-1.0", "MIT-Modern-Variant",
    "Unicode-DFS-2015", "ICU", "MS-PL", "Beerware", "FSFAP", "HPND", "JSON", "Libpng", "OpenSSL-standalone", "SSLeay-standalone", "W3C", "Xnet", "ZPL-2.1", "AFL-3.0", "ECL-2.0",
];
const WEAK_COPYLEFT: &[&str] = &[
    "MPL-1.0", "MPL-1.1", "MPL-2.0", "MPL-2.0-no-copyleft-exception", "LGPL-2.0", "LGPL-2.1", "LGPL-3.0", "LGPL-2.0+", "LGPL-2.1+", "LGPL-3.0+", "LGPL-2.0-only", "LGPL-2.0-or-later",
    "LGPL-2.1-only", "LGPL-2.1-or-later", "LGPL-3.0-only", "LGPL-3.0-or-later", "EPL-1.0", "EPL-2.0", "CDDL-1.0", "CDDL-1.1", "CC-BY-SA-3.0", "CC-BY-SA-4.0", "OFL-1.1", "MS-RL",
    "CECILL-C", "CPL-1.0",
];
const COPYLEFT: &[&str] = &[
    "GPL-1.0", "GPL-2.0", "GPL-3.0", "GPL-1.0+", "GPL-2.0+", "GPL-3.0+", "GPL-1.0-only", "GPL-1.0-or-later", "GPL-2.0-only", "GPL-2.0-or-later", "GPL-3.0-only", "GPL-3.0-or-later",
    "AGPL-1.0", "AGPL-3.0", "AGPL-1.0-only", "AGPL-1.0-or-later", "AGPL-3.0-only", "AGPL-3.0-or-later", "SSPL-1.0", "EUPL-1.0", "EUPL-1.1", "EUPL-1.2", "OSL-1.0", "OSL-2.0",
    "OSL-2.1", "OSL-3.0", "CPAL-1.0", "CECILL-2.1", "RPL-1.5", "Sleepycat",
];
const EXCEPTIONS: &[&str] = &[
    "LLVM-exception", "Classpath-exception-2.0", "GCC-exception-2.0", "GCC-exception-3.1", "Autoconf-exception-2.0", "Autoconf-exception-3.0", "Bison-exception-2.2", "Font-exception-2.0",
    "OpenJDK-assembly-exception-1.0", "Qt-GPL-exception-1.0", "Qt-LGPL-exception-1.1", "u-boot-exception-2.0", "Linux-syscall-note", "WxWindows-exception-3.1", "GPL-3.0-linking-exception",
    "LGPL-3.0-linking-exception", "Swift-exception", "Universal-FOSS-exception-1.0", "eCos-exception-2.0", "freertos-exception-2.0", "mif-exception", "OCaml-LGPL-linking-exception",
];

fn find_ci<'a>(list: &[&'a str], id: &str) -> Option<&'a str> {
    list.iter().copied().find(|k| k.eq_ignore_ascii_case(id))
}

fn is_idstring(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-')
}

fn is_license_ref(s: &str) -> bool {
    let s = match s.split_once(':') {
        Some((doc, rest)) => match doc.strip_prefix("DocumentRef-") {
            Some(d) if is_idstring(d) => rest,
            _ => return false,
        },
        None => s,
    };
    s.strip_prefix("LicenseRef-").is_some_and(is_idstring)
}

fn license_term(token: &str) -> Option<(LicenseKind, Option<String>)> {
    if is_license_ref(token) {
        return Some((LicenseKind::Unknown, Some(token.to_string())));
    }
    if token.contains(':') || token.get(..11).is_some_and(|p| p.eq_ignore_ascii_case("LicenseRef-")) || token.get(..12).is_some_and(|p| p.eq_ignore_ascii_case("DocumentRef-")) {
        return None;
    }
    let (id, plus) = token.strip_suffix('+').map_or((token, ""), |id| (id, "+"));
    if !is_idstring(id) {
        return None;
    }
    let lookup = |list: &[&str]| find_ci(list, token).map(str::to_string).or_else(|| find_ci(list, id).map(|k| format!("{k}{plus}")));
    Some(if let Some(k) = lookup(PERMISSIVE) {
        (LicenseKind::Permissive, Some(k))
    } else if let Some(k) = lookup(WEAK_COPYLEFT) {
        (LicenseKind::WeakCopyleft, Some(k))
    } else if let Some(k) = lookup(COPYLEFT) {
        (LicenseKind::Copyleft, Some(k))
    } else if ["GPL-", "AGPL-", "SSPL-", "EUPL-", "OSL-", "CPAL-"].iter().any(|p| id.len() > p.len() && id[..p.len()].eq_ignore_ascii_case(p)) {
        (LicenseKind::Copyleft, None)
    } else {
        (LicenseKind::Unknown, None)
    })
}

struct Spdx {
    kind: LicenseKind,
    normalized: Option<String>,
}

const MAX_SPDX_DEPTH: usize = 64;

/// Parses SPDX 2.3 license expressions (including legacy `/` as `OR`).
fn parse_spdx(expr: &str) -> Option<Spdx> {
    let spaced = expr.replace('(', " ( ").replace(')', " ) ").replace('/', " OR ");
    let tokens: Vec<&str> = spaced.split_whitespace().collect();
    if tokens.is_empty() {
        return None;
    }
    // Bound recursion depth against crafted manifests with deep `(((` chains.
    let mut depth = 0usize;
    for &t in &tokens {
        depth = match t { "(" => depth + 1, ")" => depth.saturating_sub(1), _ => depth };
        if depth > MAX_SPDX_DEPTH {
            return None;
        }
    }
    let is_op = |w: &str| ["AND", "OR", "WITH"].iter().any(|op| w.eq_ignore_ascii_case(op));
    type Node = (LicenseKind, Option<String>, bool); // (kind, normalized, is_or)
    fn or(t: &[&str], i: &mut usize, is_op: &dyn Fn(&str) -> bool) -> Option<Node> {
        let mut parts = vec![and(t, i, is_op)?];
        while t.get(*i).is_some_and(|w| w.eq_ignore_ascii_case("OR")) {
            *i += 1;
            parts.push(and(t, i, is_op)?);
        }
        if parts.len() == 1 {
            return parts.pop();
        }
        let kind = parts.iter().map(|p| p.0).min()?;
        let text: Option<Vec<String>> = parts.into_iter().map(|p| p.1).collect();
        Some((kind, text.map(|t| t.join(" OR ")), true))
    }
    fn and(t: &[&str], i: &mut usize, is_op: &dyn Fn(&str) -> bool) -> Option<Node> {
        let mut parts = vec![atom(t, i, is_op)?];
        while t.get(*i).is_some_and(|w| w.eq_ignore_ascii_case("AND")) {
            *i += 1;
            parts.push(atom(t, i, is_op)?);
        }
        if parts.len() == 1 {
            return parts.pop();
        }
        let kind = parts.iter().map(|p| p.0).max()?;
        let text: Option<Vec<String>> = parts.into_iter().map(|(_, n, is_or)| n.map(|s| if is_or { format!("({s})") } else { s })).collect();
        Some((kind, text.map(|t| t.join(" AND ")), false))
    }
    fn atom(t: &[&str], i: &mut usize, is_op: &dyn Fn(&str) -> bool) -> Option<Node> {
        let w = *t.get(*i)?;
        *i += 1;
        if w == "(" {
            let node = or(t, i, is_op)?;
            (t.get(*i) == Some(&")")).then_some(())?;
            *i += 1;
            return Some(node);
        }
        if w == ")" || is_op(w) {
            return None;
        }
        let (k, mut n) = license_term(w)?;
        if t.get(*i).is_some_and(|w| w.eq_ignore_ascii_case("WITH")) {
            let exception = *t.get(*i + 1)?;
            if is_op(exception) || !is_idstring(exception) {
                return None;
            }
            *i += 2;
            n = n.zip(find_ci(EXCEPTIONS, exception)).map(|(l, e)| format!("{l} WITH {e}"));
        }
        Some((k, n, false))
    }
    let mut i = 0;
    let (kind, normalized, _) = or(&tokens, &mut i, &is_op)?;
    (i == tokens.len()).then_some(Spdx { kind, normalized })
}

pub fn classify_license(expr: &str) -> Option<LicenseKind> {
    parse_spdx(expr).map(|s| s.kind)
}

pub fn spdx_expression(expr: &str) -> Option<String> {
    parse_spdx(expr)?.normalized
}

pub type PackageKey = (String, String, Option<String>);

pub fn package_key(p: &LockPackage) -> PackageKey {
    (p.name.clone(), p.version.clone(), p.source.clone())
}

/// Validates crates.io crate names (ASCII letter + up to 63 alphanumerics/`_`/`-`) before URL/path use.
pub fn valid_crate_name(name: &str) -> bool {
    name.len() <= 64 && name.bytes().next().is_some_and(|b| b.is_ascii_alphabetic()) && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

#[derive(Clone, Debug, Default)]
pub struct PackageMeta {
    pub license: Option<String>,
    pub license_file: bool,
    pub description: Option<String>,
    pub repository: Option<String>,
}

fn package_meta(dir: &Path) -> Option<(String, Option<String>, PackageMeta)> {
    let read = |dir: &Path| dir.join("Cargo.toml").is_file().then(|| crate::front::read_manifest(dir)).flatten();
    let doc = read(dir)?;
    let pkg = doc.get("package")?.as_table_like()?;
    let name = pkg.get("name")?.as_str()?.to_string();
    let workspace = std::cell::LazyCell::new(|| {
        let parents = dir.ancestors().skip(1).filter_map(|p| Some((p, Cow::Owned(read(p)?))));
        for (dir, doc) in std::iter::once((dir, Cow::Borrowed(&doc))).chain(parents) {
            if doc.contains_key("workspace") {
                return Some(doc);
            }
            if let Some(path) = doc.get("package").and_then(|p| p.get("workspace")).and_then(|v| v.as_str()) {
                return read(&dir.join(path)).map(Cow::Owned);
            }
        }
        None
    });
    let field = |key: &str| -> Option<String> {
        let item = pkg.get(key)?;
        if item.get("workspace").and_then(|v| v.as_bool()) == Some(true) {
            workspace.as_ref()?.get("workspace")?.get("package")?.get(key)?.as_str().map(str::to_string)
        } else {
            item.as_str().map(str::to_string)
        }
    };
    let version = if pkg.contains_key("version") { field("version") } else { Some("0.0.0".to_string()) };
    Some((
        name,
        version,
        PackageMeta { license: field("license"), license_file: pkg.get("license-file").is_some(), description: field("description"), repository: field("repository") },
    ))
}

fn local_packages(root: &Path) -> HashMap<PackageKey, Option<PackageMeta>> {
    let mut found = HashMap::new();
    let mut stack = vec![(root.to_path_buf(), 0)];
    while let Some((dir, depth)) = stack.pop() {
        if let Some((name, Some(version), meta)) = package_meta(&dir) {
            // Ambiguous duplicate local (name, version) pairs are cleared rather than guessed.
            found.entry((name, version, None)).and_modify(|m| *m = None).or_insert(Some(meta));
        }
        if depth >= 6 {
            continue;
        }
        let Ok(entries) = fs::read_dir(&dir) else { continue };
        for e in entries.flatten() {
            let name = e.file_name();
            let name = name.to_string_lossy();
            if !name.starts_with('.') && !matches!(name.as_ref(), "target" | "node_modules") && e.file_type().is_ok_and(|t| t.is_dir()) {
                stack.push((e.path(), depth + 1));
            }
        }
    }
    found
}

pub fn package_metas(lock: &Lockfile, root: &Path) -> HashMap<PackageKey, PackageMeta> {
    let local = local_packages(root);
    let registries: Vec<PathBuf> = fs::read_dir(cargo_home().join("registry/src")).map(|d| d.flatten().map(|e| e.path()).collect()).unwrap_or_default();
    let mut out = HashMap::new();
    for p in &lock.packages {
        let key = package_key(p);
        let meta = match &p.source {
            None => local.get(&key).cloned().flatten(),
            Some(src) if is_crates_io(src) && valid_crate_name(&p.name) && Version::parse(&p.version).is_some() => registries
                .iter()
                .filter(|r| r.file_name().is_some_and(|n| is_crates_io_registry_dir(&n.to_string_lossy())))
                .map(|r| r.join(format!("{}-{}", p.name, p.version)))
                .find_map(|dir| package_meta(&dir).map(|(_, _, meta)| meta)),
            Some(_) => None,
        };
        if let Some(meta) = meta {
            out.insert(key, meta);
        }
    }
    out
}

// ---------------------------------------------------------------- SBOM

/// Formats Unix seconds as `YYYY-MM-DDTHH:MM:SSZ` (Howard Hinnant's civil_from_days).
pub fn rfc3339(secs: u64) -> String {
    let (days, rem) = ((secs / 86400) as i64, secs % 86400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

fn sbom_time() -> String {
    let secs = std::env::var("SOURCE_DATE_EPOCH")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0));
    rfc3339(secs)
}

/// Deterministic RFC 9562 v8 UUID derived from the lockfile contents.
fn content_uuid(seed: &[u8]) -> String {
    let mut h = crate::sha256::Sha256::new();
    h.update(b"forge-sbom\0");
    h.update(seed);
    let mut b = h.finish();
    b[6] = (b[6] & 0x0f) | 0x80;
    b[8] = (b[8] & 0x3f) | 0x80;
    let x = crate::sha256::hex(&b[..16]);
    format!("{}-{}-{}-{}-{}", &x[0..8], &x[8..12], &x[12..16], &x[16..20], &x[20..32])
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SbomFormat {
    CycloneDx,
    Spdx,
}

fn sbom_order(lock: &Lockfile, root: Option<usize>) -> Vec<usize> {
    let mut order: Vec<usize> = (0..lock.packages.len()).collect();
    order.sort_by_key(|&i| {
        let p = &lock.packages[i];
        (Some(i) != root, p.source.is_some(), p.name.clone(), Version::parse(&p.version))
    });
    order
}

pub fn sbom(format: SbomFormat, lock: &Lockfile, lock_text: &str, metas: &HashMap<PackageKey, PackageMeta>, root: Option<usize>) -> Value {
    let edges = lock.edges();
    let order = sbom_order(lock, root);
    let mut refs = vec![String::new(); lock.packages.len()];
    let mut used = HashSet::new();
    for &i in &order {
        let base = lock.packages[i].purl();
        let (mut r, mut n) = (base.clone(), 1);
        while !used.insert(r.clone()) {
            n += 1;
            r = format!("{base}#{n}");
        }
        refs[i] = r;
    }
    let meta = |i: usize| metas.get(&package_key(&lock.packages[i]));
    let dl_url = |p: &LockPackage| format!("https://crates.io/api/v1/crates/{}/{}/download", p.name, p.version);
    let uuid = content_uuid(lock_text.as_bytes());
    let tool_version = env!("CARGO_PKG_VERSION");
    match format {
        SbomFormat::CycloneDx => {
            let component = |i: usize, kind: &str| {
                let p = &lock.packages[i];
                let mut c = json!({ "type": kind, "bom-ref": refs[i], "name": p.name, "version": p.version, "purl": p.purl() });
                if let Some(sum) = &p.checksum {
                    c["hashes"] = json!([{ "alg": "SHA-256", "content": sum }]);
                }
                let mut ext = Vec::new();
                if let Some(m) = meta(i) {
                    if let Some(raw) = m.license.as_deref() {
                        c["licenses"] = match spdx_expression(raw) {
                            Some(expr) => json!([{ "expression": expr }]),
                            None => json!([{ "license": { "name": raw.trim() } }]),
                        };
                    }
                    if let Some(d) = &m.description {
                        c["description"] = json!(d.trim());
                    }
                    if let Some(r) = &m.repository {
                        ext.push(json!({ "type": "vcs", "url": r }));
                    }
                }
                if p.is_crates_io() {
                    ext.push(json!({ "type": "distribution", "url": dl_url(p) }));
                }
                if !ext.is_empty() {
                    c["externalReferences"] = Value::Array(ext);
                }
                c
            };
            let mut metadata = json!({
                "timestamp": sbom_time(),
                "tools": { "components": [{ "type": "application", "name": "forge", "version": tool_version }] },
            });
            if let Some(r) = root {
                metadata["component"] = component(r, "application");
            }
            let components: Vec<Value> = order.iter().copied().filter(|&i| Some(i) != root).map(|i| component(i, "library")).collect();
            let dependencies: Vec<Value> = order
                .iter()
                .map(|&i| {
                    let mut deps: Vec<&String> = edges[i].iter().map(|&d| &refs[d]).collect();
                    deps.sort();
                    deps.dedup();
                    json!({ "ref": refs[i], "dependsOn": deps })
                })
                .collect();
            json!({
                "$schema": "http://cyclonedx.org/schema/bom-1.5.schema.json",
                "bomFormat": "CycloneDX",
                "specVersion": "1.5",
                "serialNumber": format!("urn:uuid:{uuid}"),
                "version": 1,
                "metadata": metadata,
                "components": components,
                "dependencies": dependencies,
            })
        }
        SbomFormat::Spdx => {
            let clean = |s: &str| s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '.' { c } else { '-' }).collect::<String>();
            let ids: Vec<String> = (0..lock.packages.len()).map(|i| {
                let p = &lock.packages[i];
                format!("SPDXRef-Package-{}-{}-{i}", clean(&p.name), clean(&p.version))
            }).collect();
            let packages: Vec<Value> = order
                .iter()
                .map(|&i| {
                    let p = &lock.packages[i];
                    let declared = meta(i).and_then(|m| m.license.as_deref()).and_then(spdx_expression).filter(|e| !e.contains(':')).unwrap_or_else(|| "NOASSERTION".into());
                    let download = if p.is_crates_io() { dl_url(p) } else { "NOASSERTION".into() };
                    let mut pkg = json!({
                        "SPDXID": ids[i],
                        "name": p.name,
                        "versionInfo": p.version,
                        "downloadLocation": download,
                        "filesAnalyzed": false,
                        "licenseConcluded": "NOASSERTION",
                        "licenseDeclared": declared,
                        "copyrightText": "NOASSERTION",
                        "externalRefs": [{ "referenceCategory": "PACKAGE-MANAGER", "referenceType": "purl", "referenceLocator": p.purl() }],
                    });
                    if let Some(sum) = &p.checksum {
                        pkg["checksums"] = json!([{ "algorithm": "SHA256", "checksumValue": sum }]);
                    }
                    if let Some(d) = meta(i).and_then(|m| m.description.as_deref()) {
                        pkg["summary"] = json!(d.trim());
                    }
                    pkg
                })
                .collect();
            let described: Vec<usize> = match root {
                Some(r) => vec![r],
                None => order.iter().copied().filter(|&i| lock.packages[i].source.is_none()).collect(),
            };
            let mut relationships: Vec<Value> = described.iter().map(|&i| json!({ "spdxElementId": "SPDXRef-DOCUMENT", "relationshipType": "DESCRIBES", "relatedSpdxElement": ids[i] })).collect();
            for &i in &order {
                let mut deps = edges[i].clone();
                deps.sort_by_key(|&d| &ids[d]);
                deps.dedup();
                for d in deps {
                    relationships.push(json!({ "spdxElementId": ids[i], "relationshipType": "DEPENDS_ON", "relatedSpdxElement": ids[d] }));
                }
            }
            // Define every `LicenseRef-` used (SPDX 2.3 clause 10).
            let mut license_refs: Vec<&str> = packages.iter().filter_map(|p| p["licenseDeclared"].as_str()).flat_map(|e| e.split([' ', '(', ')'])).filter(|t| t.starts_with("LicenseRef-")).collect();
            license_refs.sort_unstable();
            license_refs.dedup();
            let extracted: Vec<Value> = license_refs.iter().map(|id| json!({ "licenseId": id, "extractedText": "NOASSERTION" })).collect();
            let name = root.map(|r| lock.packages[r].name.clone()).unwrap_or_else(|| "cargo-workspace".into());
            let mut doc = json!({
                "spdxVersion": "SPDX-2.3",
                "dataLicense": "CC0-1.0",
                "SPDXID": "SPDXRef-DOCUMENT",
                "name": name,
                "documentNamespace": format!("https://spdx.org/spdxdocs/forge-{name}-{uuid}"),
                "creationInfo": { "created": sbom_time(), "creators": [format!("Tool: forge-{tool_version}")] },
                "packages": packages,
                "relationships": relationships,
            });
            if !extracted.is_empty() {
                doc["hasExtractedLicensingInfos"] = json!(extracted);
            }
            doc
        }
    }
}

// ---------------------------------------------------------------- command

#[derive(Default)]
struct Opts {
    lockfile: Option<PathBuf>,
    db: Option<PathBuf>,
    no_fetch: bool,
    ignore: Vec<String>,
    deny_warnings: bool,
    licenses: bool,
    sbom: Option<SbomFormat>,
    sbom_out: Option<PathBuf>,
    json: bool,
}

const USAGE: &str = "usage: forge audit [--lockfile PATH] [--db PATH] [--no-fetch] [--ignore ID]...\n\
\x20                  [--deny-warnings] [--licenses] [--sbom cyclonedx|spdx] [--sbom-out PATH] [--json]\n\n\
\x20 Checks Cargo.lock against the RustSec advisory database (cloned into\n\
\x20 $FORGE_HOME/advisory-db; --db reads another copy, --no-fetch stays offline).\n\
\x20 --licenses      also report missing, unknown and copyleft licenses\n\
\x20 --sbom FORMAT   print a CycloneDX 1.5 or SPDX 2.3 JSON SBOM (no audit),\n\
\x20                 or write it to --sbom-out and audit as well\n\
\x20 exit status: 1 when vulnerabilities (or, with --deny-warnings, warnings) are found";

fn parse_opts(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts::default();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let (flag, inline) = match a.split_once('=') {
            Some((f, v)) if f.starts_with("--") => (f, Some(v.to_string())),
            _ => (a.as_str(), None),
        };
        if inline.is_some() && matches!(flag, "--no-fetch" | "-n" | "--deny-warnings" | "-D" | "--licenses" | "--json" | "-h" | "--help") {
            return Err(format!("{flag} does not take a value"));
        }
        let mut value = || inline.clone().or_else(|| it.next().cloned()).ok_or_else(|| format!("{flag} needs a value"));
        match flag {
            "--lockfile" | "-f" => o.lockfile = Some(value()?.into()),
            "--db" | "-d" => o.db = Some(value()?.into()),
            "--no-fetch" | "-n" => o.no_fetch = true,
            "--ignore" => o.ignore.push(value()?),
            "--deny-warnings" | "-D" => o.deny_warnings = true,
            "--licenses" => o.licenses = true,
            "--sbom" => {
                o.sbom = Some(match value()?.to_ascii_lowercase().as_str() {
                    "cyclonedx" | "cdx" => SbomFormat::CycloneDx,
                    "spdx" => SbomFormat::Spdx,
                    other => return Err(format!("unknown SBOM format {other:?} (cyclonedx or spdx)")),
                })
            }
            "--sbom-out" => o.sbom_out = Some(value()?.into()),
            "--json" => o.json = true,
            "-h" | "--help" => return Err(String::new()),
            _ => return Err(format!("unknown option {a}")),
        }
    }
    if o.sbom_out.is_some() && o.sbom.is_none() {
        o.sbom = Some(SbomFormat::CycloneDx);
    }
    Ok(o)
}

fn config_ignores(root: &Path) -> Vec<String> {
    let Ok(text) = fs::read_to_string(root.join(".cargo/audit.toml")) else { return Vec::new() };
    let Ok(doc) = toml_edit::Document::parse(text) else { return Vec::new() };
    doc.get("advisories")
        .and_then(|a| a.get("ignore"))
        .and_then(|i| i.as_array())
        .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
        .unwrap_or_default()
}

struct Finding<'a> {
    advisory: &'a Advisory,
    package: usize,
    score: Option<f64>,
    path: Vec<usize>,
}

struct LicenseIssue {
    package: usize,
    license: Option<String>,
    kind: &'static str,
}

pub fn run(args: &[String]) -> i32 {
    let o = match parse_opts(args) {
        Ok(o) => o,
        Err(e) if e.is_empty() => {
            println!("{USAGE}");
            return 0;
        }
        Err(e) => {
            eprintln!("forge audit: {e}\n{USAGE}");
            return 2;
        }
    };
    match audit(&o) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("forge audit: {e}");
            2
        }
    }
}

fn audit(o: &Opts) -> Result<i32, String> {
    let lock_path = match &o.lockfile {
        Some(p) => p.clone(),
        None => {
            let cwd = std::env::current_dir().map_err(|e| e.to_string())?;
            find_upwards(&cwd, "Cargo.lock").ok_or("no Cargo.lock here or in a parent directory (run `forge generate-lockfile`)")?
        }
    };
    let lock_text = fs::read_to_string(&lock_path).map_err(|e| format!("{}: {e}", lock_path.display()))?;
    let lock = parse_lockfile(&lock_text).map_err(|e| format!("{}: {e}", lock_path.display()))?;
    let root = lock_path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new(".")).to_path_buf();
    let metas = if o.licenses || o.sbom.is_some() { package_metas(&lock, &root) } else { HashMap::new() };

    if let Some(format) = o.sbom {
        let root_package = package_meta(&root).and_then(|(name, version, _)| lock.local_package(&name, version.as_deref()));
        let doc = sbom(format, &lock, &lock_text, &metas, root_package);
        let text = serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())? + "\n";
        match &o.sbom_out {
            Some(out) => {
                fs::write(out, text).map_err(|e| format!("{}: {e}", out.display()))?;
                if !o.json {
                    eprintln!("forge audit: wrote {} SBOM for {} packages to {}", if format == SbomFormat::Spdx { "SPDX 2.3" } else { "CycloneDX 1.5" }, lock.packages.len(), out.display());
                }
            }
            None => {
                print!("{text}");
                return Ok(0);
            }
        }
    }

    let db_dir = o.db.clone().unwrap_or_else(|| crate::store::forge_home().join("advisory-db"));
    if !o.no_fetch && !crate::front::offline_mode() && (o.db.is_none() || !db_dir.exists()) {
        if o.db.is_none() && let Some(home) = db_dir.parent() {
            let _ = crate::store::create_private_dir_all(home);
        }
        let url = std::env::var("FORGE_ADVISORY_DB_URL").unwrap_or_else(|_| DB_URL.to_string());
        if let Err(e) = fetch_database(&db_dir, &url) {
            if db_dir.join("crates").is_dir() {
                eprintln!("forge audit: warning: could not refresh the advisory database ({e}); using the cached copy");
            } else {
                return Err(format!("could not fetch the advisory database: {e}"));
            }
        }
    }
    let db = load_database(&db_dir)?;
    if !db.errors.is_empty() {
        // Never pass silently when any advisory failed to parse.
        let shown: Vec<&str> = db.errors.iter().take(5).map(String::as_str).collect();
        let more = if db.errors.len() > shown.len() { format!("\n  ... and {} more", db.errors.len() - shown.len()) } else { String::new() };
        return Err(format!(
            "{} advisory {} in {} could not be read or parsed; the audit would be incomplete:\n  {}{more}",
            db.errors.len(),
            if db.errors.len() == 1 { "file" } else { "files" },
            db_dir.display(),
            shown.join("\n  ")
        ));
    }

    let mut ignore: HashSet<String> = o.ignore.iter().cloned().collect();
    ignore.extend(config_ignores(&root));
    let mut by_name: HashMap<&str, Vec<&Advisory>> = HashMap::new();
    for a in &db.advisories {
        by_name.entry(a.package.as_str()).or_default().push(a);
    }
    let edges = lock.edges();
    let (mut vulns, mut warnings, mut ignored) = (Vec::new(), Vec::new(), Vec::new());
    for (i, p) in lock.packages.iter().enumerate() {
        if !p.is_crates_io() {
            continue;
        }
        let Some(v) = Version::parse(&p.version) else { continue };
        for &a in by_name.get(p.name.as_str()).into_iter().flatten() {
            if !a.affects(&v) {
                continue;
            }
            let f = Finding { advisory: a, package: i, score: a.cvss.as_deref().and_then(cvss3_score), path: lock.path_to_root(i, &edges) };
            if ignore.contains(&a.id) || a.aliases.iter().any(|al| ignore.contains(al)) {
                ignored.push(f);
            } else if a.informational.is_some() {
                warnings.push(f);
            } else {
                vulns.push(f);
            }
        }
    }
    vulns.sort_by_key(|f| (std::cmp::Reverse((f.score.unwrap_or(-1.0) * 10.0) as i64), f.advisory.id.clone()));
    warnings.sort_by_key(|f| (f.advisory.informational.clone(), f.advisory.id.clone()));

    let mut license_issues = Vec::new();
    if o.licenses {
        for (i, p) in lock.packages.iter().enumerate() {
            let meta = metas.get(&package_key(p));
            let issue = match meta {
                None => Some("not downloaded"),
                Some(m) => match m.license.as_deref() {
                    None if m.license_file => Some("license file only"),
                    None => Some("missing"),
                    Some(expr) => match classify_license(expr) {
                        None => Some("invalid expression"),
                        Some(LicenseKind::Permissive) => None,
                        Some(k) => Some(k.label()),
                    },
                },
            };
            if let Some(kind) = issue {
                license_issues.push(LicenseIssue { package: i, license: meta.and_then(|m| m.license.clone()), kind });
            }
        }
    }

    let failed = !vulns.is_empty() || (o.deny_warnings && (!warnings.is_empty() || !license_issues.is_empty()));
    if o.json {
        let finding = |f: &Finding| {
            let (p, a) = (&lock.packages[f.package], f.advisory);
            json!({
                "id": a.id, "package": p.name, "version": p.version, "title": a.title, "date": a.date, "url": a.url,
                "aliases": a.aliases, "cvss": a.cvss, "score": f.score, "severity": severity(f.score), "informational": a.informational,
                "patched": a.patched.iter().map(|r| r.as_str()).collect::<Vec<_>>(),
                "unaffected": a.unaffected.iter().map(|r| r.as_str()).collect::<Vec<_>>(),
                "dependency_path": f.path.iter().map(|&i| format!("{} {}", lock.packages[i].name, lock.packages[i].version)).collect::<Vec<_>>(),
            })
        };
        let mut out = json!({
            "lockfile": { "path": lock_path.display().to_string(), "version": lock.version, "dependency_count": lock.packages.len() },
            "database": { "path": db_dir.display().to_string(), "advisory_count": db.advisories.len(), "errors": db.errors.len() },
            "vulnerabilities": { "found": !vulns.is_empty(), "count": vulns.len(), "list": vulns.iter().map(finding).collect::<Vec<_>>() },
            "warnings": warnings.iter().map(finding).collect::<Vec<_>>(),
            "ignored": ignored.iter().map(finding).collect::<Vec<_>>(),
        });
        if o.licenses {
            out["licenses"] = license_issues
                .iter()
                .map(|l| json!({ "package": lock.packages[l.package].name, "version": lock.packages[l.package].version, "license": l.license, "issue": l.kind }))
                .collect();
        }
        println!("{}", serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?);
        return Ok(i32::from(failed));
    }

    let c = Paint::stdout();
    let mut out = String::new();
    let _ = writeln!(out, "{} {} packages in {} against {} advisories ({})\n", c.bold("Scanning"), lock.packages.len(), lock_path.display(), db.advisories.len(), db_dir.display());
    let show = |out: &mut String, f: &Finding, label: String, label_len: usize| {
        let (p, a) = (&lock.packages[f.package], f.advisory);
        let _ = writeln!(out, "{} {}  {} {}  {}", pad(&label, label_len, 12), c.bold(&a.id), c.cyan(&p.name), p.version, a.title);
        let mut detail = Vec::new();
        if let Some(s) = f.score {
            detail.push(format!("CVSS {s:.1}"));
        }
        if !a.aliases.is_empty() {
            detail.push(a.aliases.join(", "));
        }
        detail.push(if a.patched.is_empty() { "no patched version".into() } else { format!("patched: {}", a.patched.iter().map(|r| r.as_str()).collect::<Vec<_>>().join(" | ")) });
        if !a.date.is_empty() {
            detail.push(a.date.clone());
        }
        let _ = writeln!(out, "{}{}", " ".repeat(13), c.dim(&detail.join(" · ")));
        let url = a.url.clone().unwrap_or_else(|| format!("https://rustsec.org/advisories/{}", a.id));
        let _ = writeln!(out, "{}{}", " ".repeat(13), c.dim(&url));
        if f.path.len() > 1 {
            let chain: Vec<String> = f.path.iter().map(|&i| format!("{} {}", lock.packages[i].name, lock.packages[i].version)).collect();
            let _ = writeln!(out, "{}{}", " ".repeat(13), c.dim(&format!("via {}", chain.join(" ← "))));
        }
    };
    for f in &vulns {
        let sev = severity(f.score).to_ascii_uppercase();
        let label = match severity(f.score) {
            "critical" | "high" => c.red(&sev),
            "medium" => c.yellow(&sev),
            _ => c.bold(&sev),
        };
        show(&mut out, f, label, sev.len());
    }
    for f in &warnings {
        let kind = f.advisory.informational.clone().unwrap_or_default();
        show(&mut out, f, c.yellow(&kind), kind.len());
    }
    if o.licenses {
        if !license_issues.is_empty() && (!vulns.is_empty() || !warnings.is_empty()) {
            out.push('\n');
        }
        let width = license_issues.iter().map(|l| lock.packages[l.package].name.len() + lock.packages[l.package].version.len() + 1).max().unwrap_or(0);
        for l in &license_issues {
            let p = &lock.packages[l.package];
            let label = match l.kind {
                "copyleft" | "missing" | "invalid expression" => c.red(l.kind),
                _ => c.yellow(l.kind),
            };
            let who = format!("{} {}", p.name, p.version);
            let _ = writeln!(out, "{} {}  {}", pad("license", 7, 12), pad(&who, who.len(), width), pad(&label, l.kind.len(), 18) + &c.dim(l.license.as_deref().unwrap_or("")));
        }
    }
    if !vulns.is_empty() || !warnings.is_empty() || !license_issues.is_empty() {
        out.push('\n');
    }
    let plural = |n: usize, s: &str, p: &str| format!("{n} {}", if n == 1 { s } else { p });
    let mut summary = vec![plural(vulns.len(), "vulnerability", "vulnerabilities"), plural(warnings.len(), "warning", "warnings")];
    if !ignored.is_empty() {
        summary.push(format!("{} ignored", ignored.len()));
    }
    if o.licenses {
        summary.push(format!("{} license {}", license_issues.len(), if license_issues.len() == 1 { "issue" } else { "issues" }));
    }
    let summary = summary.join(", ");
    let line = if failed {
        c.red(&format!("error: {summary}"))
    } else if vulns.is_empty() && warnings.is_empty() && license_issues.is_empty() {
        c.green(&format!("ok: {summary}"))
    } else {
        c.yellow(&format!("warning: {summary}"))
    };
    let _ = writeln!(out, "{line}");
    print!("{out}");
    Ok(i32::from(failed))
}

#[cfg(test)]
mod tests {
    use super::*;

    const CRATES_IO: &str = "registry+https://github.com/rust-lang/crates.io-index";
    const LOCK_V4: &str = "version = 4\n[[package]]\nname = \"app\"\nversion = \"0.1.0\"\ndependencies = [\"smallvec\", \"time 0.1.45\"]\n[[package]]\nname = \"smallvec\"\nversion = \"1.6.0\"\nsource = \"registry+https://github.com/rust-lang/crates.io-index\"\nchecksum = \"aa\"\n[[package]]\nname = \"time\"\nversion = \"0.1.45\"\nsource = \"registry+https://github.com/rust-lang/crates.io-index\"\nchecksum = \"bb\"\n[[package]]\nname = \"time\"\nversion = \"0.3.36\"\nsource = \"registry+https://github.com/rust-lang/crates.io-index\"\nchecksum = \"cc\"\n";
    const LOCK_V1: &str = "[[package]]\nname = \"app\"\nversion = \"0.1.0\"\ndependencies = [\"libc 0.2.40 (registry+https://github.com/rust-lang/crates.io-index)\"]\n[[package]]\nname = \"libc\"\nversion = \"0.2.40\"\nsource = \"registry+https://github.com/rust-lang/crates.io-index\"\n[metadata]\n\"checksum libc 0.2.40 (registry+https://github.com/rust-lang/crates.io-index)\" = \"6fd41f331ac7c5b8ac259b8bf82c75c0fb2e469bbf37d2becbba9a6a2221965b\"\n";
    const ADVISORY: &str = "```toml\n[advisory]\nid = \"RUSTSEC-2021-0003\"\npackage = \"smallvec\"\ndate = \"2021-01-08\"\nurl = \"https://github.com/servo/rust-smallvec/issues/252\"\ncategories = [\"memory-corruption\"]\naliases = [\"CVE-2021-25900\", \"GHSA-43w2-9j62-hq99\"]\ncvss = \"CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H\"\n[versions]\npatched = [\">= 0.6.14, < 1.0.0\", \">= 1.6.1\"]\nunaffected = [\"< 0.6.3\"]\n```\n\n# Buffer overflow in SmallVec::insert_many\n";

    fn pkg(name: &str, version: &str, source: Option<&str>) -> LockPackage {
        LockPackage { name: name.into(), version: version.into(), source: source.map(String::from), checksum: None, dependencies: vec![] }
    }

    fn metas() -> HashMap<PackageKey, PackageMeta> {
        HashMap::from([
            (("smallvec".into(), "1.6.0".into(), Some(CRATES_IO.into())), PackageMeta { license: Some("MIT/Apache-2.0".into()), ..Default::default() }),
            (("time".into(), "0.1.45".into(), Some("registry+https://example.com/index".into())), PackageMeta { license: Some("GPL-3.0-only".into()), ..Default::default() }),
        ])
    }

    #[test]
    fn lockfile_parsing_versions_edges_and_purls() {
        let l4 = parse_lockfile(LOCK_V4).unwrap();
        let e4 = l4.edges();
        assert_eq!((l4.version, l4.packages.len(), l4.packages[1].checksum.as_deref(), l4.packages[1].is_crates_io(), l4.packages[0].is_crates_io()), (4, 4, Some("aa"), true, false));
        assert_eq!((e4[0].as_slice(), l4.path_to_root(2, &e4), l4.path_to_root(0, &e4)), (&[1, 2][..], vec![2, 0], vec![0]));

        let l1 = parse_lockfile(LOCK_V1).unwrap();
        let e1 = l1.edges();
        assert_eq!((l1.version, l1.packages[1].checksum.as_deref(), e1[0].as_slice()), (1, Some("6fd41f331ac7c5b8ac259b8bf82c75c0fb2e469bbf37d2becbba9a6a2221965b"), &[1][..]));
        let rv1 = parse_lockfile(&LOCK_V1.replacen("[[package]]", "[root]", 1)).unwrap();
        let er = rv1.edges();
        assert_eq!((rv1.packages[0].name.as_str(), er[0].as_slice(), rv1.path_to_root(1, &er)), ("app", &[1][..], vec![1, 0]));
        assert_eq!((parse_lockfile("[root]\nname = 'app'\nversion = '0.1.0'").unwrap().version, parse_lockfile(&LOCK_V4.replace("version = 4", "version = 3")).unwrap().version, parse_lockfile(&LOCK_V4.replace("version = 4", "")).unwrap().version), (1, 3, 2));
        assert!(parse_lockfile("[[package]]\nname = \"x\"\n").is_err());

        let git_lock = parse_lockfile(
            "version = 4\n[[package]]\nname = \"app\"\nversion = \"1.0.0\"\ndependencies = [\"shared 1.0.0 (git+https://example.org/shared?branch=right)\", \"shared 1.0.0 (git+https://example.org/shared?branch=left)\", \"shared 1.0.0 (git+https://example.org/shared(other))\"]\n\
            [[package]]\nname = \"shared\"\nversion = \"1.0.0\"\nsource = \"git+https://example.org/shared?branch=left#1111111111111111111111111111111111111111\"\n\
            [[package]]\nname = \"shared\"\nversion = \"1.0.0\"\nsource = \"git+https://example.org/shared?branch=right#2222222222222222222222222222222222222222\"\n\
            [[package]]\nname = \"shared\"\nversion = \"1.0.0\"\nsource = \"git+https://example.org/shared(other)#3333333333333333333333333333333333333333\"\n",
        ).unwrap();
        assert_eq!(git_lock.edges()[0], [2, 1, 3]);
        assert_eq!((
            git_lock.resolve("shared 1.0.0 (git+https://example.org/shared?branch=left#1111111111111111111111111111111111111111)"),
            git_lock.resolve("shared 1.0.0 (git+https://example.org/shared?branch=unknown)"),
            git_lock.resolve("shared 1.0.0 (git+https://example.org/shared?branch=left#2222222222222222222222222222222222222222)"),
        ), (Some(1), None, None));

        for (p, want) in [
            (pkg("foo", "1.0.0", Some(CRATES_IO)), "pkg:cargo/foo@1.0.0"),
            (pkg("foo", "1.0.0", Some("git+https://github.com/a/b?branch=main#0123456789abcdef0123456789abcdef01234567")), "pkg:cargo/foo@1.0.0?vcs_url=git%2Bhttps%3A%2F%2Fgithub.com%2Fa%2Fb%400123456789abcdef0123456789abcdef01234567"),
            (pkg("foo", "1.0.0", Some("git+https://github.com/a/b")), "pkg:cargo/foo@1.0.0?vcs_url=git%2Bhttps%3A%2F%2Fgithub.com%2Fa%2Fb"),
            (pkg("café", "2.0.0-rc.1+ffi.7", None), "pkg:cargo/caf%C3%A9@2.0.0-rc.1%2Bffi.7"),
        ] {
            assert_eq!(p.purl(), want);
        }
    }

    #[test]
    fn advisory_parsing_matching_fences_and_db_loading() {
        let v = |s: &str| Version::parse(s).unwrap();
        let a = parse_advisory(ADVISORY, true).unwrap();
        assert_eq!((a.id.as_str(), a.title.as_str(), a.aliases.len()), ("RUSTSEC-2021-0003", "Buffer overflow in SmallVec::insert_many", 2));
        for (ver, want) in [("1.6.0", true), ("1.0.0", true), ("0.6.13", true), ("0.6.14", false), ("1.6.1", false), ("0.6.2", false), ("2.0.0-alpha.1", false)] {
            assert_eq!(a.affects(&v(ver)), want, "{ver}");
        }
        let legacy = parse_advisory("[advisory]\nid = \"RUSTSEC-2018-0001\"\npackage = \"x\"\ntitle = \"Old\"\ninformational = \"unmaintained\"\n[versions]\npatched = []\n", false).unwrap();
        assert_eq!((legacy.title.as_str(), legacy.informational.as_deref(), legacy.affects(&v("9.9.9"))), ("Old", Some("unmaintained"), true));
        assert!(parse_advisory("```toml\n[advisory]\nid = \"X\"\npackage = \"p\"\n[versions]\npatched = [\"what\"]\n```", true).is_err());

        let md_adv = |vers: &str| parse_advisory(&format!("```toml\n[advisory]\nid = \"X\"\npackage = \"p\"\n[versions]\n{vers}\n```\n"), true).unwrap();
        let (a1, a2) = (md_adv("unaffected = [\"<= 1.2\"]"), md_adv("patched = [\"> 1.2\"]"));
        assert_eq!((a1.affects(&v("1.2.0")), a1.affects(&v("1.2.1")), a2.affects(&v("1.2.1")), a2.affects(&v("1.2.0"))), (false, true, false, true));
        for (line, affected) in [("withdrawn = \"2021-02-01\"", false), ("withdrawn = 2021-02-01", false), ("withdrawn = false", true), ("withdrawn = \"\"", true)] {
            assert_eq!(parse_advisory(&ADVISORY.replace("[versions]", &format!("{line}\n[versions]")), true).unwrap().affects(&v("1.0.0")), affected, "{line}");
        }

        let inline_fence = parse_advisory("```toml\n[advisory]\nid = \"X\"\npackage = \"p\"\ndescription = \"wrap code in ``` fences\"\n[versions]\npatched = [\">= 1.0.0\"]\n```\n\n# Title\n", true).unwrap();
        assert_eq!((inline_fence.title.as_str(), inline_fence.patched.len()), ("Title", 1));
        assert!(parse_advisory("```toml\n[advisory]\nid = \"X\" # ```\npackage = \"p\"\n", true).unwrap_err().contains("unterminated"));
        assert!(parse_advisory("# Title\n```toml\n[advisory]\n```\n", true).is_err());

        let dir = crate::private_tmp::PrivateDir::new("advisory-db-test").unwrap();
        let crates = dir.path().join("crates/p");
        fs::create_dir_all(&crates).unwrap();
        fs::write(crates.join("RUSTSEC-0000-0001.md"), ADVISORY).unwrap();
        fs::write(crates.join("RUSTSEC-0000-0002.md"), "```toml\n[advisory]\nid = \"RUSTSEC-0000-0002\"\n").unwrap();
        fs::write(crates.join("README.txt"), "not an advisory").unwrap();
        let db = load_database(dir.path()).unwrap();
        assert_eq!((db.advisories.len(), db.errors.len(), db.errors[0].contains("RUSTSEC-0000-0002.md")), (1, 1, true));
        let err = fetch_database(&dir.path().join("db"), "--upload-pack=touch /tmp/x").unwrap_err();
        assert!(err.contains("invalid advisory database URL") && !dir.path().join("db").exists());
    }

    #[test]
    fn cvss_spdx_crate_names_timestamps_and_opts() {
        use LicenseKind::*;
        let valid = "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H";
        for (vec, want) in [
            (valid, Some(9.8)), ("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:C/C:H/I:H/A:H", Some(10.0)),
            ("CVSS:3.0/AV:N/AC:H/PR:N/UI:N/S:U/C:N/I:N/A:H", Some(5.9)), ("CVSS:3.1/AV:L/AC:L/PR:L/UI:N/S:U/C:L/I:N/A:N", Some(3.3)),
            ("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:N/I:N/A:N", Some(0.0)), ("CVSS:4.0/AV:N/AC:L/AT:N/PR:N/UI:N/VC:H/VI:H/VA:H/SC:N/SI:N/SA:N", None),
        ] {
            assert_eq!(cvss3_score(vec), want, "{vec}");
        }
        assert_eq!((cvss3_score(&format!("{valid}/AV:P")), cvss3_score(&format!("{valid}/not-a-metric")), cvss3_score(&format!("{valid}/E:F/RL:O/RC:C"))), (None, None, Some(9.8)));
        for (s, want) in [(Some(9.8), "critical"), (Some(7.5), "high"), (Some(5.9), "medium"), (Some(3.3), "low"), (None, "unknown")] {
            assert_eq!(severity(s), want);
        }
        for (expr, want_cls, want_spdx) in [
            ("MIT OR Apache-2.0", Some(Permissive), Some("MIT OR Apache-2.0")), ("MIT/Apache-2.0", Some(Permissive), Some("MIT OR Apache-2.0")),
            ("mit or apache-2.0", Some(Permissive), Some("MIT OR Apache-2.0")), ("Apache-2.0 WITH LLVM-exception", Some(Permissive), Some("Apache-2.0 WITH LLVM-exception")),
            ("(MIT OR Apache-2.0) AND Unicode-3.0", Some(Permissive), Some("(MIT OR Apache-2.0) AND Unicode-3.0")),
            ("MPL-2.0", Some(WeakCopyleft), Some("MPL-2.0")), ("GPL-3.0-only", Some(Copyleft), Some("GPL-3.0-only")),
            ("MIT OR GPL-2.0+", Some(Permissive), Some("MIT OR GPL-2.0+")), ("MIT AND GPL-2.0-or-later", Some(Copyleft), Some("MIT AND GPL-2.0-or-later")),
            ("GPL-2.0+", Some(Copyleft), Some("GPL-2.0+")), ("LicenseRef-Custom AND MIT", Some(Unknown), Some("LicenseRef-Custom AND MIT")),
            ("DocumentRef-x:LicenseRef-y", Some(Unknown), Some("DocumentRef-x:LicenseRef-y")), ("Proprietary-Thing", Some(Unknown), None),
            ("MIT OR Proprietary-Thing", Some(Permissive), None), ("Apache-2.0 WITH Made-Up-exception", Some(Permissive), None),
            ("MIT OR", None, None), ("(MIT", None, None), ("MIT, Apache-2.0", None, None), ("\"MIT\"", None, None),
            ("MIT OR Apache 2.0 license", None, None), ("Apache-2.0 WITH", None, None), ("Apache-2.0 WITH OR MIT", None, None),
            ("MIT AND", None, None), ("", None, None), ("()", None, None), ("LicenseRef-", None, None), ("DocumentRef-x:MIT", None, None),
        ] {
            assert_eq!((classify_license(expr), spdx_expression(expr).as_deref()), (want_cls, want_spdx), "{expr:?}");
        }
        assert!(valid_crate_name("serde_json") && valid_crate_name("md-5"));
        for bad in ["", "-o", "_x", "1a", "../etc", "a/b", "a\"b", "a\nb", "a b", "a.b", "é", &"x".repeat(65)] {
            assert!(!valid_crate_name(bad), "{bad:?}");
        }
        assert_eq!((rfc3339(0), rfc3339(951_782_400), rfc3339(1_798_761_599)), ("1970-01-01T00:00:00Z".into(), "2000-02-29T00:00:00Z".into(), "2026-12-31T23:59:59Z".into()));
        let a = |s: &str| s.split_whitespace().map(String::from).collect::<Vec<_>>();
        for bad in ["--no-fetch=false", "--deny-warnings=false", "--licenses=false", "--json=false", "--json=1", "--help=false"] {
            assert!(parse_opts(&a(bad)).is_err(), "{bad}");
        }
        let o = parse_opts(&a("--lockfile=Cargo.lock --db=db --ignore=RUSTSEC-2020-0001 --sbom=spdx --sbom-out=sbom.json")).unwrap();
        assert_eq!((o.lockfile.as_deref(), o.db.as_deref(), o.ignore.as_slice(), o.sbom, o.sbom_out.as_deref()), (Some(Path::new("Cargo.lock")), Some(Path::new("db")), &["RUSTSEC-2020-0001".to_string()][..], Some(SbomFormat::Spdx), Some(Path::new("sbom.json"))));
    }

    #[test]
    fn cyclonedx_and_spdx_sboms_are_complete() {
        let l = parse_lockfile(LOCK_V4).unwrap();
        let b = sbom(SbomFormat::CycloneDx, &l, LOCK_V4, &metas(), Some(0));
        let serial = b["serialNumber"].as_str().unwrap();
        assert_eq!((&b["bomFormat"], &b["specVersion"], &b["metadata"]["component"]["name"]), (&json!("CycloneDX"), &json!("1.5"), &json!("app")));
        assert!(serial.starts_with("urn:uuid:") && serial.len() == 45 && &serial[23..24] == "8" && sbom(SbomFormat::CycloneDx, &l, LOCK_V4, &metas(), Some(0))["serialNumber"] == b["serialNumber"]);
        let comps = b["components"].as_array().unwrap();
        let sv = comps.iter().find(|c| c["name"] == "smallvec").unwrap();
        assert_eq!((comps.len(), &sv["purl"], &sv["hashes"][0]["alg"], &sv["hashes"][0]["content"], &sv["licenses"][0]["expression"]), (3, &json!("pkg:cargo/smallvec@1.6.0"), &json!("SHA-256"), &json!("aa"), &json!("MIT OR Apache-2.0")));
        assert!(comps.iter().find(|c| c["name"] == "time" && c["version"] == "0.1.45").unwrap().get("licenses").is_none());
        let deps = b["dependencies"].as_array().unwrap();
        assert_eq!(deps.iter().find(|d| d["ref"] == "pkg:cargo/app@0.1.0").unwrap()["dependsOn"], json!(["pkg:cargo/smallvec@1.6.0", "pkg:cargo/time@0.1.45"]));
        let refs: HashSet<&str> = comps.iter().chain([&b["metadata"]["component"]]).map(|c| c["bom-ref"].as_str().unwrap()).collect();
        assert!(deps.iter().all(|d| refs.contains(d["ref"].as_str().unwrap()) && d["dependsOn"].as_array().unwrap().iter().all(|r| refs.contains(r.as_str().unwrap()))));

        let d = sbom(SbomFormat::Spdx, &l, LOCK_V4, &metas(), Some(0));
        assert_eq!((&d["spdxVersion"], &d["dataLicense"], &d["SPDXID"]), (&json!("SPDX-2.3"), &json!("CC0-1.0"), &json!("SPDXRef-DOCUMENT")));
        assert!(d["documentNamespace"].as_str().unwrap().starts_with("https://spdx.org/spdxdocs/forge-app-") && d.get("hasExtractedLicensingInfos").is_none());
        let pkgs = d["packages"].as_array().unwrap();
        let ids: HashSet<&str> = pkgs.iter().map(|p| p["SPDXID"].as_str().unwrap()).collect();
        assert_eq!((pkgs.len(), ids.len()), (4, 4));
        assert!(ids.iter().all(|id| id.starts_with("SPDXRef-") && id[8..].chars().all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-')));
        let sv = pkgs.iter().find(|p| p["name"] == "smallvec").unwrap();
        assert_eq!((&sv["checksums"][0]["algorithm"], &sv["licenseDeclared"], &sv["externalRefs"][0]["referenceLocator"], &sv["downloadLocation"]), (&json!("SHA256"), &json!("MIT OR Apache-2.0"), &json!("pkg:cargo/smallvec@1.6.0"), &json!("https://crates.io/api/v1/crates/smallvec/1.6.0/download")));
        let rels = d["relationships"].as_array().unwrap();
        assert_eq!((&rels[0]["relationshipType"], rels.iter().filter(|r| r["relationshipType"] == "DEPENDS_ON").count()), (&json!("DESCRIBES"), 2));
        assert!(rels.iter().all(|r| (r["spdxElementId"] == "SPDXRef-DOCUMENT" || ids.contains(r["spdxElementId"].as_str().unwrap())) && ids.contains(r["relatedSpdxElement"].as_str().unwrap())));

        let mut m = metas();
        m.values_mut().for_each(|p| p.license = Some("LicenseRef-Custom AND (MIT OR LicenseRef-DocumentRef-Other)".into()));
        m.insert(("app".into(), "0.1.0".into(), None), PackageMeta { license: Some("DocumentRef-x:LicenseRef-y".into()), ..Default::default() });
        let d2 = sbom(SbomFormat::Spdx, &l, LOCK_V4, &m, Some(0));
        let extracted: Vec<&str> = d2["hasExtractedLicensingInfos"].as_array().unwrap().iter().map(|e| e["licenseId"].as_str().unwrap()).collect();
        assert_eq!(extracted, ["LicenseRef-Custom", "LicenseRef-DocumentRef-Other"]);
        assert_eq!(d2["packages"].as_array().unwrap().iter().find(|p| p["name"] == "app").unwrap()["licenseDeclared"], "NOASSERTION");
    }

    #[test]
    fn adversarial_and_deeply_nested_inputs_fail_cleanly() {
        use crate::fuzz::{adversarial, no_panic};
        let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
        for (k, seed) in [LOCK_V4, LOCK_V1].iter().enumerate() {
            for input in adversarial(seed.as_bytes(), 1500, 0x10c + k as u64) {
                if let Ok(l) = no_panic("parse_lockfile", &input, || parse_lockfile(&text(&input))) {
                    no_panic("Lockfile::edges", &input, || { let e = l.edges(); (0..l.packages.len()).for_each(|i| drop(l.path_to_root(i, &e))); });
                }
            }
        }
        for input in adversarial(ADVISORY.as_bytes(), 1500, 0xad5) {
            let t = text(&input);
            let _ = no_panic("parse_advisory", &input, || (parse_advisory(&t, true), parse_advisory(&t, false)));
        }
        for (k, seed) in ["MIT OR (Apache-2.0 WITH LLVM-exception AND GPL-2.0+)", "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:C/C:H/I:H/A:H", ">= 1.2.3, < 2 || ^0.4.0-alpha.1+b"].iter().enumerate() {
            for input in adversarial(seed.as_bytes(), 1500, 0x5bd + k as u64) {
                let t = text(&input);
                no_panic("license/cvss/semver", &input, || (classify_license(&t), spdx_expression(&t), cvss3_score(&t), VersionReq::parse(&t), Version::parse(&t)));
            }
        }
        assert_eq!((classify_license(&format!("{}MIT{}", "(".repeat(200_000), ")".repeat(200_000))), classify_license(&format!("{}MIT{}", "(".repeat(MAX_SPDX_DEPTH), ")".repeat(MAX_SPDX_DEPTH)))), (None, Some(LicenseKind::Permissive)));
        for doc in [format!("a = {}{}", "[".repeat(100_000), "]".repeat(100_000)), format!("a = {}", "{ b = ".repeat(100_000)), "[[package]]\n".repeat(100_000)] {
            let _ = (parse_lockfile(&doc), parse_advisory(&doc, false));
        }
    }

    #[test]
    fn two_local_packages_of_one_name_keep_their_own_manifest() {
        let dir = crate::store::test_dir("audit-local-dup");
        for (rel, text) in [
            ("Cargo.toml", "[workspace]\nmembers = [\"app\"]\nexclude = [\"vendor/old\", \"vendor/new\", \"owner\"]\n[workspace.package]\nversion = \"0.3.0\"\nlicense = \"Apache-2.0\"\n"),
            ("app/Cargo.toml", "[package]\nname = \"app\"\nversion.workspace = true\nlicense.workspace = true\n"),
            ("vendor/old/Cargo.toml", "[package]\nname = \"dup\"\nversion.workspace = true\nlicense.workspace = true\n[workspace.package]\nversion = \"0.1.0\"\nlicense = \"MIT\"\n"),
            ("vendor/new/Cargo.toml", "[package]\nname = \"container\"\nworkspace = \"../../owner\"\nversion.workspace = true\n"),
            ("vendor/new/member/Cargo.toml", "[package]\nname = \"dup\"\nversion.workspace = true\nlicense.workspace = true\n"),
            ("owner/Cargo.toml", "[workspace]\nmembers = [\"../vendor/new\", \"../vendor/new/member\"]\n[workspace.package]\nversion = \"0.2.0\"\nlicense = \"GPL-3.0-only\"\n"),
        ] {
            let path = dir.join(rel);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, text).unwrap();
        }
        let lock = Lockfile { version: 4, packages: vec![pkg("app", "0.3.0", None), pkg("dup", "0.1.0", None), pkg("dup", "0.2.0", None)] };
        let metas = package_metas(&lock, &dir);
        let lic = |i: usize| metas.get(&package_key(&lock.packages[i])).and_then(|m| m.license.as_deref());
        assert_eq!((lic(0), lic(1), lic(2)), (Some("Apache-2.0"), Some("MIT"), Some("GPL-3.0-only")));
        fs::remove_file(dir.join("vendor/new/member/Cargo.toml")).unwrap();
        let metas = package_metas(&lock, &dir);
        assert!(metas.contains_key(&package_key(&lock.packages[1])) && !metas.contains_key(&package_key(&lock.packages[2])));
        let _ = fs::remove_dir_all(dir);
    }
}
