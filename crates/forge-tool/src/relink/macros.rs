//! Macros which read more than rustc hears of, but of which it is known what.

use super::stamp;
use crate::hash::Hasher;
use crate::{audit, deps, store, wrapper};
use memchr::memmem;
use std::collections::BTreeSet;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::time::SystemTime;
use std::{env, fs};

type Inputs = fn(&mut Hasher, &Path, &Files, SystemTime) -> Option<()>;

/// What rustc knows that the crate was made from.
struct Files {
    sources: Vec<PathBuf>,
    others: Vec<PathBuf>,
}

/// The versions whose sources say what they read, as published.
const KNOWN: [(&str, &str, Inputs); 2] = [
    ("askama_macros", "askama_macros-0.15.", askama),
    ("sqlx_macros", "sqlx-macros-0.9.", sqlx),
];

/// The name of the macro crate in `dylib`, if it is known what that reads.
pub(crate) fn known(dylib: &Path) -> Option<&'static str> {
    let krate = wrapper::dylib_crate_name(dylib);
    let (name, package, _) = KNOWN.iter().find(|(name, ..)| *name == krate)?;
    let stem = dylib.file_stem()?.to_str()?;
    let stem = stem.strip_prefix("lib").unwrap_or(stem);
    let depinfo = text(&dylib.with_file_name(format!("{stem}.d")))?;
    let (files, _) = wrapper::parse_depinfo(&depinfo);
    let registries = fs::canonicalize(audit::cargo_home().join("registry/src")).ok()?;
    let published = |file: &str| {
        let file = fs::canonicalize(file).ok()?;
        let mut dirs = file.strip_prefix(&registries).ok()?.iter();
        let mut next = || dirs.next()?.to_str();
        Some(next()?.starts_with("index.crates.io-") && next()?.starts_with(package))
    };
    let published = |file| published(file).unwrap_or(false);
    (!files.is_empty() && files.iter().all(|file| published(file))).then_some(*name)
}

/// A digest of what `krate` read besides the files in `depinfo`, or `None` if
/// that could be anything, or could still change unnoticed after `at`.
pub(super) fn inputs(krate: &str, depinfo: &str, at: SystemTime) -> Option<String> {
    let (.., read) = KNOWN.iter().find(|(name, ..)| *name == krate)?;
    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR")?);
    let (files, _) = wrapper::parse_depinfo(depinfo);
    let (sources, others) = files
        .iter()
        .map(|file| PathBuf::from(file.as_ref()))
        .partition(|file| file.extension().is_some_and(|ext| ext == "rs"));
    let mut h = Hasher::derive_key("forge relink macro inputs v3");
    read(&mut h, &manifest, &Files { sources, others }, at)?;
    Some(h.hex())
}

/// Unlike `fs::read` this fails on a pipe, which could keep it waiting.
fn read(path: &Path) -> Option<Vec<u8>> {
    let mut bytes = Vec::new();
    let mut file = store::open_nonblocking(path, false).ok()?;
    file.read_to_end(&mut bytes).ok()?;
    Some(bytes)
}

fn text(path: &Path) -> Option<String> {
    String::from_utf8(read(path)?).ok()
}

/// It includes the bytes of each template it finds, so rustc knows those, but
/// not that another one would have been found first. That can be next to the
/// template which asks for it, or in `templates`, unless configured otherwise.
fn askama(h: &mut Hasher, manifest: &Path, files: &Files, at: SystemTime) -> Option<()> {
    if manifest.join("askama.toml").try_exists().ok()? {
        return None;
    }
    let templates = manifest.join("templates");
    tree(h, &templates, at)?;
    for file in &files.sources {
        let source = deps::strip_comments(&text(file)?);
        // `#[template(config = "file")]`
        let configured = after(&source, "config", '=').any(is_literal);
        if configured || leaves(source.as_bytes()) {
            return None;
        }
    }
    let root = fs::canonicalize(&templates).unwrap_or(templates);
    let canonical = |file: &PathBuf| fs::canonicalize(file).ok();
    let sources = files.sources.iter().map(canonical);
    let sources = sources.filter(|file| file.as_ref().is_none_or(|file| file.starts_with(&root)));
    for file in files.others.iter().map(canonical).chain(sources) {
        let file = file?;
        let text = read(&file)?;
        let has = |needle: &str| memmem::find(&text, needle.as_bytes()).is_some();
        let (up, dir) = root
            .ancestors()
            .enumerate()
            .find(|(_, dir)| file.starts_with(dir))?;
        if up > 0 {
            // A template elsewhere, or a configuration.
            if has("{{") || has("{%") || has("dirs") {
                return None;
            }
        } else if leaves(&text) {
            return None;
        }
        // Templates in string literals first look in the current directory.
        let name = Path::new(&"../".repeat(up)).join(file.strip_prefix(dir).ok()?);
        if name.try_exists().ok()? {
            return None;
        }
    }
    Some(())
}

/// Does a tag name a template of a parent directory, or one which would be
/// among the sources?
fn leaves(mut text: &[u8]) -> bool {
    while let Some(start) = memmem::find(text, b"{%") {
        text = &text[start..];
        let end = memmem::find(text, b"%}").unwrap_or(text.len());
        let tag = &text[..end];
        if memmem::find(tag, b"../").is_some() || memmem::find(tag, b".rs").is_some() {
            return true;
        }
        text = &text[end..];
    }
    false
}

/// Reading the saved queries is all it does with `SQLX_OFFLINE`. Otherwise it
/// can ask a database, and nobody knows what that would say the next time.
fn sqlx(h: &mut Hasher, manifest: &Path, files: &Files, at: SystemTime) -> Option<()> {
    if manifest.join("sqlx.toml").try_exists().ok()? {
        return None;
    }
    let offline = env::var("SQLX_OFFLINE").ok()?;
    if !offline.eq_ignore_ascii_case("true") && offline != "1" {
        return None;
    }
    // `workspace = "directory"`: it also looks there.
    let package = text(&manifest.join("Cargo.toml"))?;
    if after(&package, "workspace", '=').any(|root| root.starts_with(['"', '\''])) {
        return None;
    }
    let mut saved: Vec<PathBuf> = env::var_os("SQLX_OFFLINE_DIR")
        .map(Into::into)
        .into_iter()
        .collect();
    for dir in manifest.ancestors() {
        content(h, &dir.join("sqlx-data.json"), at)?;
        // It can name another directory with saved queries.
        let env = dir.join(".env");
        content(h, &env, at)?;
        if env.is_file() && memmem::find(&read(&env)?, b"SQLX_OFFLINE_DIR").is_some() {
            return None;
        }
        saved.push(dir.join(".sqlx"));
    }
    for dir in saved {
        for path in list(&dir, at)? {
            content(h, &path, at)?;
        }
    }
    // rustc knows the migrations which were there, not where others can be.
    let mut migrations = BTreeSet::from([manifest.join("migrations")]);
    for file in &files.others {
        if file.extension().is_some_and(|ext| ext == "sql") {
            migrations.insert(env::current_dir().ok()?.join(file.parent()?));
        }
    }
    for file in &files.sources {
        let source = deps::strip_comments(&text(file)?);
        // rustc only hears of the file of a query which returns a struct.
        if source.contains("query_file") || after(&source, "source_file", '=').any(is_literal) {
            return None;
        }
        for dir in migration_dirs(&source)? {
            migrations.insert(manifest.join(dir));
        }
    }
    for dir in migrations {
        names(h, &dir, at)?;
    }
    Some(())
}

/// The text after each `word` which `mark` follows.
fn after<'a>(source: &'a str, word: &'a str, mark: char) -> impl Iterator<Item = &'a str> {
    source
        .match_indices(word)
        .filter_map(move |(at, _)| source[at + word.len()..].trim_start().strip_prefix(mark))
        .map(str::trim_start)
}

/// A string, or what can become one in a macro.
fn is_literal(text: &str) -> bool {
    let text = text.strip_prefix('r').unwrap_or(text);
    text.starts_with(['"', '$', '#'])
}

/// The directories this source names for migrations, `None` if it names one
/// in another way than by a plain string, or the macro by another name.
fn migration_dirs(source: &str) -> Option<Vec<&str>> {
    // `use sqlx::migrate as name;`
    let renamed = source.match_indices("migrate").any(|(at, word)| {
        let (path, rest) = (&source[..at], &source[at + word.len()..]);
        path.trim_end().ends_with([':', '{', ','])
            && rest.trim_start().strip_prefix("as").is_some_and(|name| {
                let in_name = |c: char| c.is_alphanumeric() || c == '_' || c == '#';
                let rest = name.trim_start().trim_start_matches(in_name);
                name.starts_with(char::is_whitespace)
                    && rest.trim_start().starts_with([',', ';', '}'])
            })
    });
    if renamed {
        return None;
    }
    // `sqlx::migrate!("directory")`
    let calls = after(source, "migrate", '!').filter_map(|rest| {
        let (open, rest) = rest.split_at_checked(1)?;
        let close = ["()", "[]", "{}"].iter().find(|b| b.starts_with(open))?;
        let rest = rest.trim_start();
        (!rest.starts_with(&close[1..])).then_some(rest)
    });
    // `#[sqlx::test(migrations = "directory")]`
    let tests = after(source, "migrations", '=').filter(|rest| is_literal(rest));
    calls
        .chain(tests)
        .map(|rest| {
            let (dir, _) = rest.strip_prefix('"')?.split_once('"')?;
            (!dir.contains('\\')).then_some(dir)
        })
        .collect()
}

fn tree(h: &mut Hasher, dir: &Path, at: SystemTime) -> Option<()> {
    for path in names(h, dir, at)? {
        if path.is_dir() {
            tree(h, &path, at)?;
        }
    }
    Some(())
}

/// What is in `dir`, and where that is. Both macros then ask rustc for files
/// by their canonical names, so it does not hear of a link which changes.
fn names(h: &mut Hasher, dir: &Path, at: SystemTime) -> Option<Vec<PathBuf>> {
    let paths = list(dir, at)?;
    if let Ok(dir) = fs::canonicalize(dir) {
        h.field(dir.as_os_str().as_encoded_bytes());
    }
    for path in &paths {
        if fs::symlink_metadata(path).ok()?.is_symlink() {
            return None;
        }
        h.field(path.as_os_str().as_encoded_bytes());
    }
    Some(paths)
}

fn list(dir: &Path, at: SystemTime) -> Option<Vec<PathBuf>> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e)
            if matches!(
                e.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
            ) =>
        {
            return Some(Vec::new());
        }
        Err(_) => return None,
    };
    let mut paths = entries
        .map(|e| Some(e.ok()?.path()))
        .collect::<Option<Vec<_>>>()?;
    paths.sort();
    store::settled(&fs::metadata(dir).ok()?, at).then_some(paths)
}

fn content(h: &mut Hasher, path: &Path, at: SystemTime) -> Option<()> {
    match fs::metadata(path) {
        Ok(m) if m.is_file() => {
            h.field(path.as_os_str().as_encoded_bytes());
            h.field(stamp(path)?.as_bytes());
            store::settled(&m, at).then_some(())
        }
        Ok(_) => Some(()),
        Err(e) => (e.kind() == io::ErrorKind::NotFound).then_some(()),
    }
}
