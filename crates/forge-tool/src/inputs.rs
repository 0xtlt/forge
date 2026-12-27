//! Keep Cargo's local fingerprints sensitive to edits that preserve timestamps.
//!
//! The wrapper has the authoritative list of inputs *after* rustc returns.
//! Record a synthetic environment dependency on their contents, in the same
//! dep-info Cargo already consumes for Forge's configuration. Before the next
//! invocation only provide that variable if the inputs still hash to its name.
//! A missing list, an unreadable input or a different checkout is a miss.
//! No changes to source dates, Cargo's private fingerprints or store keys.

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

use crate::{front, hash, store};

const PREFIX: &str = "__FORGE_INPUT_";
const DIRECTORY: &str = "__FORGE_LOCAL_INPUTS";
const LIMIT: u64 = 4 << 20;
const MAX_UNITS: usize = if cfg!(windows) { 64 } else { 512 };

fn directory(root: &Path) -> PathBuf {
    store::forge_home()
        .join("cache")
        .join("inputs-v1")
        .join(hash::hex_of(root.as_os_str().as_encoded_bytes()))
}

pub(crate) fn digest(path: &Path, before: Option<SystemTime>) -> Option<blake3::Hash> {
    let file = store::open_nonblocking(path, false).ok()?;
    let id = store::FileIdentity::from_file(&file)?;
    if before.is_some_and(|at| !id.settled(at)) {
        return None;
    }
    let mut hasher = blake3::Hasher::new();
    hasher.update_reader(&file).ok()?;
    (store::FileIdentity::from_path(path)? == id).then(|| hasher.finalize())
}

fn variable(files: &[PathBuf], before: Option<SystemTime>) -> Option<String> {
    if files.is_empty() {
        return None;
    }
    let mut h = hash::Hasher::derive_key("forge local dep-info inputs v1");
    for path in files {
        h.field(path.as_os_str().as_encoded_bytes());
        h.field(digest(path, before)?.as_bytes());
    }
    Some(format!("{PREFIX}{}", h.hex()))
}

/// Called only for editable packages. The list is a hint, never a cached
/// answer. Overwriting a hint for another configuration can only cost a miss.
pub(crate) fn record(dep: &Path, text: &str, started: SystemTime) -> Option<String> {
    let dir = PathBuf::from(std::env::var_os(DIRECTORY)?);
    let manifest = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR")?);
    let cargo = crate::audit::cargo_home();
    if manifest.starts_with(cargo.join("registry")) || manifest.starts_with(cargo.join("git")) {
        return None;
    }
    let cwd = std::env::current_dir().ok()?;
    let mut files: Vec<_> = crate::wrapper::parse_depinfo(text)
        .0
        .iter()
        .map(|p| cwd.join(p.as_ref()))
        .collect();
    if files.is_empty() {
        return Some(format!("{PREFIX}RECHECK"));
    }
    files.push(manifest.join("Cargo.toml"));
    let key = hash::hex_of(dep.as_os_str().as_encoded_bytes());
    let Some(name) = variable(&files, Some(started)) else {
        return Some(format!("{PREFIX}RECHECK"));
    };
    let list = serde_json::to_string(&files).ok()?;
    if list.len() <= LIMIT as usize {
        let _ = front::write_cache_atomic(&dir.join(key), &list);
    }
    Some(name)
}

fn load(path: &Path) -> Option<String> {
    let file = store::open_regular(path).ok()?;
    let mut data = Vec::new();
    file.take(LIMIT + 1).read_to_end(&mut data).ok()?;
    if data.len() > LIMIT as usize {
        return None;
    }
    let files: Vec<PathBuf> = serde_json::from_slice(&data).ok()?;
    variable(&files, None)
}

/// Bound the extra environment even if the workspace has accumulated a
/// large number of target combinations. Omitted entries force a rebuild.
pub(crate) fn configure(cmd: &mut Command, root: &Path) {
    for (name, _) in std::env::vars_os() {
        if name.as_encoded_bytes().starts_with(PREFIX.as_bytes()) {
            cmd.env_remove(name);
        }
    }
    let dir = directory(root);
    cmd.env(DIRECTORY, &dir);
    let Ok(entries) = fs::read_dir(&dir) else {
        return;
    };
    let paths: Vec<_> = entries
        .flatten()
        .filter(|e| e.file_name().to_str().is_some_and(store::valid_blob_id))
        .take(MAX_UNITS)
        .map(|e| e.path())
        .collect();
    let threads = paths.len().clamp(1, 4);
    let chunk = paths.len().div_ceil(threads).max(1);
    std::thread::scope(|s| {
        let mut chunks = paths.chunks(chunk);
        let Some(first) = chunks.next() else { return };
        let rehash = |paths: &[PathBuf]| paths.iter().filter_map(|p| load(p)).collect::<Vec<_>>();
        let helpers: Vec<_> = chunks.map(|part| s.spawn(move || rehash(part))).collect();
        for name in rehash(first).into_iter().chain(
            helpers
                .into_iter()
                .flat_map(|h| h.join().unwrap_or_default()),
        ) {
            cmd.env(name, "1");
        }
    });
}
