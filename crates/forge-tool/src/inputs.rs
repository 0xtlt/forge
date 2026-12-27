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

fn variable(key: &str, files: &[PathBuf], before: Option<SystemTime>) -> Option<String> {
    if files.is_empty() {
        return None;
    }
    let mut h = hash::Hasher::derive_key("forge local dep-info inputs v1");
    h.field(key);
    for path in files {
        h.field(path.as_os_str().as_encoded_bytes());
        h.field(digest(path, before)?.as_bytes());
    }
    Some(format!("{PREFIX}{}", h.hex()))
}

/// Called only for editable packages. The list is a hint, never a cached
/// answer. Overwriting a hint for another configuration can only cost a miss.
pub(crate) fn record(dep: &Path, text: &str, started: SystemTime, script: bool) -> Option<String> {
    let dir = PathBuf::from(std::env::var_os(DIRECTORY)?);
    let manifest = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR")?);
    // A build script may invoke rustc inside its own OUT_DIR. Cargo
    // never consumes that probe's dep-info. A target-specific marker
    // there would change the generated inputs of the parent package.
    if std::env::var_os("OUT_DIR").is_some_and(|out| dep.starts_with(out)) {
        return None;
    }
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
    let watch = watch_path(&dir, &manifest, dep);
    if !script
        && std::env::var_os("OUT_DIR").is_some()
        && let Some(path) = &watch
    {
        let _ = save_watch(path, &manifest);
    }
    if script && watch.is_none() {
        return Some(format!("{PREFIX}RECHECK"));
    }
    let watch = watch.filter(|_| script);
    let Some(name) = variable(&key, &files, Some(started)) else {
        return Some(format!("{PREFIX}RECHECK"));
    };
    let Ok(list) = serde_json::to_string(&(files, watch)) else {
        return Some(format!("{PREFIX}RECHECK"));
    };
    if list.len() <= LIMIT as usize {
        let _ = front::write_cache_atomic(&dir.join(key), &list);
    }
    Some(name)
}

fn load(path: &Path) -> Option<String> {
    let (files, watch): (Vec<PathBuf>, Option<PathBuf>) =
        serde_json::from_slice(&read_hint(path)?).ok()?;
    if let Some(watch) = watch {
        check_watch(&watch)?;
    }
    variable(path.file_name()?.to_str()?, &files, None)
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

/// Cargo only knows the build script's watches after running it. The next
/// rustc invocation for the package sees OUT_DIR and the completed transcript.
/// Associate it with the build-script compiler unit in this profile. Missing
/// evidence withholds that unit's synthetic dependency and reruns the script.
fn watch_path(dir: &Path, manifest: &Path, artifact: &Path) -> Option<PathBuf> {
    let build = artifact
        .ancestors()
        .find(|p| p.file_name() == Some("build".as_ref()))?;
    let mut h = hash::Hasher::derive_key("forge local build script v1");
    h.field(manifest.as_os_str().as_encoded_bytes());
    h.field(build.as_os_str().as_encoded_bytes());
    Some(dir.join("scripts").join(h.hex()))
}

fn watch_digest(manifest: &Path, out: &Path) -> Option<(String, bool)> {
    let unit = out.parent()?;
    let transcript = [unit.join("run/stdout"), unit.join("output")]
        .into_iter()
        .find(|p| p.is_file())?;
    let run = fs::metadata(&transcript).ok()?.modified().ok()?;
    let mut cargo_dirty = false;
    let bytes = read_hint(&transcript)?;
    let mut h = hash::Hasher::derive_key("forge local script inputs v1");
    h.field(&bytes);
    let mut paths = vec![out.to_owned()];
    let mut legacy = true;
    for line in std::str::from_utf8(&bytes).ok()?.lines() {
        let Some(line) = line.trim().strip_prefix("cargo:") else {
            continue;
        };
        let line = line.strip_prefix(':').unwrap_or(line);
        if let Some(path) = line.strip_prefix("rerun-if-changed=") {
            legacy = false;
            paths.push(manifest.join(path));
        } else if line.starts_with("rerun-if-env-changed=") {
            legacy = false;
        }
    }
    if legacy {
        paths.push(manifest.to_owned());
    }
    let mut remaining = 128u64 << 20;
    let mut count = 0;
    while let Some(path) = paths.pop() {
        count += 1;
        if count > 8192 {
            return None;
        }
        h.field(path.as_os_str().as_encoded_bytes());
        let meta = fs::symlink_metadata(&path).ok()?;
        // Cargo already reruns a script for a newer explicit watch. Only
        // force the script compiler dirty for a change Cargo cannot see.
        if !legacy && !path.starts_with(out) && meta.modified().ok()? > run {
            cargo_dirty = true;
        }
        if meta.is_file() {
            remaining = remaining.checked_sub(meta.len())?;
            h.field(digest(&path, None)?.as_bytes());
        } else if meta.is_dir() {
            let start = paths.len();
            for entry in fs::read_dir(&path).ok()? {
                let entry = entry.ok()?;
                if legacy
                    && path == manifest
                    && (entry.file_name() == "target" || entry.file_name() == ".git")
                {
                    continue;
                }
                if paths.len() >= 8192 {
                    return None;
                }
                paths.push(entry.path());
            }
            paths[start..].sort_unstable();
        } else {
            return None;
        }
    }
    Some((h.hex(), cargo_dirty))
}

fn save_watch(file: &Path, manifest: &Path) -> Option<()> {
    let out = PathBuf::from(std::env::var_os("OUT_DIR")?);
    let (stamp, _) = watch_digest(manifest, &out)?;
    let text = serde_json::to_string(&(manifest, out, stamp)).ok()?;
    front::write_cache_atomic(file, &text).ok()
}

fn read_hint(path: &Path) -> Option<Vec<u8>> {
    let mut data = Vec::new();
    store::open_regular(path)
        .ok()?
        .take(LIMIT + 1)
        .read_to_end(&mut data)
        .ok()?;
    (data.len() as u64 <= LIMIT).then_some(data)
}

fn check_watch(file: &Path) -> Option<()> {
    let (manifest, out, expected): (PathBuf, PathBuf, String) =
        serde_json::from_slice(&read_hint(file)?).ok()?;
    let (actual, cargo_dirty) = watch_digest(&manifest, &out)?;
    (actual == expected || cargo_dirty).then_some(())
}
