//! Mach-O debug maps reference loose object files by path. Retain the
//! original set beside a restored executable, and keep the latest direct
//! link's objects in the directory the linker actually recorded.

use super::*;
use crate::private_tmp::PrivateDir;

pub(super) fn belongs_to(name: &str, stem: &str) -> bool {
    name.strip_prefix(stem).is_some_and(|s| s.starts_with('.') && s.ends_with(".rcgu.o"))
}

pub(super) fn capture(dest: &Path) -> Option<Vec<(String, [u8; 32])>> {
    let mut names = Vec::new();
    if cfg!(target_os = "macos") {
        let stem = dest.file_name()?.to_str()?;
        for entry in fs::read_dir(dest.parent()?).ok()? {
            let entry = entry.ok()?;
            let name = entry.file_name().into_string().ok()?;
            if !belongs_to(&name, stem) {
                continue;
            }
            if names.len() >= 1024 || !entry.file_type().ok()?.is_file() {
                return None;
            }
            names.push(name);
        }
    }
    let mut objects = each(&names, MAX_THREADS, |name| {
        Some((name.clone(), *inputs::digest(&dest.with_file_name(name), None)?.as_bytes()))
    })?;
    objects.sort_unstable();
    Some(objects)
}

pub(super) fn restore(plan: &Plan, dest: &Path) -> Option<()> {
    if plan.objects.is_empty() {
        return Some(());
    }
    let source = plan.target.join(&plan.binary.rel);
    let out = dest.parent()?;
    let tmp = PrivateDir::new_in(out, "objects").ok()?;
    each(&plan.objects, MAX_THREADS, |(name, hash)| {
        let from = source.with_file_name(name);
        let to = out.join(name);
        if fs::symlink_metadata(&to).is_ok_and(|m| m.is_file()) && inputs::digest(&to, None)?.as_bytes() == hash {
            return Some(());
        }
        if from == to || !fs::symlink_metadata(&from).ok()?.is_file() {
            return None;
        }
        let staged = tmp.path().join(name);
        store::clone_or_copy(&from, &staged).ok()?;
        if inputs::digest(&staged, None)?.as_bytes() != hash {
            return None;
        }
        fs::rename(staged, to).ok()
    })
    .map(drop)
}

const MARKER: &str = ".forge-debug";

/// Clean only object files left by our own previous direct links. Never
/// remove Cargo's output directory, or follow a replaced directory.
pub(super) fn retire(dest: &Path) -> Option<()> {
    if !cfg!(target_os = "macos") {
        return Some(());
    }
    let stem = dest.file_name()?.to_str()?;
    for entry in fs::read_dir(dest.parent()?.parent()?).ok()?.flatten() {
        let name = entry.file_name();
        let Some(id) = name.to_str()?.strip_prefix("forge-test-") else { continue };
        if id.len() != 32 || !id.bytes().all(|c| c.is_ascii_hexdigit()) || !entry.file_type().ok()?.is_dir() {
            continue;
        }
        let path = entry.path();
        let marker = path.join(MARKER);
        if !fs::symlink_metadata(&marker).is_ok_and(|md| md.is_file()) || small_text(&marker).as_deref() != Some(stem) {
            continue;
        }
        let mut old: Vec<_> = fs::read_dir(&path).ok()?.flatten().map(|f| f.path()).collect();
        old.retain(|path| path.file_name().and_then(|n| n.to_str()).is_some_and(|name| belongs_to(name, stem)));
        each(&old, MAX_THREADS, |path| {
            let _ = fs::remove_file(path);
            Some(())
        });
        let _ = fs::remove_file(marker);
        let _ = fs::remove_dir(path);
    }
    Some(())
}

pub(super) fn mark(dir: &Path, dest: &Path) -> Option<()> {
    File::create_new(dir.join(MARKER)).ok()?.write_all(dest.file_name()?.as_bytes()).ok()
}

pub(super) fn keep(tmp: PrivateDir, dest: &Path) -> Option<()> {
    if !cfg!(target_os = "macos") {
        return Some(());
    }
    let stem = dest.file_name()?.to_str()?;
    let mut any = false;
    for entry in fs::read_dir(tmp.path()).ok()? {
        let entry = entry.ok()?;
        if belongs_to(entry.file_name().to_str()?, stem) {
            any = true;
        } else if entry.file_type().ok()?.is_file() {
            let _ = fs::remove_file(entry.path());
        } else {
            let _ = fs::remove_dir(entry.path());
        }
    }
    if any {
        mark(tmp.path(), dest)?;
        tmp.keep();
    }
    Some(())
}
