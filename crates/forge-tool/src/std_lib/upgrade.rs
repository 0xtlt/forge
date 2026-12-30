//! Recognize earlier bundles by their two generated files, never by version.
//! Every bundle below was shipped with the same package version.
use super::{DIR, FILES, PrivateDir, write_sources};
use std::fs;
use std::io;
use std::path::Path;
use toml_edit::Document;

const MANIFEST: &str = "forge-std/Cargo.toml";
const LIB: &str = "forge-std/src/lib.rs";

// BLAKE3 of the installed manifest, a NUL and lib.rs, with LF line endings.
// Keep the two files paired. Mixing revisions can indicate a manual merge.
const ORIGINALS: &[&str] = &[
    "75d06184d6abafbb77ef1e28256b0baf3f0e8ac118435faaab185928355fbcd5", // formats
    "d2369c74564e3f5421edace222b6b10ba8c3d86957c93e616a957dc895d288cd", // + alloc
    "689c4c799cc746c2645e9c5b66db82535a86f1a84908cf5ab1ffd577f2b83de6", // + hash
    "1039c85371440f5a33e7da3502c5336f708eff3e0be3dd09cd3323daf088ccd8", // + time and log
    "6544e7419d5ef5f52d626a066692bfebee22840814131ca73beb4b6149e17913", // + regex
];

fn conflict(reason: impl std::fmt::Display) -> String {
    format!(
        "cannot upgrade {DIR}: {reason}. Back up local edits, restore the original \
         {DIR}/{MANIFEST} and {DIR}/{LIB}, then retry `forge std add` and reapply your edits."
    )
}

fn generated_files(root: &Path) -> Result<(String, String), String> {
    if !root.symlink_metadata().is_ok_and(|m| m.is_dir()) {
        return Err(conflict(format!("expected a local directory at {DIR}")));
    }
    for name in ["forge-std", "forge-std/src", MANIFEST, LIB] {
        let path = root.join(name);
        let kind = path
            .symlink_metadata()
            .map_err(|e| conflict(format!("{}: {e}", path.display())))?
            .file_type();
        let valid = if matches!(name, MANIFEST | LIB) {
            kind.is_file()
        } else {
            kind.is_dir()
        };
        if !valid {
            return Err(conflict(format!(
                "unexpected file or link at {}",
                path.display()
            )));
        }
    }
    let read = |name| {
        fs::read_to_string(root.join(name))
            .map(|s| s.replace("\r\n", "\n"))
            .map_err(|e| conflict(format!("{DIR}/{name}: {e}")))
    };
    Ok((read(MANIFEST)?, read(LIB)?))
}

// A complete, locally customized bundle needs no replacement. Check the
// feature edges too: an empty "full" or "regex" declaration is insufficient.
fn supports_modules(manifest: &str) -> Result<bool, String> {
    let local = Document::parse(manifest).map_err(conflict)?;
    let required = Document::parse(include_str!(concat!(env!("OUT_DIR"), "/forge-std.toml")))
        .expect("bundled forge-std manifest");
    let Some(features) = local.get("features") else {
        return Ok(false);
    };
    for (name, required) in required["features"].as_table().unwrap() {
        let Some(entries) = features.get(name).and_then(|item| item.as_array()) else {
            return Ok(false);
        };
        for edge in required.as_array().unwrap() {
            if !entries.iter().any(|entry| entry.as_str() == edge.as_str()) {
                return Ok(false);
            }
        }
    }
    for (name, dependency) in required["dependencies"].as_table().unwrap() {
        let path = local
            .get("dependencies")
            .and_then(|d| d.get(name))
            .and_then(|d| d.get("path"))
            .and_then(|v| v.as_str());
        if path != dependency["path"].as_str() {
            return Ok(false);
        }
    }
    Ok(true)
}

// Cargo resolves optional paths even if their features are disabled. An
// existing directory belongs to the project. Never merge into a partial
// crate, or into an unrelated directory with the name of a new crate.
fn check_crates(root: &Path, upgrading: bool) -> Result<(), String> {
    for &(file, _) in FILES {
        let Some(name) = file.strip_suffix("/Cargo.toml") else {
            continue;
        };
        let dir = root.join(name);
        match dir.symlink_metadata() {
            Err(e) if upgrading && e.kind() == io::ErrorKind::NotFound => continue,
            Ok(meta) if meta.is_dir() => {}
            _ => {
                return Err(conflict(format!(
                    "missing or unexpected directory {DIR}/{name}"
                )));
            }
        }
        let manifest = fs::read_to_string(dir.join("Cargo.toml"))
            .map_err(|e| conflict(format!("{DIR}/{file}: {e}")))?;
        let doc = Document::parse(&manifest).map_err(|e| conflict(format!("{DIR}/{file}: {e}")))?;
        if doc
            .get("package")
            .and_then(|p| p.get("name"))
            .and_then(|v| v.as_str())
            != Some(name)
            || !dir.join("src/lib.rs").is_file()
        {
            return Err(conflict(format!(
                "check {DIR}/{file} and {DIR}/{name}/src/lib.rs"
            )));
        }
    }
    Ok(())
}

// Overlay the user's files on a fresh private staging tree. Never follow
// links out of the installation or write through to a user-owned inode.
fn preserve(root: &Path, staged: &Path, relative: &Path) -> io::Result<()> {
    for entry in fs::read_dir(root.join(relative))? {
        let entry = entry?;
        let path = relative.join(entry.file_name());
        if path == Path::new(MANIFEST) || path == Path::new(LIB) {
            continue;
        }
        let to = staged.join(&path);
        let kind = entry.file_type()?;
        if kind.is_dir() {
            fs::create_dir_all(&to)?;
            preserve(root, staged, &path)?;
            fs::set_permissions(to, entry.metadata()?.permissions())?;
        } else if kind.is_file() {
            fs::copy(entry.path(), to)?;
        } else {
            return Err(io::Error::other(format!(
                "unexpected file or link at {}",
                entry.path().display()
            )));
        }
    }
    Ok(())
}

/// Returns true after an upgrade. Cargo must then run even if a requested
/// feature was already written by hand into the consumer's manifest.
pub(super) fn ensure(root: &Path) -> Result<bool, String> {
    let (manifest, lib) = generated_files(root)?;
    if supports_modules(&manifest)? {
        check_crates(root, false)?;
        return Ok(false);
    }
    let digest = crate::hash::hex_of(format!("{manifest}\0{lib}").as_bytes());
    if !ORIGINALS.contains(&digest.as_str()) {
        return Err(conflict(
            "the installed facade is incomplete or locally edited",
        ));
    }
    check_crates(root, true)?;
    let tmp = PrivateDir::new_in(root.parent().unwrap(), "std-upgrade").map_err(conflict)?;
    let staged = tmp.path().join("new");
    write_sources(&staged).map_err(conflict)?;
    preserve(root, &staged, Path::new("")).map_err(conflict)?;
    check_crates(&staged, false)?;
    fs::set_permissions(&staged, root.metadata().map_err(conflict)?.permissions())
        .map_err(conflict)?;
    if generated_files(root)? != (manifest, lib) {
        return Err(conflict("the installed files changed during the upgrade"));
    }
    install(tmp, root).map_err(conflict)?;
    Ok(true)
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn install(tmp: PrivateDir, root: &Path) -> io::Result<()> {
    use std::ffi::CString;
    let new = CString::new(tmp.path().join("new").as_os_str().as_encoded_bytes())?;
    let old = CString::new(root.as_os_str().as_encoded_bytes())?;
    // SAFETY: Both NUL-terminated paths are valid for the duration of the
    // call. A successful exchange leaves the previous tree inside tmp.
    #[cfg(target_os = "linux")]
    let status = unsafe {
        libc::renameat2(
            libc::AT_FDCWD,
            new.as_ptr(),
            libc::AT_FDCWD,
            old.as_ptr(),
            libc::RENAME_EXCHANGE,
        )
    };
    #[cfg(target_os = "macos")]
    let status = unsafe { libc::renamex_np(new.as_ptr(), old.as_ptr(), libc::RENAME_SWAP) };
    if status != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

// Platforms without a directory exchange primitive move only whole trees.
// If both the installation and its rollback fail, retain the original.
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn install(tmp: PrivateDir, root: &Path) -> io::Result<()> {
    let backup = tmp.path().join("original");
    fs::rename(root, &backup)?;
    if let Err(error) = fs::rename(tmp.path().join("new"), root) {
        if let Err(restore) = fs::rename(&backup, root) {
            tmp.keep();
            return Err(io::Error::other(format!(
                "{error}, restore failed ({restore}), original saved in {}",
                backup.display()
            )));
        }
        return Err(error);
    }
    Ok(())
}
