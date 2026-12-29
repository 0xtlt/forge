//! Shared version gate for the installed-compiler integration tests.

use std::path::PathBuf;
use std::process::Command;

pub fn compiler() -> Option<PathBuf> {
    let explicit = std::env::var_os("FORGE_BLOOD_BIN");
    let path = PathBuf::from(explicit.clone().unwrap_or_else(|| "blood".into()));
    if read_only(&path).is_none() {
        assert!(
            explicit.is_none(),
            "expected Blood v0.0.25 or v0.0.19 at {}",
            path.display()
        );
        return None;
    }
    Some(path.canonicalize().unwrap_or(path))
}

/// The CLI flag that requires an existing accepted head.
pub fn read_only(path: &std::path::Path) -> Option<&'static str> {
    let v = Command::new(path).arg("--version").output().ok()?;
    if !v.status.success() {
        return None;
    }
    let text = [v.stdout, v.stderr].concat();
    if text.starts_with(b"blood 0.0.25 ") {
        Some("--read-only-store")
    } else if text.starts_with(b"blood 0.0.19 ") {
        Some("--frozen")
    } else {
        None
    }
}
