//! Shared version gate for the installed-compiler integration tests.

use std::path::PathBuf;
use std::process::Command;

pub fn compiler() -> Option<PathBuf> {
    let explicit = std::env::var_os("FORGE_BLOOD_BIN");
    let path = PathBuf::from(explicit.clone().unwrap_or_else(|| "blood".into()));
    if read_only(&path).is_none() {
        assert!(
            explicit.is_none(),
            "expected Blood v0.0.28, v0.0.26, v0.0.25 or v0.0.19 at {}",
            path.display()
        );
        return None;
    }
    Some(path.canonicalize().unwrap_or(path))
}

/// Blood fingerprints the physical path of `ld`. The macOS launchers in
/// `/usr/bin` are hard links, so the same file can resolve as `cc` or `ld`
/// between builds. Use the selected toolchain's distinct executables.
#[cfg(target_os = "macos")]
pub fn use_xcode(cmd: &mut Command) {
    use std::env;
    use std::ffi::OsString;
    use std::sync::OnceLock;

    fn xcrun(args: &[&str]) -> PathBuf {
        let out = Command::new("/usr/bin/xcrun").args(args).output().unwrap();
        assert!(out.status.success(), "{out:?}");
        PathBuf::from(std::str::from_utf8(&out.stdout).unwrap().trim_end())
    }

    static TOOLS: OnceLock<(OsString, PathBuf)> = OnceLock::new();
    let (path, sdk) = TOOLS.get_or_init(|| {
        let ld = xcrun(&["--find", "ld"]);
        let bin = ld.parent().unwrap().to_owned();
        let path = env::var_os("PATH").unwrap();
        let dirs = std::iter::once(bin).chain(env::split_paths(&path));
        // Direct Clang invocations also bypass the launcher's SDK selection.
        let sdk = env::var_os("SDKROOT")
            .map(PathBuf::from)
            .unwrap_or_else(|| xcrun(&["--sdk", "macosx", "--show-sdk-path"]));
        (env::join_paths(dirs).unwrap(), sdk)
    });
    cmd.env("PATH", path).env("SDKROOT", sdk);
}

/// The CLI flag that requires an existing accepted head.
pub fn read_only(path: &std::path::Path) -> Option<&'static str> {
    let v = Command::new(path).arg("--version").output().ok()?;
    if !v.status.success() {
        return None;
    }
    let text = [v.stdout, v.stderr].concat();
    if text.starts_with(b"blood 0.0.28 ")
        || text.starts_with(b"blood 0.0.26 ")
        || text.starts_with(b"blood 0.0.25 ")
    {
        Some("--read-only-store")
    } else if text.starts_with(b"blood 0.0.19 ") {
        Some("--frozen")
    } else {
        None
    }
}
