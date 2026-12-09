#![cfg(unix)]

use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

/// Write an executable file via a short-lived child process so the Rust test
/// runner never holds a writable fd to it. On Linux, a sibling test thread's
/// concurrent `fork()` can briefly inherit an in-process writable fd before
/// `exec()` closes it, causing `execve()` on the new script to fail with
/// `ETXTBSY`.
pub fn write_executable(path: &Path, content: &str) {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).unwrap();
    }
    let mut child = Command::new("/bin/sh")
        .args([
            "-c",
            "case \"$1\" in /*) dst=\"$1\" ;; *) dst=\"./$1\" ;; esac; tmp=\"$dst.$$.tmp\"; cat > \"$tmp\" && chmod 755 \"$tmp\" && mv -f \"$tmp\" \"$dst\" || { rm -f \"$tmp\"; exit 1; }",
            "_",
        ])
        .arg(path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let mut stdin = child.stdin.take().unwrap();
        stdin.write_all(content.as_bytes()).unwrap();
    }
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "failed to write executable {}: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
}
