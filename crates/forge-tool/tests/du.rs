//! `forge du` counts each inode once, like `du` does across its arguments.
#![cfg(unix)]

use std::fs;
use std::path::Path;
use std::process::Command;

const FORGE: &str = env!("CARGO_BIN_EXE_forge");

/// A file hard-linked into two operands is one file on disk: `du` counts it once in the whole
/// invocation (`du -c a b`), and so must `forge du`.
#[test]
fn a_hard_link_is_counted_once_across_directory_arguments() {
    let dir = std::env::temp_dir().join(format!("forge-du-hardlink-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let (a, b) = (dir.join("a"), dir.join("b"));
    fs::create_dir_all(&a).unwrap();
    fs::create_dir_all(&b).unwrap();
    fs::write(a.join("file"), vec![7u8; 128 * 1024]).unwrap();
    fs::hard_link(a.join("file"), b.join("file")).unwrap();

    let out = Command::new(FORGE).arg("du").arg(&a).arg(&b).output().unwrap();
    assert!(out.status.success(), "forge du failed: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let line = |dir: &Path| {
        stdout
            .lines()
            .find(|line| line.starts_with(&format!("{}:", dir.display())))
            .unwrap_or_else(|| panic!("no line for {} in {stdout}", dir.display()))
            .to_owned()
    };
    // The first operand owns the file; the second only has the link.
    assert!(!line(&a).starts_with(&format!("{}: 0 B", a.display())), "{stdout}");
    assert!(line(&b).starts_with(&format!("{}: 0 B", b.display())), "{stdout}");
    fs::remove_dir_all(&dir).unwrap();
}
