//! `forge worktree --help` prints the usage to stdout and exits 0, as
//! `forge worktree seed --help` does; a missing or unknown subcommand is
//! still an error.
#![cfg(unix)]

use std::process::{Command, Output};

fn forge(home: &std::path::Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_forge")).args(args).env("FORGE_HOME", home).output().unwrap()
}

#[test]
fn worktree_help_goes_to_stdout() {
    let home = std::env::temp_dir().join(format!("forge-worktree-help-{}", std::process::id()));
    for args in [&["worktree", "--help"][..], &["worktree", "-h"], &["worktree", "seed", "--help"]] {
        let out = forge(&home, args);
        let (stdout, stderr) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert_eq!(out.status.code(), Some(0), "{args:?}: {stderr}");
        assert!(stdout.starts_with("usage: forge worktree seed"), "{args:?}\nstdout: {stdout}\nstderr: {stderr}");
        assert_eq!(stderr, "", "{args:?}");
    }
    for args in [&["worktree"][..], &["worktree", "bogus"], &["worktree", "--help", "seed"]] {
        let out = forge(&home, args);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{args:?}: {stderr}");
        assert_eq!(String::from_utf8_lossy(&out.stdout), "", "{args:?}");
        assert!(stderr.starts_with("usage: forge worktree seed"), "{args:?}: {stderr}");
    }
    let _ = std::fs::remove_dir_all(home);
}
