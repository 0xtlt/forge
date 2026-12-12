//! `forge worktree` where it is not available: Forge says so instead of
//! handing the command to cargo, which only knows it has no such command.
#![cfg(not(unix))]

use std::process::Command;

#[test]
fn worktree_seed_says_it_is_unix_only() {
    let home = std::env::temp_dir().join(format!("forge-worktree-unsupported-{}", std::process::id()));
    let out = Command::new(env!("CARGO_BIN_EXE_forge"))
        .args(["worktree", "seed"])
        .env("FORGE_HOME", &home)
        .env("FORGE_CARGO", "forge-test-no-such-cargo")
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(err.contains("only available on Unix"), "{err}");
    let _ = std::fs::remove_dir_all(home);
}
