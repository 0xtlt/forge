//! `forge help CMD` for a command Forge answers itself is `forge CMD --help`,
//! not cargo's `help`, which knows no such command.

use std::process::{Command, Output};

fn forge(home: &std::path::Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_forge"))
        .args(args)
        .current_dir(home)
        .env("FORGE_HOME", home)
        .env("FORGE_CARGO", "forge-test-no-such-cargo")
        .output()
        .unwrap()
}

#[test]
fn help_for_a_forge_command_prints_its_usage() {
    let home = std::env::temp_dir().join(format!("forge-help-command-{}", std::process::id()));
    std::fs::create_dir_all(&home).unwrap();
    for cmd in [
        "store", "worktree", "du", "dist", "cross", "setup", "doctor", "self-update", "audit", "unused", "outdated", "size",
        "bloat", "timings", "watch", "docker",
    ] {
        let help = forge(&home, &["help", cmd]);
        let flag = forge(&home, &[cmd, "--help"]);
        let err = String::from_utf8_lossy(&help.stderr);
        assert_eq!(help.status.code(), flag.status.code(), "forge help {cmd}: {err}");
        assert_eq!((help.stdout, help.stderr), (flag.stdout, flag.stderr), "forge help {cmd}");
    }
    let _ = std::fs::remove_dir_all(home);
}
