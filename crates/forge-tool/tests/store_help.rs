//! `-h` / `--help` after a `forge store` subcommand prints its usage and
//! runs nothing.

use std::fs;
use std::process::Command;

#[test]
fn store_subcommands_print_their_usage_for_help() {
    let home = std::env::temp_dir().join(format!("forge-store-help-{}", std::process::id()));
    let _ = fs::remove_dir_all(&home);
    // Something `gc --all` would remove, were it run.
    let blob = home.join("store/v2/blobs/ab/keep");
    fs::create_dir_all(blob.parent().unwrap()).unwrap();
    fs::write(&blob, b"keep").unwrap();
    for (args, usage) in [
        (&["gc", "--help"][..], "usage: forge store gc [--older-than DAYS]"),
        (&["gc", "--all", "-h"], "usage: forge store gc [--older-than DAYS]"),
        (&["verify", "--help"], "usage: forge store verify [--dry-run]"),
        (&["status", "-h"], "usage: forge store status"),
        (&["path", "--help"], "usage: forge store path"),
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_forge"))
            .arg("store")
            .args(args)
            .current_dir(&home)
            .env("FORGE_HOME", &home)
            .env_remove("FORGE_STORE")
            .output()
            .unwrap();
        let (stdout, stderr) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert_eq!(out.status.code(), Some(0), "{args:?}: {stdout}{stderr}");
        assert!(stdout.starts_with(usage), "{args:?}: {stdout}{stderr}");
        assert!(stderr.is_empty(), "{args:?}: {stderr}");
        assert!(blob.exists(), "{args:?} ran the command");
    }
    let _ = fs::remove_dir_all(home);
}
