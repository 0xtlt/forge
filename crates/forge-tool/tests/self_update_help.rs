//! `forge self-update --help` prints the usage to stdout, as cargo and the
//! other forge commands do; a bad argument still goes to stderr.

use std::process::{Command, Output};

fn forge(home: &std::path::Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_forge")).args(args).env("FORGE_HOME", home).env("FORGE_OFFLINE", "1").output().unwrap()
}

#[test]
fn self_update_help_goes_to_stdout() {
    let home = std::env::temp_dir().join(format!("forge-self-update-help-{}", std::process::id()));
    for args in [["self-update", "--help"], ["self-update", "-h"]] {
        let out = forge(&home, &args);
        let (stdout, stderr) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert_eq!(out.status.code(), Some(0), "{args:?}: {stderr}");
        assert!(stdout.starts_with("usage: forge self-update"), "{args:?}\nstdout: {stdout}\nstderr: {stderr}");
        assert_eq!(stderr, "", "{args:?}");
    }
    let out = forge(&home, &["self-update", "--bogus"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(String::from_utf8_lossy(&out.stdout), "");
    assert!(stderr.contains("unknown argument: --bogus") && stderr.contains("usage: forge self-update"), "{stderr}");
    let _ = std::fs::remove_dir_all(home);
}
