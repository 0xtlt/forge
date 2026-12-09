//! `forge store s3 check --help` prints the usage and contacts nothing, as
//! `forge store s3 --help` does; other extra arguments are still an error.

use std::process::{Command, Output};

fn forge(home: &std::path::Path, args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_forge"));
    cmd.args(args).env("FORGE_HOME", home).env("FORGE_OFFLINE", "1");
    for (name, _) in std::env::vars_os() {
        if name.to_string_lossy().starts_with("FORGE_STORE_S3") {
            cmd.env_remove(name);
        }
    }
    cmd.output().unwrap()
}

#[test]
fn s3_check_help_prints_the_usage() {
    let home = std::env::temp_dir().join(format!("forge-s3-help-{}", std::process::id()));
    for args in [&["store", "s3", "check", "--help"][..], &["store", "s3", "check", "-h"], &["store", "s3", "--help"]] {
        let out = forge(&home, args);
        let (stdout, stderr) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert_eq!(out.status.code(), Some(0), "{args:?}: {stderr}");
        assert_eq!(stdout, "usage: forge store s3 check\n", "{args:?}: {stderr}");
        assert_eq!(stderr, "", "{args:?}");
    }
    let out = forge(&home, &["store", "s3", "check", "--bogus"]);
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(String::from_utf8_lossy(&out.stdout), "");
    assert_eq!(String::from_utf8_lossy(&out.stderr), "usage: forge store s3 check\n");
    let _ = std::fs::remove_dir_all(home);
}
