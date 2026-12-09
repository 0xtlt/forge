//! `forge audit --help` prints the usage to stdout, as cargo and the other
//! forge commands do, and errors keep it on stderr.

use std::process::Command;

#[test]
fn audit_help_goes_to_stdout() {
    let home = std::env::temp_dir().join(format!("forge-audit-help-{}", std::process::id()));
    for help in ["--help", "-h"] {
        let out = Command::new(env!("CARGO_BIN_EXE_forge")).args(["audit", help]).env("FORGE_HOME", &home).output().unwrap();
        let (stdout, stderr) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert_eq!(out.status.code(), Some(0), "{stderr}");
        assert!(stdout.starts_with("usage: forge audit"), "stdout: {stdout}\nstderr: {stderr}");
        assert_eq!(stderr, "");
    }
    let out = Command::new(env!("CARGO_BIN_EXE_forge")).args(["audit", "--frobnicate"]).env("FORGE_HOME", &home).output().unwrap();
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(String::from_utf8_lossy(&out.stdout), "");
    assert!(String::from_utf8_lossy(&out.stderr).contains("usage: forge audit"));
    let _ = std::fs::remove_dir_all(home);
}
