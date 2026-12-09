//! `forge size --help` (and its alias `forge bloat`) prints the usage to
//! stdout, as cargo and the other forge commands do; errors stay on stderr.

use std::process::{Command, Output};

fn forge(home: &std::path::Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_forge")).args(args).env("FORGE_HOME", home).output().unwrap()
}

#[test]
fn size_help_goes_to_stdout() {
    let home = std::env::temp_dir().join(format!("forge-size-help-{}", std::process::id()));
    for args in [["size", "--help"], ["size", "-h"], ["bloat", "--help"]] {
        let out = forge(&home, &args);
        let (stdout, stderr) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert_eq!(out.status.code(), Some(0), "{args:?}: {stderr}");
        assert!(stdout.starts_with("usage: forge size"), "{args:?}\nstdout: {stdout}\nstderr: {stderr}");
        assert_eq!(stderr, "", "{args:?}");
    }
    let out = forge(&home, &["size", "--bogus"]);
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(String::from_utf8_lossy(&out.stdout), "");
    assert!(String::from_utf8_lossy(&out.stderr).contains("unknown option --bogus"));
    let _ = std::fs::remove_dir_all(home);
}
