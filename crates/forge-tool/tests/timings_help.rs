//! `forge timings --help` prints the usage to stdout, as cargo and the other
//! forge commands do; errors stay on stderr.

use std::process::{Command, Output};

fn forge(home: &std::path::Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_forge")).args(args).env("FORGE_HOME", home).output().unwrap()
}

#[test]
fn timings_help_goes_to_stdout() {
    let home = std::env::temp_dir().join(format!("forge-timings-help-{}", std::process::id()));
    for args in [["timings", "--help"], ["timings", "-h"]] {
        let out = forge(&home, &args);
        let (stdout, stderr) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert_eq!(out.status.code(), Some(0), "{args:?}: {stderr}");
        assert!(stdout.starts_with("usage: forge timings"), "{args:?}\nstdout: {stdout}\nstderr: {stderr}");
        assert_eq!(stderr, "", "{args:?}");
    }
    let _ = std::fs::remove_dir_all(home);
}
