//! `forge --help`, `-h` and `help` print the usage on stdout and exit 0, as
//! cargo does; a bad option is still a usage error on stderr with status 2.

use std::process::{Command, Output};

fn forge(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_forge"))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn help_prints_the_usage_to_stdout_and_exits_zero() {
    for args in [&["--help"][..], &["-h"], &["help"]] {
        let out = forge(args);
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(0), "{args:?}: {err}");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains("usage:") && stdout.contains("forge gen out.fir"),
            "{args:?}: {stdout}"
        );
        assert!(out.stderr.is_empty(), "{args:?}: {err}");
    }
}

#[test]
fn a_bad_option_is_still_a_usage_error() {
    let out = forge(&["gen", "--bogus"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(
        out.stdout.is_empty(),
        "{}",
        String::from_utf8_lossy(&out.stdout)
    );
    assert!(String::from_utf8_lossy(&out.stderr).contains("usage:"));
}
