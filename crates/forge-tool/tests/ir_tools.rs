//! The IR tools' command line: `forge gen` writes the module it was asked for,
//! and a count that is not a number is a usage error. An option that takes a
//! value is given once: a second `-o`, `-j`, `-n` or `--target` is a usage
//! error, as in rustc and Cargo, and writes nothing.

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

struct Dir(PathBuf);

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn dir(name: &str) -> Dir {
    let dir = std::env::temp_dir().join(format!("forge-ir-tools-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    Dir(dir)
}

fn text(out: &Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr))
}

#[test]
fn gen_refuses_a_count_that_is_not_a_number() {
    let dir = dir("gen-count");
    let out = dir.0.join("out.fir");
    let run = |args: &[&str]| Command::new(env!("CARGO_BIN_EXE_forge")).arg("gen").arg(&out).args(args).output().unwrap();

    // An argument that is neither the count nor --big is a usage error, and
    // writes nothing (it used to write the default 1000 functions).
    for args in [&["abc"][..], &["1O00"], &["--big", "5x"], &["18446744073709551616"]] {
        let bad = run(args);
        assert_eq!(bad.status.code(), Some(2), "gen {args:?}: {}", text(&bad));
        assert!(text(&bad).contains("usage:"), "gen {args:?}: {}", text(&bad));
        assert!(!out.exists(), "gen {args:?} wrote {}", out.display());
    }

    // A number is the count: one function each, or one diamond segment each.
    let good = run(&["3"]);
    assert!(good.status.success(), "{}", text(&good));
    assert_eq!(fs::read_to_string(&out).unwrap().matches("func @f").count(), 3);

    let good = run(&["2", "--big"]);
    assert!(good.status.success(), "{}", text(&good));
    assert_eq!(fs::read_to_string(&out).unwrap().matches("iconst.i64").count(), 2);
}

#[test]
fn an_ir_tool_option_is_given_once() {
    let dir = dir("option-once");
    let input = dir.0.join("in.fir");
    fs::write(&input, "func @f(i64) -> i64 export {\nblock0(v0: i64):\n  return v0\n}\n").unwrap();
    let run = |args: &[&str]| Command::new(env!("CARGO_BIN_EXE_forge")).args(args).output().unwrap();

    let out_o = dir.0.join("out.o");
    let other_o = dir.0.join("other.o");
    let (out_o, other_o) = (out_o.to_str().unwrap(), other_o.to_str().unwrap());
    let input = input.to_str().unwrap();
    // A second occurrence of a value option is the usage error (exit 2), and
    // the first one's output file is not written either.
    for args in [
        &["compile", input, "-o", out_o, "-o", other_o][..],
        &["compile", input, "-j", "1", "-j", "2", "-o", out_o],
        &["compile", input, "--target", "x86_64-unknown-linux-gnu", "--target=x86_64-unknown-linux-gnu", "-o", out_o],
        &["bench", input, "-n", "1", "-n", "2"],
    ] {
        let out = run(args);
        assert_eq!(out.status.code(), Some(2), "{args:?}: {}", text(&out));
        assert!(text(&out).contains("usage:"), "{args:?}: {}", text(&out));
        assert!(!dir.0.join("out.o").exists(), "{args:?} wrote out.o");
        assert!(!dir.0.join("other.o").exists(), "{args:?} wrote other.o");
    }

    // Each once still works, and -O may repeat: one setting, the last wins.
    let out = run(&["compile", input, "-o", out_o, "-O2", "-O3"]);
    assert!(out.status.success(), "{}", text(&out));
    assert!(dir.0.join("out.o").exists());
}
