//! The IR tools' command line: `forge gen` writes the module it was asked for,
//! and a count that is not a number is a usage error.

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
