//! IR CLI tools (`gen`, `compile`, `opt`, `disasm`, `bench`): option validation, `-o -`, and `.fir` routing.

mod common;

use common::{FORGE, Sandbox, combined, stderr, stdout};
use std::fs;
use std::path::Path;
use std::process::Command;

const FIR: &str = "func @f(i64) -> i64 export {\nblock0(v0: i64):\n  return v0\n}\n";

fn files(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    names.sort();
    names
}

#[test]
fn ir_tools_validation_stdout_and_happy_paths() {
    let sb = Sandbox::new("ir-tools");
    sb.write("f.fir", FIR);
    let run = |args: &[&str]| Command::new(FORGE).args(args).current_dir(sb.path()).output().unwrap();
    let target = "--target=x86_64-unknown-linux-gnu";

    // Reject invalid counts, repeated value options, and unread options/extra args without writing anything.
    for args in [
        &["gen", "out.fir", "abc"][..],
        &["gen", "out.fir", "--big", "5x"],
        &["gen", "out.fir", "18446744073709551616"],
        &["compile", "f.fir", "-o", "a.o", "-o", "b.o"],
        &["compile", "f.fir", "-j", "1", "-j", "2", "-o", "a.o"],
        &["compile", "f.fir", target, target, "-o", "a.o"],
        &["bench", "f.fir", "-n", "1", "-n", "2"],
        &["compile", "f.fir", "out.o"],
        &["compile", "f.fir", "-n", "3"],
        &["disasm", "f.fir", "-o", "out.o"],
        &["opt", "f.fir", "-o", "out.opt"],
        &["opt", "f.fir", "--verify"],
        &["bench", "f.fir", "-o", "out.o"],
        &["gen", "g.fir", "--verify"],
        &["gen", "g.fir", "-O2"],
        &["gen", "g.fir", "3", "4"],
        &["gen", "g.fir", "--big", "--big"],
    ] {
        let out = run(args);
        assert_eq!(out.status.code(), Some(2), "{args:?}: {}", combined(&out));
        assert!(out.stdout.is_empty() && combined(&out).contains("usage:") && files(sb.path()) == ["f.fir"], "{args:?}: {}", combined(&out));
    }

    // `-o -` and `gen -` write to stdout without creating a `-` file; `./-` writes the file.
    assert!(run(&["compile", "f.fir", "-o", "f.o", "-O2", "-O3"]).status.success());
    let obj = fs::read(sb.join("f.o")).unwrap();
    let piped = run(&["compile", "f.fir", "-o", "-", "-O2", "-O3"]);
    assert!(piped.status.success() && piped.stdout == obj && files(sb.path()) == ["f.fir", "f.o"]);
    let gen_out = run(&["gen", "-", "2"]);
    assert!(gen_out.status.success() && stdout(&gen_out).matches("func @f").count() == 2 && files(sb.path()) == ["f.fir", "f.o"]);
    let dash = run(&["compile", "f.fir", "-o", "./-", "-O2", "-O3"]);
    assert!(dash.status.success() && dash.stdout.is_empty() && fs::read(sb.join("-")).unwrap() == obj);

    // Valid flags for every subcommand.
    assert!(run(&["compile", "f.fir", "-o", "out.o", "-O1", "--verify", target, "-j", "2"]).status.success() && sb.join("out.o").is_file());
    assert!(stdout(&run(&["opt", "f.fir", "-O2"])).contains("func @f"));
    assert!(stdout(&run(&["bench", "f.fir", "-O2", target, "-j", "1", "-n", "1"])).contains("functions"));
    assert!(run(&["gen", "g.fir", "3", "--big"]).status.success());
    assert_eq!(fs::read_to_string(sb.join("g.fir")).unwrap().matches("iconst.i64").count(), 3);
}

#[cfg(unix)]
#[test]
fn bench_routes_fir_after_flags_to_ir_tool_and_after_double_dash_to_cargo() {
    let sb = Sandbox::new("bench-ir");
    let cargo = sb.join("cargo");
    common::fake_script(&cargo, "echo cargo was called >&2\nexit 42");
    sb.write("x.fir", FIR);
    let run = |args: &[&str]| {
        let mut cmd = Command::new(FORGE);
        common::clean_env(&mut cmd);
        cmd.args(args).current_dir(sb.path()).env("FORGE_CARGO", &cargo).env("FORGE_HOME", sb.home()).env("FORGE_NATIVE_CACHE", "0").output().unwrap()
    };

    let ir = run(&["bench", "-O2", "-n", "1", "x.fir"]);
    assert!(ir.status.success() && stdout(&ir).contains("functions") && !stderr(&ir).contains("cargo was called"), "{}", combined(&ir));
    let cg = run(&["bench", "--", "x.fir"]);
    assert!(!cg.status.success() && !stdout(&cg).contains("functions") && (stderr(&cg).contains("cargo was called") || stderr(&cg).contains("FORGE_CARGO")), "{}", combined(&cg));
}
