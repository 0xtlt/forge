#!/usr/bin/env python3
"""Additional checks for the native ABI and the two large Miri workloads."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--suite", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
repo, suite, out = (p.resolve() for p in (args.repo, args.suite, args.out))
out.mkdir(exist_ok=True, parents=True)
if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=suite, text=True).strip() != \
        "1ef36fa01286573e846ac449e8683f8833c5b26a":
    raise ValueError("use the pinned JSONTestSuite revision")

with tempfile.TemporaryDirectory() as work:
    root = Path(work)
    env = dict(os.environ)
    env.update(CARGO_TARGET_DIR=str(root / "target"), CARGO_PROFILE_DEV_OPT_LEVEL="0",
               CARGO_BUILD_JOBS="2", MIRIFLAGS="-Zmiri-strict-provenance",
               ASAN_OPTIONS="detect_leaks=1:halt_on_error=1", UBSAN_OPTIONS="halt_on_error=1")

    def run(label, cmd, cwd=repo):
        print(label, flush=True)
        with (out / f"{label}.log").open("w") as log:
            print("$", *cmd, file=log, flush=True)
            subprocess.run(cmd, check=True, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)

    run("sanitizer-library", ["cargo", "build", "--release", "--locked", "-p", "forge-std-json"])
    lib = root / "target/release"
    run("sanitizer-c-build", ["cc", "-std=c11", "-pedantic", "-Wall", "-Wextra", "-Werror",
        "-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-Iinclude", "examples/event.c",
        f"-L{lib}", "-lforge_std_json", f"-Wl,-rpath,{lib}", "-o", root / "c-asan"],
        cwd=repo / "crates/forge-std-json")
    run("sanitizer-c", [root / "c-asan"])

    # Embed the data at compile time. The interpreter retains its usual
    # filesystem isolation while exercising the same 318 byte slices.
    probe = root / "embedded"
    (probe / "src").mkdir(parents=True)
    (probe / "Cargo.toml").write_text(f'''[package]
name = "embedded-suite"
version = "0.1.0"
edition = "2021"
[workspace]
[dependencies]
forge-json = {{ path = "{repo}/crates/forge-json", default-features = false }}
''')
    fixtures = sorted((suite / "test_parsing").glob("*.json"))
    assert len(fixtures) == 318
    with (probe / "src/main.rs").open("w") as f:
        f.write('const TESTS: &[(&str, &[u8])] = &[\n')
        for path in fixtures:
            f.write(f'({json.dumps(path.name)}, include_bytes!({json.dumps(str(path))})),\n')
        f.write('''];
fn main() {
    let mut counts = [0; 4];
    for &(name, data) in TESTS {
        let ok = forge_json::validate(data).is_ok();
        match name.as_bytes()[0] {
            b'y' => { assert!(ok, "rejected {name}"); counts[0] += 1; }
            b'n' => { assert!(!ok, "accepted {name}"); counts[1] += 1; }
            b'i' => counts[2 + usize::from(ok)] += 1,
            _ => panic!("unexpected case: {name}"),
        }
    }
    assert_eq!(counts,[95,188,25,10]);
    println!("Miri valid, invalid, optional rejected and optional accepted: {counts:?}");
}
''')
    run("miri-corpus", ["cargo", "miri", "run", "--offline"], cwd=probe)
    run("miri-edits", ["cargo", "miri", "test", "--locked", "-p", "forge-json",
                       "--test", "ordered", "--", "--ignored", "ordered_matches_general"])
print("Extra checks passed.")
