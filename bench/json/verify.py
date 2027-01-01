#!/usr/bin/env python3
"""Exercise the codec, optional packaging, ABI and independent JSON reference."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
SPEC = "1ef36fa01286573e846ac449e8683f8833c5b26a"
CODEC = ["-p", "forge-json", "-p", "forge-rt"]
ALL = [*CODEC, "-p", "forge-std", "-p", "forge-std-json", "-p", "forge-serde-derive",
       "-p", "forge-serde", "-p", "forge-yaml", "-p", "forge-toml"]


def verify(args, tmp):
    repo = args.repo.resolve()
    forge = (args.forge or repo / "target/release/forge").resolve()
    suite = args.suite.resolve() if args.suite else tmp / "suite"
    env = os.environ.copy()
    env.update(CARGO_BUILD_JOBS="2", RUST_TEST_THREADS="2", FORGE_THREADS="2",
               FORGE_JOBS="2", FORGE_CODEGEN_THREADS="2", FORGE_SCHEDULER="0",
               FORGE_HOME=str(tmp / "forge-home"), FORGE_STORE=str(tmp / "store"),
               FORGE_NO_LLVM_FALLBACK="1", JSON_TEST_SUITE=str(suite / "test_parsing"))
    args.out.mkdir(exist_ok=True, parents=True)

    def invoke(label, cmd, *, cwd=repo, target="cargo", **extra):
        print(label, flush=True)
        local = dict(env, CARGO_TARGET_DIR=str(tmp / target), **extra)
        with (args.out / (label + ".log")).open("w") as log:
            print("$", *cmd, file=log, flush=True)
            p = subprocess.run(cmd, cwd=cwd, env=local, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            log.write(p.stdout)
            if p.returncode:
                raise RuntimeError(f"{label} failed\n{p.stdout[-3000:]}")
            return p.stdout

    if not args.suite:
        invoke("suite-init", ["git", "init", "-q", suite])
        invoke("suite-fetch", ["git", "fetch", "--depth=1",
               "https://github.com/nst/JSONTestSuite.git", SPEC], cwd=suite)
        invoke("suite-checkout", ["git", "checkout", "--detach", "FETCH_HEAD"], cwd=suite)
    if invoke("suite-revision", ["git", "rev-parse", "HEAD"], cwd=suite).strip() != SPEC:
        raise ValueError(f"expected JSONTestSuite at {SPEC}")
    invoke("native", ["cargo", "test", "--locked", *ALL, "--", "--nocapture"])
    invoke("portable", ["cargo", "test", "--locked", *CODEC,
                       "--features", "forge-json/portable", "--", "--nocapture"])
    invoke("without-derive", ["cargo", "test", "--locked", "-p", "forge-json",
                             "--no-default-features"])
    invoke("clippy", ["cargo", "clippy", "--locked", *ALL, "--all-targets", "--", "-D", "warnings"])
    invoke("clippy-portable", ["cargo", "clippy", "--locked", "-p", "forge-json",
                              "--all-features", "--all-targets", "--", "-D", "warnings"])
    for target in args.check_target:
        invoke("check-" + target, ["cargo", "check", "--locked", "--target", target, *ALL])
    invoke("forge", [forge, "test", "--locked", "--offline", "--no-llvm-fallback",
                     *ALL, "--lib", "--tests", "--", "--nocapture"], target="native-forge")
    if args.avx2:
        invoke("avx2", ["cargo", "test", "--locked", *CODEC, "--tests", "--", "--nocapture"],
               RUSTFLAGS="-C target-feature=+avx2", target="avx2")
    if args.arm_runner:
        invoke("arm-neon", ["cargo", "test", "--locked", *CODEC, "--tests",
                            "--target", "aarch64-unknown-linux-musl", "--", "--nocapture"],
               CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_LINKER="rust-lld",
               CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_RUNNER=str(args.arm_runner.resolve()))
    if args.miri:
        invoke("miri", ["cargo", "miri", "test", "--locked", *CODEC, "-p", "forge-std-json",
                        "--lib", "--tests"], target="miri",
               CARGO_PROFILE_DEV_OPT_LEVEL="0", MIRIFLAGS="-Zmiri-strict-provenance")

    invoke("abi-build", ["cargo", "build", "--release", "--locked", "-p", "forge-std-json"])
    native = repo / "crates/forge-std-json"
    libs = tmp / "cargo/release"
    flags = ["-pedantic", "-Wall", "-Wextra", "-Werror", "-Iinclude", "examples/event.c"]
    invoke("abi-c-build", ["cc", "-std=c11", *flags, f"-L{libs}", "-lforge_std_json",
                           f"-Wl,-rpath,{libs}", "-o", tmp / "event-c"], cwd=native)
    invoke("abi-c", [tmp / "event-c"])
    invoke("abi-cxx-build", ["c++", "-x", "c++", "-std=c++11", *flags, "-x", "none",
                             libs / "libforge_std_json.a", "-ldl", "-lpthread", "-lm",
                             "-o", tmp / "event-cxx"], cwd=native)
    invoke("abi-cxx", [tmp / "event-cxx"])

    probe = tmp / "differential"
    (probe / "src").mkdir(parents=True)
    (probe / "Cargo.toml").write_text(f'''[package]
name = "differential"
version = "0.1.0"
edition = "2021"
[workspace]
[dependencies]
serde_json = {{ version = "=1.0.157", features = ["arbitrary_precision"] }}
forge-json = {{ path = "{repo}/crates/forge-json" }}
''')
    shutil.copyfile(HERE / "differential.rs", probe / "src/main.rs")
    pin = args.out / "differential.lock"
    if pin.exists():
        shutil.copyfile(pin, probe / "Cargo.lock")
    else:
        invoke("differential-resolve", ["cargo", "generate-lockfile"], cwd=probe)
        shutil.copyfile(probe / "Cargo.lock", pin)
    invoke("differential", ["cargo", "run", "--release", "--locked"], cwd=probe)
    invoke("differential-forge", [forge, "run", "--release", "--locked", "--offline",
                                 "--no-llvm-fallback"], cwd=probe, target="native-forge")

    app = tmp / "consumer"
    (app / "src").mkdir(parents=True)
    (app / "Cargo.toml").write_text('[package]\nname="app"\nversion="0.1.0"\nedition="2021"\n')
    doc = (repo / "docs/json.md").read_text()
    example = re.search("```rust\\n(.*?)```", doc, re.S).group(1)
    (app / "src/main.rs").write_text(example)
    invoke("add", [forge, "std", "add", "json"], cwd=app)
    cargo = ["cargo", "+" + args.stable] if args.stable else ["cargo"]
    invoke("consumer-version", [*cargo, "-V"], cwd=app)
    installed = invoke("tree", [*cargo, "tree", "--locked", "--offline"], cwd=app)
    if "registry+" in (app / "Cargo.lock").read_text() or "forge-serde-derive" not in installed:
        raise ValueError("unexpected consumer dependency graph")
    result = invoke("consumer", [*cargo, "run", "--locked", "--offline"],
                    cwd=app, target="stable")
    if '{"id":"7","type":"Push","created_at":"2026-01-01T00:00:00Z","public":false}' not in result:
        raise ValueError("documentation example failed")
    print("All checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--repo", type=Path, default=HERE.parents[1])
    parser.add_argument("--forge", type=Path)
    parser.add_argument("--suite", type=Path, help="existing JSONTestSuite repository")
    parser.add_argument("--stable", help="installed stable toolchain for the offline consumer")
    parser.add_argument("--avx2", action="store_true", help="requires an AVX2 host")
    parser.add_argument("--arm-runner", type=Path, help="path to qemu-aarch64")
    parser.add_argument("--miri", action="store_true")
    parser.add_argument("--check-target", action="append", default=[],
                        help="additional installed target to type-check")
    with tempfile.TemporaryDirectory() as directory:
        verify(parser.parse_args(), Path(directory))
