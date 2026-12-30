"""Shared setup for isolated, ordinary Rust consumers of each library."""
import csv
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
from time import perf_counter_ns

from project import project

CASES = ("serde-owned", "serde-borrow", "json-compact", "json-owned",
         "json-borrow", "std-compact", "all-compact", "simd-owned")
TOOLS = ("cargo", "forge")


def output(cmd, cwd=None, env=None):
    return subprocess.check_output(cmd, cwd=cwd, env=env, text=True).strip()


class Harness:
    def __init__(self, args):
        self.args = args
        self.repo = args.repo.resolve()
        self.out = args.out.resolve()
        self.work = args.work.resolve()
        self.data = (args.data or self.work / "data").resolve()
        self.forge = (args.forge or self.repo / "target/release/forge").resolve()
        self.log_dir = self.out / "logs"
        self.locks = self.out / "locks"
        for path in (self.work, self.log_dir, self.locks):
            path.mkdir(exist_ok=True, parents=True)
        self.env = os.environ.copy()
        for key in ("CARGO_TARGET_DIR", "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER",
                    "RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "FORGE_STORE",
                    "CARGO_PROFILE_DEV_DEBUG", "CARGO_PROFILE_TEST_DEBUG"):
            self.env.pop(key, None)
        self.env.update(CARGO_BUILD_JOBS="2", FORGE_JOBS="2", FORGE_THREADS="2",
                        FORGE_CODEGEN_THREADS="2", FORGE_SCHEDULER="0",
                        FORGE_NO_LLVM_FALLBACK="1", FORGE_HOME=str(self.work / "forge-home"))

    def info(self):
        def version(*args):
            return output(args, cwd=self.repo, env=self.env)
        info = {
            "rustc": version("rustc", "-vV"), "cargo": version("cargo", "-V"),
            "forge": version(self.forge, "--version"),
            "source": version("git", "rev-parse", "HEAD"),
            "strip": version("strip", "--version").splitlines()[0],
            "blocks": self.args.blocks, "rounds": self.args.rounds,
            "build_rounds": self.args.build_rounds, "cases": self.args.cases,
            "seed_builds": 137019, "seed_runtime": 20260101,
            "platform": platform.platform(), "jobs": 2, "nice": os.nice(0),
            "cpu": self.args.cpu, "strict_forge_backend": True,
            "compiler_flags": ["--release", "--locked", "--offline"],
        }
        if Path("/proc/cpuinfo").exists():
            info["processor"] = next(line.split(":", 1)[1].strip()
                                     for line in Path("/proc/cpuinfo").read_text().splitlines()
                                     if line.startswith("model name"))
        (self.out / "environment.json").write_text(json.dumps(info, indent=2) + "\n")

    def invoke(self, cmd, path, log, *, store=None, target=None):
        env = self.env.copy()
        if target is not None:
            env["CARGO_TARGET_DIR"] = str(target)
        if store is not None:
            env["FORGE_STORE"] = str(store)
        start = perf_counter_ns()
        p = subprocess.run(cmd, cwd=path, env=env, text=True, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT)
        elapsed = perf_counter_ns() - start
        (self.log_dir / f"{log}.log").write_text("$ " + " ".join(map(str, cmd)) + "\n" + p.stdout)
        if p.returncode:
            raise RuntimeError(f"{log} failed\n{p.stdout[-2500:]}")
        return elapsed, p.stdout

    def prepare(self, dest, case, main, label):
        backend, storage = case.split("-")
        bundled = backend in ("all", "std")
        project(dest, self.repo, "std" if bundled else backend, storage, main, vendor=bundled)
        added = None
        if bundled:
            modules = ["json"] if backend == "std" else []
            added, _ = self.invoke([self.forge, "std", "add", *modules], dest, label + "-add")
        pin = self.locks / f"{backend}.lock"
        if self.args.locks:
            source = self.args.locks / pin.name
            if source.is_file() and not pin.exists():
                shutil.copyfile(source, pin)
        if pin.exists():
            shutil.copyfile(pin, dest / "Cargo.lock")
        elif not (dest / "Cargo.lock").exists():
            self.invoke(["cargo", "generate-lockfile"], dest, label + "-resolve")
        if not pin.exists():
            shutil.copyfile(dest / "Cargo.lock", pin)
        if backend in ("serde", "simd") and not (self.work / f"fetched-{backend}").exists():
            self.invoke(["cargo", "fetch", "--locked"], dest, label + "-fetch")
            (self.work / f"fetched-{backend}").touch()
        return added

    def build(self, tool, dest, target, store, label, count=False):
        cmd = ["cargo" if tool == "cargo" else self.forge,
               "build", "--release", "--offline", "--locked"]
        if tool == "forge":
            cmd.append("--no-llvm-fallback")
        if count:
            cmd += ["--features", "count"]
        return self.invoke(cmd, dest, label, target=target, store=store)

    def verify_probe(self, exe):
        with (self.data / "full.json").open("rb") as f:
            encoded = subprocess.check_output([exe], stdin=f)
        if encoded != (self.data / "projected.json").read_bytes():
            raise ValueError(f"{exe} differs from independent reference")

    def sample(self, cmd):
        if self.args.cpu is not None:
            cmd = ["taskset", "-c", str(self.args.cpu), *cmd]
        text = output(cmd, env=self.env)
        return [[int(value) for value in row] for row in csv.reader(text.splitlines())]
