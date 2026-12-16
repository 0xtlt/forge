#!/usr/bin/env python3
"""Measure two Forge builds against two locked checkouts of the same package.

Pass the directories containing each forge binary and its matching plugin.
The last arguments are a Cargo build or bench command, e.g.
    -- build --release --target aarch64-apple-darwin
Results are JSON lines. The optional network counts cover Cargo HTTP
diagnostics visible on stderr. A private registry's access log also sees
requests from subprocesses whose stderr a driver captures.
Pass --clone to also measure an independent third checkout with an empty
target and the populated shared store. The benchmark creates temporary
Cargo home, Forge store and target directories.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
import time


def filesystem_path(path):
    """Let Python traverse deep Cargo trees even with MAX_PATH in effect."""
    if os.name != "nt":
        return path
    absolute = os.path.abspath(path)
    if absolute.startswith("\\\\?\\"):
        return Path(absolute)
    if absolute.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + absolute[2:])
    return Path("\\\\?\\" + absolute)


def tree_bytes(root):
    root = filesystem_path(root)
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def binaries(directory):
    if os.name == "nt":
        return directory / "forge.exe", directory / "rustc_codegen_forge.dll"
    extension = "dylib" if sys.platform == "darwin" else "so"
    return directory / "forge", directory / f"librustc_codegen_forge.{extension}"


def child_cpu():
    import resource
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def measure(work, pair, checkouts, command, run, label, network, timer, precreate_seed_target):
    forge, backend = pair
    cargo, store = work / "cargo", work / "store"
    env = dict(os.environ, CARGO_HOME=str(cargo), FORGE_STORE=str(store),
               FORGE_BACKEND=str(backend), FORGE_HOME=str(work / "forge-home"),
               CCACHE_DIR=str(work / "ccache"))
    if network:
        env.update(CARGO_HTTP_DEBUG="true", CARGO_LOG="network=debug")
    if os.name == "nt":
        env.setdefault("FORGE_CARGO", shutil.which("cargo") or "cargo")
        env.setdefault("FORGE_EXPERIMENTAL_WINDOWS", "1")
        env.setdefault("CARGO_BUILD_JOBS", "16")
    digests = {}
    first, second = checkouts[:2]
    phases = [("cold", first, "target"), ("warm", first, "target"),
              ("second", second, "second-target"), ("noop", second, "second-target")]
    if len(checkouts) == 3:
        phases.append(("clone", checkouts[2], "clone-target"))
    for phase, checkout, directory in phases:
        target = work / directory
        if precreate_seed_target and phase in ("cold", "warm"):
            target.mkdir()
        if phase != "cold":
            env["CARGO_NET_OFFLINE"] = "true"
        env["CARGO_TARGET_DIR"] = str(target)
        start = time.monotonic()
        invocation = [forge, *command]
        if timer:
            invocation.insert(0, timer.exe)
        else:
            cpu_start = child_cpu()
        result = subprocess.run(invocation, cwd=checkout, env=env, capture_output=True)
        wall = time.monotonic() - start
        if result.returncode:
            for line in (result.stdout + result.stderr).splitlines(keepends=True):
                if b"http-debug:" not in line:
                    sys.stderr.buffer.write(line)
            raise SystemExit(result.returncode)
        if timer:
            record = re.search(rb"^FORGE_MEASURE ([\d.]+) ([\d.]+) \d+\s*\Z", result.stderr, re.M)
            if not record:
                raise SystemExit("missing Windows process-tree timing record")
            wall, cpu = map(float, record.groups())
        else:
            cpu = child_cpu() - cpu_start
        archives = list(cargo.glob("registry/cache/*/*.crate"))
        summaries = re.findall(rb"^forge: \d+ units? from the store[^\r\n]*", result.stderr, re.M)
        row = dict(run=run, variant=label, phase=phase, wall_s=round(wall, 3), cpu_s=round(cpu, 3),
                   store_bytes=tree_bytes(store), cargo_bytes=tree_bytes(cargo),
                   archives=len(archives), archive_bytes=sum(p.stat().st_size for p in archives),
                   summary=summaries[-1].decode() if summaries else "")
        # The top-level executable for a build, or Cargo's reported bench path.
        outputs = [p for profile in (target / "release", *target.glob("*/release"))
                   for p in profile.glob("*") if p.is_file() and not p.name.startswith(".")
                   and (p.suffix.lower() == ".exe" or (not p.suffix and os.access(p, os.X_OK)))]
        for name in re.findall(rb"Executable [^\n]* \(([^\n]+)\)\r?$", result.stderr, re.M):
            outputs.append(checkout / os.fsdecode(name))
        row["executables"] = {
            (p.relative_to(target).as_posix() if p.is_relative_to(target) else str(p)):
            hashlib.sha256(p.read_bytes()).hexdigest() for p in outputs
        }
        digests[phase] = row["executables"]
        if network:
            gets = re.findall(rb"http-debug: > GET [^\r\n]*", result.stderr)
            lengths = re.findall(rb"http-debug: < content-length: (\d+)", result.stderr, re.I)
            row.update(http_gets=len(gets), http2_gets=sum(b"HTTP/2" in g for g in gets),
                       content_lengths=len(lengths), response_content_bytes=sum(map(int, lengths)))
        print(json.dumps(row), flush=True)
        if phase == "cold":
            for cache in (target, store, work / "forge-home", work / "ccache"):
                if cache.exists():
                    shutil.rmtree(filesystem_path(cache))
    return digests


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("before", "after", "first", "second", "work"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--clone", type=Path, help="independent third checkout for a fresh-target build")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--verify", action="store_true", help="require matching executable hashes per checkout and phase")
    parser.add_argument("--network", action="store_true", help="count HTTP GETs and reported response content lengths")
    parser.add_argument("--precreate-seed-target", action="store_true", help="create the empty first-checkout target before starting Cargo")
    parser.add_argument("cargo", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.cargo[1:] if args.cargo[:1] == ["--"] else args.cargo
    if not command or command[0] not in ("build", "bench") or args.runs < 1:
        parser.error("supply a build or bench command and a positive run count")
    if "--" in command or any(a.split("=")[0] in ("--target-dir", "--artifact-dir", "--out-dir", "--manifest-path") for a in command):
        parser.error("the benchmark selects both the checkout and output directories")
    if "--locked" not in command:
        command.append("--locked")
    checkouts = [args.first.resolve(), args.second.resolve()]
    if args.clone:
        checkouts.append(args.clone.resolve())
    if len(set(checkouts)) != len(checkouts) or any(not (p / "Cargo.toml").is_file() for p in checkouts):
        parser.error("supply distinct package or workspace directories")
    variants = [(name, binaries(getattr(args, name).resolve())) for name in ("before", "after")]
    if any(not f.is_file() for _, pair in variants for f in pair):
        parser.error("each Forge directory must contain the executable and its backend")
    parent = args.work.resolve()
    filesystem_path(parent).mkdir(parents=True, exist_ok=True)
    # Reuse the same absolute paths for both variants. Only this newly
    # allocated directory and its children belong to the benchmark.
    with tempfile.TemporaryDirectory(prefix="forge-cache-", dir=filesystem_path(parent)) as name:
        # Keep the extended-length prefix inside Python. Cargo, GCC and
        # the measured command receive ordinary absolute paths.
        root = parent / Path(name).name
        work = root / "run"
        timer = None
        if os.name == "nt":
            # Embedded Python omits the script directory from sys.path.
            timing = runpy.run_path(str(Path(__file__).with_name("cargo_vs_forge.py")))
            timer = timing["WindowsMeasure"](root)
        for run in range(1, args.runs + 1):
            reference = None
            order = variants if run % 2 else reversed(variants)
            for label, pair in order:
                work.mkdir()
                digests = measure(work, pair, checkouts, command, run, label, args.network, timer, args.precreate_seed_target)
                if args.verify:
                    for phase, files in digests.items():
                        if not files:
                            raise SystemExit(f"no release executable to verify in {phase}")
                        if reference is not None and files != reference[phase]:
                            raise SystemExit(f"executable hashes differ in run {run}, {phase}: {reference[phase]} vs {files}")
                    reference = digests
                shutil.rmtree(filesystem_path(work))


if __name__ == "__main__":
    main()
