#!/usr/bin/env python3
"""Measure a cold carnet build, an unchanged build and one changed literal.

Run on the native target with the matching nightly and a locked carnet checkout.
Each variant uses the same temporary source and build paths. The Forge binaries
must be identical for each corresponding edit. JSON lines give wall and
process-tree CPU seconds plus the SHA-256 of the executable.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from cargo_vs_forge import WindowsMeasure
from worktree_cache import binaries


def measure(command, project, env, windows_timer):
    if windows_timer:
        wall, cpu, _, output = windows_timer.run(command, project, env)
        return wall, cpu, output
    import resource
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    start = time.monotonic()
    result = subprocess.run(command, cwd=project, env=env, stdout=subprocess.PIPE, check=True)
    wall = time.monotonic() - start
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = after.ru_utime - before.ru_utime + after.ru_stime - before.ru_stime
    return wall, cpu, result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "before", "after", "work"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--modes", nargs="+", choices=("before", "after", "cargo", "best"),
                        default=("before", "after", "cargo", "best"))
    args = parser.parse_args()
    if args.runs < 1 or args.jobs < 1:
        parser.error("runs and jobs must be positive")
    tools = {name: binaries(getattr(args, name).resolve()) for name in ("before", "after")}
    args.work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="carnet-rebuild-", dir=args.work.resolve()) as directory:
        work = Path(directory)
        project = work / "src"
        shutil.copytree(args.checkout, project, ignore=shutil.ignore_patterns("target", ".git"))
        source = project / "crates/carnet-bench/benches/perf.rs"
        original = source.read_bytes()
        marker = b"budget d"
        if marker not in original:
            parser.error("cannot find the bench's budget string in this checkout")
        timer = WindowsMeasure(work) if os.name == "nt" else None
        cargo = [shutil.which("cargo") or "cargo"] if os.name == "nt" else [
            str(Path.home() / ".cargo/bin/cargo"), "+nightly"
        ]
        build = ["bench", "-p", "carnet-bench", "--bench", "perf", "--no-run", "--locked",
                 "--target", args.target, "-j", str(args.jobs), "--message-format=json-render-diagnostics"]
        for run in range(args.runs):
            expected = {}
            for mode in args.modes[::1 if run % 2 == 0 else -1]:
                source.write_bytes(original)
                target, store = work / "target", work / "store"
                env = dict(os.environ, CARGO_TARGET_DIR=str(target), FORGE_STORE=str(store))
                if os.name == "nt":
                    env["FORGE_EXPERIMENTAL_WINDOWS"] = "1"
                    # PE timestamps would distinguish otherwise identical links.
                    env["RUSTFLAGS"] = (env.get("RUSTFLAGS", "") + " -Clink-arg=-Wl,--no-insert-timestamp").strip()
                if mode in tools:
                    forge, backend = tools[mode]
                    env["FORGE_BACKEND"] = str(backend)
                    command = [str(forge)]
                    if args.target == "x86_64-apple-darwin":
                        # The front-end omits this target. Keep Cargo's backend
                        # argument identical across variants for reproducible metadata.
                        fixed_backend = work / backend.name
                        shutil.copy2(backend, fixed_backend)
                        command = cargo
                        env.update(FORGE_LTO="1", __FORGE_LTO_CACHE=str(store / "lto"),
                                   __FORGE_LTO_CACHE_ID="carnet-benchmark",
                                   RUSTFLAGS=(env.get("RUSTFLAGS", "") + f" -Zcodegen-backend={fixed_backend}").strip())
                else:
                    command = cargo
                    if mode == "best":
                        env.update(CARGO_PROFILE_BENCH_LTO="fat", CARGO_PROFILE_BENCH_CODEGEN_UNITS="1",
                                   CARGO_PROFILE_RELEASE_LTO="fat", CARGO_PROFILE_RELEASE_CODEGEN_UNITS="1",
                                   RUSTFLAGS=(env.get("RUSTFLAGS", "") + " -Ctarget-cpu=native").strip())
                for phase in ("cold", "noop", "edit"):
                    if phase == "edit":
                        source.write_bytes(original.replace(marker, f"budget{run+1} d".encode()))
                    wall, cpu, out = measure(command + build, project, env, timer)
                    artifacts = (json.loads(line) for line in out.splitlines() if line.startswith(b"{"))
                    executable = next(Path(a["executable"]) for a in artifacts if a.get("reason") == "compiler-artifact"
                                      and a.get("executable") and a["target"]["name"] == "perf")
                    digest = hashlib.sha256(executable.read_bytes()).hexdigest()
                    print(json.dumps(dict(run=run + 1, mode=mode, phase=phase, wall=round(wall, 3),
                                          cpu=round(cpu, 3), sha256=digest)), flush=True)
                    if mode in tools and expected.setdefault(phase, digest) != digest:
                        raise SystemExit(f"Forge executables differ for run {run + 1} {phase}")
                for cache in (target, store):
                    if cache.exists():
                        shutil.rmtree(cache)


if __name__ == "__main__":
    main()
