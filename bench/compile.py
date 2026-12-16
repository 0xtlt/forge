#!/usr/bin/env python3
"""Compile-time benchmark on real crates: cargo build with LLVM vs Forge.

For each crate directory (default: bench/compile/synbench) and profile
(dev, release), does a clean `cargo build --target aarch64-apple-darwin`
with each backend and reports wall time and CPU time (user+sys of cargo and
every rustc it spawns). Build scripts and proc-macros are host artifacts and
are built by LLVM in both cases (RUSTFLAGS only apply to --target crates).

Then runs the produced binaries (with `--run-args`) and checks that both
print the same output.

Usage: bench/compile.py [--crate DIR] [--profiles dev,release] [--run-args ...]
"""

import argparse
import os
import resource
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CARGO = str(Path.home() / ".cargo/bin/cargo")
TARGET = "aarch64-apple-darwin"


def build(crate, profile, plugin, target_dir):
    if target_dir.exists():
        shutil.rmtree(target_dir)
    env = dict(os.environ)
    env.pop("RUSTFLAGS", None)
    if plugin:
        env["RUSTFLAGS"] = f"-Zcodegen-backend={plugin}"
    cmd = [CARGO, "+nightly", "build", "-q", "--target", TARGET, "--target-dir", str(target_dir)]
    if profile == "release":
        cmd.append("--release")
    # Fetch/prepare outside the timed region.
    subprocess.run([CARGO, "+nightly", "fetch", "-q"], cwd=crate, env=env, check=True)
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=crate, env=env, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)
    if p.returncode != 0:
        return None, wall, cpu, p.stderr[-4000:]
    name = Path(crate).name
    sub = "debug" if profile == "dev" else "release"
    return target_dir / TARGET / sub / name, wall, cpu, ""


def run_bin(binary, args, runs=3):
    best, out = None, None
    for _ in range(runs):
        r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
        p = subprocess.run([str(binary)] + args, capture_output=True, text=True)
        r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
        if p.returncode != 0:
            return None, f"exit {p.returncode}: {p.stderr[-300:]}"
        dt = (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)
        best = dt if best is None else min(best, dt)
        out = p.stdout
    return best, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crate", default=str(ROOT / "bench/compile/synbench"))
    ap.add_argument("--profiles", default="dev,release")
    ap.add_argument("--plugin", default=str(ROOT / "target-plugin/release/librustc_codegen_forge.dylib"))
    ap.add_argument("--run-args", nargs="*", default=None)
    args = ap.parse_args()

    crate = Path(args.crate).resolve()
    out_root = ROOT / "bench/out/compile"
    print(f"| crate | profile | backend | wall | CPU | run CPU | output |")
    print(f"|---|---|---|---:|---:|---:|---|")
    for profile in args.profiles.split(","):
        results = {}
        for backend, plugin in (("llvm", None), ("forge", args.plugin)):
            binary, wall, cpu, err = build(crate, profile, plugin, out_root / f"{crate.name}-{backend}")
            if binary is None:
                print(f"| {crate.name} | {profile} | {backend} | FAILED ({wall:.1f}s) | | | {err.strip().splitlines()[-1] if err.strip() else ''} |")
                results[backend] = None
                continue
            rt, out = (None, "")
            if args.run_args is not None:
                rt, out = run_bin(binary, args.run_args)
            results[backend] = (wall, cpu, rt, out)
        lw = results.get("llvm")
        for backend in ("llvm", "forge"):
            r = results.get(backend)
            if not r:
                continue
            wall, cpu, rt, out = r
            same = "-" if args.run_args is None else ("same" if lw and out == lw[3] else "DIFFERENT")
            rts = f"{rt:.3f}s" if rt is not None else "-"
            print(f"| {crate.name} | {profile} | {backend} | {wall:.2f}s | {cpu:.2f}s | {rts} | {same} |")
        if lw and results.get("forge"):
            f = results["forge"]
            print(f"| | {profile} | **speedup** | **{lw[0] / f[0]:.2f}x** | **{lw[1] / f[1]:.2f}x** | "
                  f"{(f[2] / lw[2]) if (f[2] and lw[2]) else 0:.2f}x runtime | |")


if __name__ == "__main__":
    main()
