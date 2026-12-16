#!/usr/bin/env python3
"""Forge vs LLVM on aarch64 Linux (x86_64 Linux with FORGE_LINUX_ARCH=amd64,
emulated: timings are indicative only), from a Mac.

Programs are cross-compiled on the host with rustc's LLVM backend and with
rustc_codegen_forge (same flags), linked in the Linux container
(scripts/linux/cc.sh) and run there. Outputs must be identical; runtimes
are the minimum user+system CPU time of N interleaved runs, measured inside
the container (native arm64). Compile times are host CPU and wall time of
rustc / cargo (the link runs in the container and is not counted in CPU).

Single-file programs of a directory:
    scripts/linux/compare.py [--dir bench/programs] [--runs 5] [--filter nbody]
A cargo crate (clean builds, each backend `--builds` times, minimum kept):
    scripts/linux/compare.py --crate bench/compile/synbench [--run-args FILE...]
Arguments that are files are copied where the container sees them.
"""

import argparse
import json
import math
import os
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
AMD64 = os.environ.get("FORGE_LINUX_ARCH") == "amd64"
OUT = ROOT / "target-linux" / ("compare-amd64" if AMD64 else "compare")
TARGET = "x86_64-unknown-linux-gnu" if AMD64 else "aarch64-unknown-linux-gnu"
RUSTUP_BIN = Path.home() / ".cargo/bin"

# Runs inside the container: argv = runs, number of binaries, binaries...,
# program arguments...; prints JSON {binary: {"time": min cpu seconds,
# "out": stdout, "code": exit status}}.
TIMER = r"""
import json, os, subprocess, sys, resource
runs, nb = int(sys.argv[1]), int(sys.argv[2])
bins, args = sys.argv[3:3 + nb], sys.argv[3 + nb:]
res = {b: {"time": None, "out": None, "code": 0} for b in bins}
for _ in range(runs):
    for b in bins:
        r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
        p = subprocess.run([b] + args, capture_output=True)
        r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
        dt = (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)
        e = res[b]
        e["code"] = e["code"] or p.returncode
        e["out"] = p.stdout.decode("utf-8", "replace") + p.stderr.decode("utf-8", "replace")[-500:]
        e["time"] = dt if e["time"] is None else min(e["time"], dt)
print(json.dumps(res))
"""


def timed(cmd, env, cwd=None):
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=cwd)
    wall = time.perf_counter() - t0
    r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    return p, (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime), wall


def run_pair(llvm, forge, runs, run_args):
    """Runs both binaries in the container; returns (llvm result, forge result) or an error string."""
    timer = OUT / "timer.py"
    timer.write_text(TIMER)
    p = subprocess.run([str(HERE / "exec.sh"), "python3", str(timer), str(runs), "2", str(llvm), str(forge)] + run_args,
                       capture_output=True, text=True)
    if p.returncode != 0:
        return None, p.stderr[-1000:]
    res = json.loads(p.stdout)
    return (res[str(llvm)], res[str(forge)]), ""


def compile_program(src, out, opt, plugin, env):
    cmd = [str(RUSTUP_BIN / "rustc"), "+nightly", "--edition=2021", f"-Copt-level={opt}", "-Cpanic=abort", "-Cdebuginfo=0",
           "--target", TARGET, "-C", f"linker={HERE / 'cc.sh'}", str(src), "-o", str(out)]
    if plugin:
        cmd.insert(2, f"-Zcodegen-backend={plugin}")
    p, cpu, _ = timed(cmd, env)
    return p.returncode == 0, cpu, (p.stderr or p.stdout)[-3000:]


def programs(args, env):
    rows, bad = [], 0
    for src in sorted(Path(args.dir).glob("*.rs")):
        name = src.stem
        if args.filter and args.filter not in name:
            continue
        llvm, forge = OUT / f"{name}.llvm", OUT / f"{name}.forge"
        ok, llvm_ct, err = compile_program(src, llvm, args.opt, None, env)
        if not ok:
            print(f"{name}: LLVM compile failed\n{err}", file=sys.stderr)
            continue
        ok, forge_ct, err = compile_program(src, forge, args.opt, args.plugin, env)
        if not ok:
            print(f"{name}: FORGE COMPILE FAILED\n{err}", file=sys.stderr)
            bad += 1
            continue
        res, err = run_pair(llvm, forge, args.runs, [])
        if res is None:
            print(f"{name}: run failed: {err}", file=sys.stderr)
            bad += 1
            continue
        l, f = res
        same = l["out"] == f["out"] and l["code"] == f["code"]
        if not same:
            bad += 1
            (OUT / f"{name}.llvm.txt").write_text(l["out"])
            (OUT / f"{name}.forge.txt").write_text(f["out"])
        rows.append((name, same, l["time"], f["time"], llvm_ct, forge_ct, f["code"]))

    print(f"{'program':<16} {'output':<9} {'llvm s':>8} {'forge s':>8} {'forge/llvm':>10}   {'compile llvm':>12} {'forge':>7}")
    ratios = []
    for name, same, lt, ft, lc, fc, code in rows:
        ratio = ft / lt if lt and lt > 0.005 else float("nan")
        if same and not math.isnan(ratio):
            ratios.append(ratio)
        status = "same" if same else f"DIFF({code})"
        print(f"{name:<16} {status:<9} {lt:8.3f} {ft:8.3f} {ratio:10.3f}   {lc:12.2f} {fc:7.2f}")
    if ratios:
        geo = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
        print(f"runtime geomean forge/llvm: {geo:.3f} over {len(ratios)} programs (min of {args.runs} runs)")
    if rows:
        lc, fc = sum(r[4] for r in rows), sum(r[5] for r in rows)
        print(f"compile CPU: llvm {lc:.2f}s, forge {fc:.2f}s ({lc / fc:.2f}x less with forge)")
    return bad


def build_crate(crate, plugin, target_dir, env):
    if target_dir.exists():
        shutil.rmtree(target_dir)
    env = dict(env)
    env.pop("RUSTFLAGS", None)
    if plugin:
        env["RUSTFLAGS"] = f"-Zcodegen-backend={plugin}"
    env[f"CARGO_TARGET_{TARGET.upper().replace('-', '_')}_LINKER"] = str(HERE / "cc.sh")
    cargo = str(RUSTUP_BIN / "cargo")
    subprocess.run([cargo, "+nightly", "fetch", "-q"], cwd=crate, env=env, check=True)
    p, cpu, wall = timed([cargo, "+nightly", "build", "-q", "--release", "--target", TARGET, "--target-dir", str(target_dir)],
                         env, cwd=crate)
    if p.returncode != 0:
        return None, cpu, wall, p.stderr[-6000:]
    return target_dir / TARGET / "release" / crate.name, cpu, wall, ""


def crate(args, env):
    crate = Path(args.crate).resolve()
    best = {}
    for _ in range(args.builds):
        for backend, plugin in (("llvm", None), ("forge", args.plugin)):
            binary, cpu, wall, err = build_crate(crate, plugin, OUT / f"{crate.name}-{backend}", env)
            if binary is None:
                print(f"{crate.name}: {backend} build failed\n{err}", file=sys.stderr)
                return 1
            b = best.setdefault(backend, [binary, cpu, wall])
            b[1], b[2] = min(b[1], cpu), min(b[2], wall)
    run_args = []
    for a in args.run_args or []:
        if os.path.isfile(a) and ROOT not in Path(a).resolve().parents:
            shutil.copy(a, OUT / Path(a).name)
            a = str(OUT / Path(a).name)
        run_args.append(a)
    res, err = run_pair(best["llvm"][0], best["forge"][0], args.runs, run_args)
    if res is None:
        print(f"{crate.name}: run failed: {err}", file=sys.stderr)
        return 1
    l, f = res
    same = l["out"] == f["out"] and l["code"] == f["code"]
    (lb, lc, lw), (fb, fc, fw) = best["llvm"], best["forge"]
    print(f"{crate.name}: output {'same' if same else 'DIFFERENT'}: {f['out'].strip()[:200]}")
    if not same:
        print(f"  llvm: {l['out'].strip()[:200]}")
    print(f"  compile (min of {args.builds} clean builds): llvm {lc:.2f}s CPU / {lw:.2f}s wall, "
          f"forge {fc:.2f}s CPU / {fw:.2f}s wall -> {lc / fc:.2f}x less CPU, {lw / fw:.2f}x wall")
    if l["time"] and f["time"]:
        print(f"  runtime (min of {args.runs} runs): llvm {l['time']:.3f}s, forge {f['time']:.3f}s -> "
              f"forge is {l['time'] / f['time']:.2f}x faster")
    return 0 if same else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "bench" / "programs"), help="directory of single-file programs")
    ap.add_argument("--crate", default="", help="cargo crate directory (instead of --dir)")
    ap.add_argument("--run-args", nargs="*", default=None)
    ap.add_argument("--builds", type=int, default=1)
    ap.add_argument("--opt", default="3")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--filter", default="")
    ap.add_argument("--plugin", default=str(ROOT / "target-plugin/release/librustc_codegen_forge.dylib"))
    args = ap.parse_args()

    subprocess.run([str(HERE / "container.sh"), "up"], check=True, capture_output=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = ROOT / "target-linux" / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, TMPDIR=str(tmp))
    sys.exit(1 if (crate(args, env) if args.crate else programs(args, env)) else 0)


if __name__ == "__main__":
    main()
