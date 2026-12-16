#!/usr/bin/env python3
"""Compare Forge against LLVM on the benchmark programs (CPU time).

For every program in bench/programs:
  * compile with rustc's LLVM backend and with rustc_codegen_forge (same flags),
  * check that both binaries print identical output,
  * report compile time and runtime (best of N runs).

Usage: bench/run.py [--opt 3] [--runs 3] [--filter nbody] [--plugin PATH] [--json out.json]
"""

import argparse
import json
import resource
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROGRAMS = ROOT / "bench" / "programs"
OUT = ROOT / "bench" / "out"
RUSTC = [str(Path.home() / ".cargo/bin/rustc"), "+nightly"]


def run(cmd, env=None, timeout=600):
    """Runs `cmd`; returns (process, CPU seconds used by it and its children).

    CPU time (user+sys) instead of wall time keeps results stable on a busy
    machine."""
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
    r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    return p, (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)


def compile_one(src, out, opt, plugin=None, sysroot=None):
    cmd = RUSTC + [f"-Copt-level={opt}", "-Cpanic=abort", "-Cdebuginfo=0", str(src), "-o", str(out)]
    if plugin:
        cmd.insert(2, f"-Zcodegen-backend={plugin}")
        if sysroot:
            cmd[3:3] = ["--sysroot", sysroot]
    p, dt = run(cmd)
    if p.returncode != 0:
        return None, dt, (p.stderr or p.stdout)[-3000:]
    return out, dt, ""


def best_run(binary, runs):
    best, out = None, None
    for _ in range(runs):
        p, dt = run([str(binary)])
        if p.returncode != 0:
            return None, f"exit {p.returncode}: {p.stderr[-500:]}"
        out = p.stdout
        best = dt if best is None else min(best, dt)
    return best, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opt", default="3")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--filter", default="")
    ap.add_argument("--plugin", default=str(ROOT / "target-plugin/release/librustc_codegen_forge.dylib"))
    ap.add_argument("--json", default="")
    ap.add_argument("--dir", default=str(PROGRAMS), help="directory of single-file programs")
    ap.add_argument("--sysroot", default="", help="std for Forge's builds (scripts/forge-sysroot.sh)")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for src in sorted(Path(args.dir).glob("*.rs")):
        name = src.stem
        if args.filter and args.filter not in name:
            continue
        llvm_bin, llvm_ct, err = compile_one(src, OUT / f"{name}.llvm", args.opt)
        if not llvm_bin:
            print(f"{name}: LLVM compile failed\n{err}", file=sys.stderr)
            continue
        forge_bin, forge_ct, ferr = compile_one(src, OUT / f"{name}.forge", args.opt, args.plugin, args.sysroot)
        llvm_rt, llvm_out = best_run(llvm_bin, args.runs)
        row = {"name": name, "llvm_compile": llvm_ct, "llvm_run": llvm_rt, "forge_compile": forge_ct}
        if not forge_bin:
            row["status"] = "forge compile failed"
            row["error"] = ferr.strip().splitlines()[-1] if ferr.strip() else "?"
            print(f"--- {name}: forge compile failed:\n{ferr}", file=sys.stderr)
        else:
            forge_rt, forge_out = best_run(forge_bin, args.runs)
            row["forge_run"] = forge_rt
            if forge_rt is None:
                row["status"] = "forge binary crashed"
                row["error"] = forge_out
            elif forge_out != llvm_out:
                row["status"] = "OUTPUT MISMATCH"
                row["error"] = f"llvm={llvm_out[:200]!r} forge={forge_out[:200]!r}"
            else:
                row["status"] = "ok"
        rows.append(row)
        print_row(row)

    print()
    print(f"| program | status | compile LLVM | compile Forge | speedup | run LLVM | run Forge | Forge/LLVM |")
    print(f"|---|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        fr = r.get("forge_run")
        ratio = f"{fr / r['llvm_run']:.2f}x" if fr and r["llvm_run"] else "-"
        cs = f"{r['llvm_compile'] / r['forge_compile']:.2f}x" if r.get("status") == "ok" else "-"
        print(
            f"| {r['name']} | {r['status']} | {r['llvm_compile']:.2f}s | {r['forge_compile']:.2f}s | {cs} | "
            f"{r['llvm_run']:.3f}s | {fr if fr is None else f'{fr:.3f}s'} | {ratio} |"
        )
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2))


def print_row(r):
    extra = f" ({r['error'][:160]})" if r.get("error") else ""
    print(f"{r['name']:>14}: {r['status']}{extra}", file=sys.stderr)


if __name__ == "__main__":
    main()
