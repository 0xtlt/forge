#!/usr/bin/env python3
"""`forge build` vs `cargo build`: cold builds, a second project sharing
dependencies, no-op rebuilds and disk use.

Every timing is `/usr/bin/time -p` (wall, and user+sys CPU of cargo and all
the rustc processes), the minimum of N interleaved runs.

Usage: bench/forge_cargo.py --forge PATH/forge --plugin PATH/librustc_codegen_forge.dylib
                            [--work DIR] [--runs 3]
"""

import argparse
import os
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CARGO = [str(Path.home() / ".cargo/bin/cargo"), "+nightly"]
PROJECTS = {"synbench": ROOT / "bench/compile/synbench", "realworld": ROOT / "bench/realworld"}


def timed(cmd, cwd, env):
    p = subprocess.run(["/usr/bin/time", "-p"] + cmd, cwd=cwd, env=env, capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"{' '.join(cmd)} failed in {cwd}:\n{p.stderr[-3000:]}")
    t = {k: float(v) for k, v in re.findall(r"^(real|user|sys)\s+([\d.]+)$", p.stderr, re.M)[-3:]}
    return t["real"], t["user"] + t["sys"], p.stderr


def best(samples):
    return min(s[0] for s in samples), min(s[1] for s in samples)


def run_cost(binary, args, runs=7):
    """Minimum cycles and instructions of `binary` (`/usr/bin/time -l`), and its output."""
    cycles, insts, out = [], [], None
    for _ in range(runs):
        p = subprocess.run(["/usr/bin/time", "-l", str(binary)] + args, capture_output=True, text=True)
        if p.returncode != 0:
            raise SystemExit(f"{binary} failed: {p.stderr[-500:]}")
        cycles.append(int(re.search(r"(\d+)\s+cycles elapsed", p.stderr).group(1)))
        insts.append(int(re.search(r"(\d+)\s+instructions retired", p.stderr).group(1)))
        out = p.stdout
    return min(cycles), min(insts), out


def du_kb(path):
    return int(subprocess.run(["du", "-sk", str(path)], capture_output=True, text=True).stdout.split()[0])


def fmt(t):
    return f"{t[0]:.2f} s / {t[1]:.2f} s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--forge", required=True)
    ap.add_argument("--plugin", required=True)
    ap.add_argument("--work", default=str(ROOT / "bench/out/forge-cargo"))
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()

    work = Path(args.work).resolve()
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    env = {k: v for k, v in os.environ.items() if k not in ("RUSTFLAGS", "CARGO_TARGET_DIR", "RUSTC_WRAPPER")}
    fenv = dict(env, FORGE_HOME=str(work / "home"), FORGE_BACKEND=args.plugin)
    store = work / "home/store"
    forge = [args.forge]

    def copy(name, to):
        dst = work / to
        dst.mkdir()
        shutil.copy(PROJECTS[name] / "Cargo.toml", dst)
        shutil.copytree(PROJECTS[name] / "src", dst / "src")
        lock = work / f"{name}.lock"
        if lock.exists():
            shutil.copy(lock, dst / "Cargo.lock")
        else:
            subprocess.run(CARGO + ["fetch", "-q"], cwd=dst, env=env, check=True)
            shutil.copy(dst / "Cargo.lock", lock)
        return dst

    rows = []
    for name in PROJECTS:
        c, f = copy(name, f"{name}-cargo"), copy(name, f"{name}-forge")
        cold = {"cargo": [], "forge": [], "forge, FORGE_THREADS=1": [], "forge --no-store": [], "forge --llvm": []}
        for _ in range(args.runs):
            shutil.rmtree(c / "target", ignore_errors=True)
            cold["cargo"].append(timed(CARGO + ["build", "--release"], c, env))
            for key in list(cold)[:0:-1]:
                shutil.rmtree(f / "target", ignore_errors=True)
                shutil.rmtree(store, ignore_errors=True)
                flags = [w for w in key.split() if w.startswith("--")]
                e = dict(fenv, FORGE_THREADS="1") if "THREADS" in key else fenv
                cold[key].append(timed(forge + ["build", "--release"] + flags, f, e))
        base = best(cold["cargo"])
        for key, samples in cold.items():
            b = best(samples)
            rows.append((f"{name}, cold, {key}", fmt(b), f"{base[0] / b[0]:.2f}x / {base[1] / b[1]:.2f}x"))

        # No-op rebuild (everything fresh).
        noop_c = best([timed(CARGO + ["build", "--release"], c, env) for _ in range(5)])
        noop_f = best([timed(forge + ["build", "--release"], f, fenv) for _ in range(5)])
        rows.append((f"{name}, no-op rebuild, cargo", fmt(noop_c), ""))
        rows.append((f"{name}, no-op rebuild, forge", fmt(noop_f), f"{noop_c[0] / max(noop_f[0], 0.005):.1f}x / {noop_c[1] / max(noop_f[1], 0.005):.1f}x"))

        # Same output? How fast is the program? (The last forge build used
        # the Forge backend.) synbench parses and prints the Rust sources of
        # this repository, as one file.
        arg = []
        if name == "synbench":
            big = work / "input.rs"
            with open(big, "w") as out:
                for src in sorted((ROOT / "crates").rglob("*.rs")):
                    out.writelines(l for l in src.read_text().splitlines(True) if not l.lstrip().startswith(("//!", "#![")))
            arg = [str(big)]
        lc, li, lout = run_cost(c / "target/release" / name, arg)
        fc, fi, fout = run_cost(f / "target/release" / name, arg)
        rows.append((f"{name}, program output", "identical" if lout == fout and lout else "DIFFERENT", ""))
        rows.append((f"{name}, program run, cargo (LLVM)", f"{lc / 1e6:.0f} M cycles, {li / 1e6:.0f} M instructions", ""))
        rows.append((f"{name}, program run, forge", f"{fc / 1e6:.0f} M cycles, {fi / 1e6:.0f} M instructions", f"{lc / fc:.2f}x cycles, {li / fi:.2f}x instructions"))

    # A second project with the same dependencies, in another directory,
    # built after the first one. A fresh directory per run: its own crate
    # must be compiled every time.
    second = {"cargo": [], "forge": []}
    hits = ""
    for i in range(args.runs):
        c2, f2 = copy("realworld", f"second-cargo-{i}"), copy("realworld", f"second-forge-{i}")
        second["cargo"].append(timed(CARGO + ["build", "--release"], c2, env))
        second["forge"].append(timed(forge + ["build", "--release"], f2, fenv))
        hits = [l for l in second["forge"][-1][2].splitlines() if l.startswith("forge: ")][-1]
    base = best(second["cargo"])
    b = best(second["forge"])
    rows.append(("realworld, second project, cargo", fmt(base), "1.00x / 1.00x"))
    rows.append(("realworld, second project, forge", fmt(b), f"{base[0] / b[0]:.1f}x / {base[1] / b[1]:.1f}x"))

    print("| build | wall / CPU | speedup vs cargo (wall / CPU) |")
    print("|---|---:|---:|")
    for r in rows:
        print("| " + " | ".join(r) + " |")
    print()
    print(hits)

    # Disk: the realworld project and its copies.
    n = args.runs + 1
    cargo_kb = du_kb(work / "realworld-cargo/target") + sum(du_kb(work / f"second-cargo-{i}/target") for i in range(args.runs))
    targets = [work / "realworld-forge/target"] + [work / f"second-forge-{i}/target" for i in range(args.runs)]
    out = subprocess.run(forge + ["du"] + [str(t) for t in targets], env=fenv, capture_output=True, text=True).stdout
    print(out)
    print(subprocess.run(forge + ["store", "status"], env=fenv, capture_output=True, text=True).stdout)
    print(f"cargo: {n} target dirs of realworld = {cargo_kb / 1024:.1f} MB (du)")
    print(f"forge: {n} target dirs of realworld = {sum(du_kb(t) for t in targets) / 1024:.1f} MB apparent (du counts clones twice), store = {du_kb(store) / 1024:.1f} MB")
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
